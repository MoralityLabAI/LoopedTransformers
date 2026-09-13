import ast
from dataclasses import replace
import json
from pathlib import Path
import unittest
from research.cot_reasoning.eval_to_skill.v0_1.skill_engine import (
    Card, ContractError, LIBRARY, Reasoner, compile_skill,
)

HERE = Path(__file__).resolve().parent
CARDS = [Card.from_dict(x) for x in json.loads((HERE / 'cards.json').read_text())]

def exact(op, left, right):
    return int(not left) if op == 'not' else (left & right) if op == 'and' else (left | right) if op == 'or' else left ^ right

class SkillTests(unittest.TestCase):
    def test_typed_composition_and_no_unnecessary_parser(self):
        b, p = [compile_skill(c) for c in CARDS]
        self.assertEqual([r.name for r in b.stages], ['bind_primitives', 'parse_boolean', 'reduce_boolean', 'format_boolean'])
        self.assertNotIn('parse_boolean', [r.name for r in p.stages])
        json.dumps(b.manifest())

    def test_missing_reasoner_fails_closed(self):
        for missing in ('bind_primitives', 'parse_boolean', 'reduce_boolean', 'format_boolean'):
            with self.assertRaises(ContractError):
                compile_skill(CARDS[0], tuple(r for r in LIBRARY if r.name != missing))

    def test_unknown_goal_and_fake_input_answer_rejected(self):
        for c in (replace(CARDS[0], output_type='arithmetic_answer'), replace(CARDS[0], input_type='boolean_answer'), replace(CARDS[0], input_type='boolean_value')):
            with self.assertRaises(ContractError):
                compile_skill(c)

    def test_forbidden_observations(self):
        for field in ('label', 'game_data_str', 'answer', 'witness'):
            with self.assertRaises(ContractError):
                compile_skill(replace(CARDS[0], visible_fields=('question', field)))
            altered = (Reasoner('bind_primitives', frozenset(), 'primitive_executor', (field,)),) + LIBRARY[1:]
            with self.assertRaises(ContractError):
                compile_skill(CARDS[0], altered)
        with self.assertRaises(ContractError):
            compile_skill(CARDS[0]).run({'question': 'Evaluate: True', 'label': 1}, exact)

    def test_all_primitive_truth_tables(self):
        for a in (False, True):
            for b in (False, True):
                for op in ('and', 'or'):
                    q = f'Evaluate: ({a} {op} {b})'
                    expected = a and b if op == 'and' else a or b
                    self.assertEqual(compile_skill(CARDS[0]).run(q, exact)['answer'], str(expected).lower())
            self.assertEqual(compile_skill(CARDS[0]).run(f'Evaluate: (not {a})', exact)['answer'], str(not a).lower())

    def test_wrong_legal_prediction_flows_downstream(self):
        skill = compile_skill(CARDS[0])
        normal = skill.run('Evaluate: (not (not True))', exact)
        forced = skill.run('Evaluate: (not (not True))', exact, force_first=True)
        self.assertNotEqual(normal['answer'], forced['answer'])
        self.assertEqual(forced['trace'][1]['left'], forced['trace'][0]['applied'])
        self.assertNotEqual(normal['trace'][1]['left'], forced['trace'][1]['left'])

    def test_invalid_prediction_not_repaired(self):
        for bad in (2, -1, True, None):
            with self.assertRaises(ContractError):
                compile_skill(CARDS[0]).run('Evaluate: (not True)', lambda *_: bad)

    def test_limits(self):
        with self.assertRaises(ContractError):
            compile_skill(replace(CARDS[0], max_calls=1)).run('Evaluate: (not (not True))', exact)
        with self.assertRaises(TimeoutError):
            compile_skill(CARDS[0]).run('Evaluate: True', exact, deadline=0)
        with self.assertRaises(ContractError):
            compile_skill(replace(CARDS[0], primitives=('and',))).run('Evaluate: (not True)', exact)

    def test_bad_boolean_grammar(self):
        for q in ('Evaluate: foo()', 'Evaluate: 1', 'Evaluate: True + False', 'Evaluate: [True]', 'Evaluate: True.__class__'):
            with self.assertRaises(ContractError):
                compile_skill(CARDS[0]).run(q, exact)

    def test_parity_reverse_edges(self):
        q = 'Anchor P0 = true\nP2 != P1\nP1 = P0\nQuery P2'
        result = compile_skill(CARDS[1]).run(q, exact)
        self.assertEqual(result['answer'], 'false')
        self.assertEqual(len(result['trace']), 2)

    def test_parity_wrong_value_is_not_repaired(self):
        q = 'Anchor A = true\nA = B\nB = C\nQuery C'
        r = compile_skill(CARDS[1]).run(q, exact, force_first=True)
        self.assertEqual(r['answer'], 'false')
        self.assertEqual(r['trace'][1]['left'], r['trace'][0]['applied'])

    def test_invalid_parity_topology(self):
        for edges in ('A = B\nA != B', 'A = B\nC = D', 'A = B\nB = C\nC = A'):
            with self.assertRaises(ContractError):
                compile_skill(CARDS[1]).run('Anchor A = true\n' + edges + '\nQuery B', exact)

    def test_engine_has_no_privileged_loader_or_teacher_import(self):
        tree = ast.parse((HERE / 'skill_engine.py').read_text())
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        self.assertTrue(names.isdisjoint({'open', 'eval', 'exec', 'semantic_target', 'oracle_step', 'load_official_rows', 'torch'}))

if __name__ == '__main__':
    unittest.main()

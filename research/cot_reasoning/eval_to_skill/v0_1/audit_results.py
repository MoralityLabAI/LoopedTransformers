"""Replay saved predictions and independently rescore; no model/optimizer calls."""
import ast
from collections import Counter, deque
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from research.cot_reasoning.eval_to_skill.v0_1.skill_engine import Card, compile_skill

def read(path): return json.loads(path.read_text())
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def reference(question):
    if question.startswith('Evaluate: '):
        def walk(n):
            if isinstance(n, ast.Constant) and type(n.value) is bool: return n.value
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not): return not walk(n.operand)
            if isinstance(n, ast.BoolOp) and isinstance(n.op, (ast.And, ast.Or)):
                values = [walk(v) for v in n.values]
                return all(values) if isinstance(n.op, ast.And) else any(values)
            raise ValueError('Invalid reference expression')
        value = walk(ast.parse(question[10:], mode='eval').body)
    else:
        lines = question.splitlines()
        anchor = lines[0].split()[1]
        value = lines[0].split()[-1] == 'true'
        query = lines[-1].split()[1]
        adjacent = {}
        for line in lines[1:-1]:
            a, relation, b = line.split()
            adjacent.setdefault(a, []).append((b, relation == '!='))
            adjacent.setdefault(b, []).append((a, relation == '!='))
        known, pending = {anchor: value}, deque([anchor])
        while pending:
            a = pending.popleft()
            for b, flip in adjacent[a]:
                if b not in known:
                    known[b] = known[a] != flip
                    pending.append(b)
        value = known[query]
    return str(value).lower()

def main():
    out = HERE / 'results'
    manifest, summary = read(out / 'manifest.json'), read(out / 'summary.json')
    for p, expected in read(out / 'source_freeze.json').items():
        assert digest(ROOT / p) == expected, p
    for p, expected in manifest['files'].items():
        assert digest(out / p) == expected, p
    questions = read(out / 'questions.json')
    labels = read(out / 'evaluator_labels.json')
    assert len(questions) == len({r['id'] for r in questions}) == 192
    assert len({hashlib.sha256(r['question'].encode()).hexdigest() for r in questions}) == 192
    assert set(labels) == {r['id'] for r in questions}
    for r in questions:
        assert reference(r['question']) == labels[r['id']]
        assert hashlib.sha256(r['question'].encode()).hexdigest() == r['question_sha256']
    compiled = {v['name']: compile_skill(Card.from_dict(v)) for v in read(HERE / 'cards.json')}
    primitive_table = {'not': (1,1,0,0), 'and': (0,0,0,1), 'or': (0,1,1,1), 'xor': (0,1,1,0)}
    replayed, steps, observed = 0, 0, {}
    for arm, expected in summary['result_hashes'].items():
        path = out / (arm + '.json')
        assert digest(path) == expected
        result = read(path)
        assert [r['id'] for r in result['records']] == [r['id'] for r in questions]
        correct = trace_correct = 0
        for q, record in zip(questions, result['records']):
            pending = deque(record['trace'])
            def replay(op, left, right):
                t = pending.popleft()
                assert (op, left, right) == (t['op'], t['left'], t['right'])
                return t['proposed']
            actual = compiled[q['family']].run(q['question'], replay)
            assert not pending
            assert actual == {k: record[k] for k in ('answer', 'trace', 'stages')}
            solved = actual['answer'] == labels[q['id']]
            exact_trace = all(t['applied'] == primitive_table[t['op']][2*t['left']+t['right']] for t in actual['trace'])
            assert record['correct'] == solved and record['primitive_trace_exact'] == exact_trace
            correct += solved
            trace_correct += exact_trace
            replayed += 1
            steps += len(actual['trace'])
        assert correct == result['correct'] == summary['counts'][arm]['correct']
        assert trace_correct == result['primitive_traces_exact'] == summary['counts'][arm]['primitive_traces_exact']
        observed[arm] = {'correct': correct, 'primitive_traces_exact': trace_correct}
    receipt = {'status': 'PASS', 'question_labels_independently_checked': 192, 'answers_replayed': replayed,
               'primitive_predictions_replayed': steps, 'counts_reproduced': observed,
               'label_distribution': dict(Counter(labels.values())), 'new_model_calls': 0, 'optimizer_steps': 0,
               'summary_sha256': digest(out / 'summary.json'), 'auditor_sha256': digest(Path(__file__)),
               'boundary': 'Saved-prediction execution replay, not a fresh model forward pass or an independent model replication.'}
    with (out / 'audit.json').open('x') as f: json.dump(receipt, f, indent=2, sort_keys=True)
    print(json.dumps(receipt))

if __name__ == '__main__': main()

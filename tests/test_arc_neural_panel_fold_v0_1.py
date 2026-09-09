import ast
import hashlib
import inspect
import itertools
import json
import unittest
from unittest.mock import patch

from research_gym.scripts import arc_neural_panel_fold_v0_1 as subject

cell = subject.common.transfer.cell


def ambiguity_pairs():
    return [
        {"input": [[1, 0, 0, 0, 2, 0], [0, 0, 0, 0, 0, 0]],
         "output": [[6, 6, 0], [0, 0, 0]]},
        {"input": [[0, 3, 0, 0, 0, 4], [0, 0, 0, 0, 0, 0]],
         "output": [[0, 6, 6], [0, 0, 0]]}]


def program(count=2, operator="OR", orientation=0):
    return {"orientation": orientation, "panel_count": count, "operator": operator,
            "mapping": {"0": 0, "1": 6}}


class PanelFoldCompilerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Compiler oracle fixture only, never claimed as trained-checkpoint accuracy.
        cls.table = [cell.semantic_target(state, instruction) for state, instruction in cell.local_examples()]

    def setUp(self):
        self.config = subject.load_config()
        self.runtime = subject.common.transfer.Runtime(self.table)
        self.module = subject.LearnedPanelFold(self.runtime, self.config)

    def test_exact_registered_candidate_inventory(self):
        programs = self.module.programs()
        self.assertEqual(len(programs), 120)
        self.assertEqual(len({json.dumps(p, sort_keys=True) for p in programs}), 120)
        self.assertEqual(programs[0], {"orientation": 0, "panel_count": 2, "operator": "AND"})
        self.assertEqual(programs[-1], {"orientation": 7, "panel_count": 8, "operator": "XOR"})
        for extra in ("source_index", "target", "width", "colors"):
            with self.assertRaises(subject.Refusal):
                self.module.draw([[1, 0]], {**program(), extra: 3})

    def test_all_948_oracle_fixture_folds_match_independent_state_reference(self):
        cases = 0
        for count in self.config["grammar"]["panel_counts"]:
            for bits in itertools.product((0, 1), repeat=count):
                for operator, mode in subject.MODES.items():
                    actual = self.module.fold(bits, operator)
                    state = cell.State(0, 0, 0)
                    expected = [subject.common.transfer.state_code(state)]
                    instructions = [cell.Instruction(2, 0, mode), cell.Instruction(0, bits[0], 0)]
                    for bit in bits[1:]:
                        instructions += [cell.Instruction(1, bit, 0), cell.Instruction(3, 0, 0)]
                    for instruction in instructions:
                        state = cell.oracle_step(state, instruction)
                        expected.append(subject.common.transfer.state_code(state))
                    self.assertEqual(bytes.fromhex(actual["states_hex"]), bytes(expected))
                    self.assertEqual(actual["state_sha256"], hashlib.sha256(bytes(expected)).hexdigest())
                    reference = int(all(bits)) if operator == "AND" else int(any(bits)) if operator == "OR" else sum(bits) % 2
                    self.assertEqual(actual["prediction"], reference)
                    self.assertEqual(actual["logical_semantic_steps"], 2 * count)
                    cases += 1
        self.assertEqual(cases, 948)

    def test_early_wrong_write_enters_later_operations_and_changes_output(self):
        normal, _ = self.module.draw([[0, 0, 0]], program(3), with_trace=True)
        changed, trace = self.module.draw([[0, 0, 0]], program(3), with_trace=True,
                                          force_pixel=0, force_step=1)
        states = bytes.fromhex(trace["pixel_folds"][0]["states_hex"])
        self.assertEqual(normal, [[0]])
        self.assertEqual(changed, [[6]])
        self.assertEqual(states[2] // 6, 1)
        self.assertTrue(all(state // 6 == 1 for state in states[2:]))
        self.assertEqual(self.module.draw([[0, 0, 0]], program(3))[0], normal)

    def test_wrong_mode_persists_into_combine_and_changes_output(self):
        normal, _ = self.module.draw([[1, 0]], program(2, "AND"), with_trace=True)
        changed, trace = self.module.draw([[1, 0]], program(2, "AND"), with_trace=True,
                                          force_pixel=0, force_step=0)
        states = bytes.fromhex(trace["pixel_folds"][0]["states_hex"])
        self.assertEqual((normal, changed), ([[0]], [[6]]))
        self.assertTrue(all(state % 3 == 1 for state in states[1:]))
        self.assertEqual(trace["pixel_folds"][0]["operator"], "AND")

    def test_invalid_predicted_symbol_preserves_partial_trace_and_refuses(self):
        invalid = subject.LearnedPanelFold(subject.common.transfer.Runtime([3] * 576), self.config)
        with self.assertRaisesRegex(subject.Refusal, "invalid_predicted_symbol") as caught:
            invalid.draw([[1, 0]], program(), with_trace=True)
        self.assertEqual(caught.exception.trace["pixel_folds"][0]["failed_step"], 0)
        self.assertEqual(caught.exception.trace["pixel_folds"][0]["states_hex"], "00")
        self.assertIsNone(invalid.execute([[1, 0]], {"programs": [program()]})[0])

    def test_or_xor_ambiguity_survives_and_overlap_refuses(self):
        rule, reason, attempts = self.module.fit(ambiguity_pairs())
        self.assertIsNone(reason)
        self.assertEqual(attempts, 120)
        self.assertEqual({p["operator"] for p in rule["programs"]}, {"OR", "XOR"})
        self.assertTrue({0, 2, 4, 6} <= {p["orientation"] for p in rule["programs"]})
        query = [[1, 0, 0, 2, 0, 0], [0, 0, 0, 0, 0, 0]]
        self.assertEqual(self.module.execute(query, rule), (None, "program_prediction_disagreement"))

    def test_new_overlap_demonstration_resolves_or_without_query_target(self):
        pairs = ambiguity_pairs() + [{"input": [[1, 0, 0, 2, 0, 0], [0, 0, 0, 0, 0, 0]],
                                     "output": [[6, 0, 0], [0, 0, 0]]}]
        rule, _, _ = self.module.fit(pairs)
        self.assertEqual({p["operator"] for p in rule["programs"]}, {"OR"})
        for pair in pairs:
            self.assertEqual(self.module.execute(pair["input"], rule)[0], pair["output"])

    def test_neural_path_has_no_exact_boolean_or_teacher_fallback(self):
        with patch.object(cell, "semantic_target", side_effect=AssertionError("teacher leak")), \
             patch.object(cell, "oracle_step", side_effect=AssertionError("oracle leak")):
            rule, _, _ = self.module.fit(ambiguity_pairs())
            self.assertIsNotNone(rule)
            for pair in ambiguity_pairs():
                self.assertEqual(self.module.execute(pair["input"], rule)[0], pair["output"])
        tree = ast.parse(inspect.getsource(subject.LearnedPanelFold))
        fold = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "fold")
        self.assertFalse(any(isinstance(n, (ast.BitAnd, ast.BitOr, ast.BitXor, ast.Mod)) for n in ast.walk(fold)))

    def test_wrong_predictions_change_fitting_and_never_infer_missing_class(self):
        wrong = subject.LearnedPanelFold(subject.common.transfer.Runtime([0] * 576), self.config)
        self.assertIsNone(wrong.fit(ambiguity_pairs())[0])
        self.assertIsNone(self.module.fit([{"input": [[0, 0]], "output": [[0]]}])[0])
        self.assertIsNone(self.module.fit([{"input": [[1, 0]], "output": [[6]]}])[0])

    def test_size_change_and_inverse_orientation_for_all_poses(self):
        pair = ambiguity_pairs()[0]
        for orientation in range(8):
            grid = subject.common.orient(pair["input"], orientation, inverse=True)
            expected = subject.common.orient(pair["output"], orientation, inverse=True)
            predicted, _ = self.module.draw(grid, program(orientation=orientation))
            self.assertEqual(predicted, expected)

    def test_panel_counts_and_operators_direct_rendering(self):
        for count in self.config["grammar"]["panel_counts"]:
            grid = [[1, 0] + [0, 2] * (count - 1)]
            for operator in subject.MODES:
                predicted, trace = self.module.draw(grid, program(count, operator), with_trace=True)
                bits = [[grid[0][2 * panel + c] != 0 for panel in range(count)] for c in range(2)]
                reference = [int(all(b)) if operator == "AND" else int(any(b)) if operator == "OR"
                             else sum(b) % 2 for b in bits]
                self.assertEqual(predicted, [[6 * b for b in reference]])
                self.assertEqual(trace["logical_semantic_steps"], 4 * count)

    def test_conditioned_nondivisible_panels_refuse_before_neural_steps(self):
        with patch.object(self.runtime, "step", side_effect=AssertionError("structural failure executed")):
            for count in self.config["grammar"]["panel_counts"]:
                canonical = [[1] + [0] * count] + [[0] * (count + 1) for _ in range(2)]
                for orientation in range(8):
                    grid = subject.common.orient(canonical, orientation, inverse=True)
                    with self.assertRaisesRegex(subject.Refusal, "unequal_or_empty_panels"):
                        self.module.draw(grid, program(count, orientation=orientation))

    def test_mapping_and_input_validation(self):
        for mapping in ({}, {"0": 0}, {"0": 1, "1": 1}, {"0": True, "1": 6}, {"0": 0, "1": 10}):
            with self.assertRaisesRegex(subject.Refusal, "mapping"):
                self.module.draw([[1, 0]], {**program(), "mapping": mapping})
        for grid in ([], [[]], [[1, 10]], [[True, 0]], [[1], [0, 0]], [[0] * 31]):
            with self.assertRaises(subject.Refusal):
                self.module.draw(grid, program())
        self.assertIsNone(self.module.fit([])[0])
        self.assertIsNone(self.module.fit([{}])[0])

    def test_cached_logical_budget_and_intervention_bounds(self):
        grid = [[0] * 30 for _ in range(30)]
        _, trace = self.module.draw(grid, program(3), with_trace=True)
        self.assertEqual(trace["logical_semantic_steps"], 1800)
        self.config["runtime"]["maximum_semantic_steps_per_program"] = 1799
        with self.assertRaisesRegex(subject.Refusal, "program_semantic_step_budget"):
            self.module.draw(grid, program(3))
        self.config["runtime"]["maximum_semantic_steps_per_program"] = 1800
        self.config["runtime"]["maximum_semantic_steps_per_inference"] = 1799
        self.assertIsNone(self.module.execute(grid, {"programs": [program(3)]})[0])
        for pixel, step in ((None, 1), (0, None), (1, 0), (0, 4)):
            with self.assertRaises(ValueError):
                self.module.draw([[1, 0]], program(), force_pixel=pixel, force_step=step)

    def test_omitted_target_never_changes_omitted_fit_or_prediction(self):
        pairs = ambiguity_pairs()
        before = self.module.evaluate(pairs, self.config)["omitted_demo_folds"][0]
        pairs[0]["output"][0][0] = 9
        after = self.module.evaluate(pairs, self.config)["omitted_demo_folds"][0]
        self.assertEqual(before["rule"], after["rule"])
        self.assertEqual(before["prediction"], after["prediction"])
        self.assertTrue(before["exact"])
        self.assertFalse(after["exact"])


if __name__ == "__main__":
    unittest.main()

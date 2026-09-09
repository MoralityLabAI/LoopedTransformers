import ast
import copy
import hashlib
import inspect
import unittest
from unittest.mock import patch

from research_gym.scripts import arc_neural_cyclic_broadcast_v0_1 as subject
from research_gym.scripts import arc_cyclic_broadcast_data_v0_1 as data


class CyclicBroadcastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Oracle fixture for compiler tests only: never a trained-checkpoint result.
        cls.table = [subject.transfer.cell.semantic_target(s, i)
                     for s, i in subject.transfer.cell.local_examples()]

    def setUp(self):
        self.config = subject.load_config()
        self.runtime = subject.transfer.Runtime(self.table)
        self.module = subject.LearnedCyclicBroadcast(self.runtime, self.config)
        self.program = {"orientation": 0, "extent_mode": "fill_available"}

    def test_orientation_convention_and_inverses(self):
        grid = [[1, 2, 3], [4, 5, 6]]
        expected = [
            [[1, 2, 3], [4, 5, 6]], [[4, 1], [5, 2], [6, 3]],
            [[6, 5, 4], [3, 2, 1]], [[3, 6], [2, 5], [1, 4]],
            [[3, 2, 1], [6, 5, 4]], [[1, 4], [2, 5], [3, 6]],
            [[4, 5, 6], [1, 2, 3]], [[6, 3], [5, 2], [4, 1]]]
        for pose in range(8):
            self.assertEqual(subject.orient(grid, pose), expected[pose])
            self.assertEqual(subject.orient(subject.orient(grid, pose), pose, inverse=True), grid)
            self.assertEqual(subject.orient(subject.orient(grid, pose, inverse=True), pose), grid)

    def test_exact_program_schema_no_input_or_target_identity(self):
        programs = self.module.programs()
        self.assertEqual(len(programs), 16)
        self.assertEqual(programs, [{"orientation": pose, "extent_mode": mode}
                                   for pose in range(8) for mode in
                                   ("fill_available", "two_cycles_only")])
        for extra in ("code", "width", "height", "output", "source_index"):
            with self.assertRaisesRegex(subject.Refusal, "invalid_program"):
                subject.parse(data.blank([1, 2], 6), {**self.program, extra: 2})

    def test_parser_rejects_invalid_shapes_colors_and_structure(self):
        for grid in ([], [[]], [[1], [5], [0], [0]],
                     [[1, 2], [5, 5], [0, 0]], [[True, 2], [5, 5], [0, 0], [0, 0]],
                     [[1, 10], [5, 5], [0, 0], [0, 0]], [[1, 2], [5], [0, 0], [0, 0]],
                     [[1, 2]] * 31, [None], None):
            with self.subTest(grid=grid):
                with self.assertRaises(subject.Refusal):
                    subject.parse(grid, self.program)
        with self.assertRaises(subject.Refusal):
            subject.parse(data.blank([1, 2], 4), {**self.program, "orientation": True})

    def test_bits_are_little_endian_and_bounded(self):
        self.assertEqual(subject.bits(21), (1, 0, 1, 0, 1))
        for value in (-1, 32, True, 1.0):
            with self.assertRaises(subject.Refusal):
                subject.bits(value)

    def test_exhaustive_equality_and_phase_compiler_with_oracle_fixture(self):
        equalities = 0
        for left in range(32):
            for right in range(32):
                result = self.runtime.compare(subject.bits(left), subject.bits(right))
                self.assertEqual(result["prediction"], int(left == right))
                self.assertEqual(result["semantic_steps"], 25)
                equalities += 1
        phases = 0
        for width in range(2, 31):
            for phase in range(width):
                event = self.module.advance(phase, width)
                self.assertEqual(event["next_phase"], (phase + 1) % width)
                self.assertEqual((event["left_integer"], event["right_integer"]), (phase + 1, width))
                phases += 1
        self.assertEqual((equalities, phases), (1024, 464))

    def test_literal_trace_and_no_unused_final_advance(self):
        grid = data.blank([1, 2, 4], 7)
        output, trace = self.module.draw(grid, self.program, with_trace=True)
        self.assertEqual(output, data.reference_render(grid))
        self.assertEqual(trace["phase_trajectory"], [0, 1, 2, 0, 1])
        self.assertEqual(len(trace["advances"]), 4)
        self.assertEqual(trace["logical_semantic_steps"], 100)
        self.assertEqual(trace["scheduled_semantic_steps"], 100)
        self.assertEqual(output[:2], grid[:2])
        for event in trace["advances"]:
            replay = self.runtime.compare(event["left_bits"], event["right_bits"], capture=True)
            self.assertEqual(hashlib.sha256(bytes(replay["states"])).hexdigest(),
                             event["comparison"]["state_sha256"])
        _, short = self.module.draw(data.blank([1, 2, 4], 4), self.program, with_trace=True)
        self.assertEqual(short["phase_trajectory"], [0, 1])
        self.assertEqual(short["logical_semantic_steps"], 25)

    def test_early_wrong_wrap_changes_written_color_and_future_operands(self):
        grid = data.blank([1, 2, 4], 7)
        normal, trace = self.module.draw(grid, self.program, with_trace=True)
        forced, altered = self.module.draw(grid, self.program, with_trace=True, force_advance=0)
        self.assertEqual(altered["phase_trajectory"], [0, 0, 1, 2, 0])
        self.assertEqual(altered["advances"][0]["next_phase"], 0)
        self.assertEqual(altered["advances"][1]["left_integer"], 1)
        self.assertEqual(trace["advances"][1]["left_integer"], 2)
        self.assertNotEqual(normal, forced)
        self.assertEqual(forced[3], [1, 1, 1])
        self.assertEqual(self.module.draw(grid, self.program)[0], normal)

    def test_wrong_wrap_produces_actual_out_of_bounds_refusal(self):
        with self.assertRaisesRegex(subject.Refusal, "phase_out_of_bounds") as caught:
            self.module.draw(data.blank([1, 2, 4], 7), self.program,
                             with_trace=True, force_advance=2)
        trace = caught.exception.trace
        self.assertEqual(trace["phase_trajectory"], [0, 1, 2])
        self.assertEqual(trace["advances"][-1]["next_phase"], 3)
        self.assertEqual(trace["advances"][-1]["comparison"]["prediction"], 0)
        self.assertEqual(trace["logical_semantic_steps"], 75)
        self.assertEqual(len(trace["written_rows"]), 3)

    def test_invalid_symbols_never_return_partial_output(self):
        module = subject.LearnedCyclicBroadcast(subject.transfer.Runtime([3] * 576), self.config)
        output, reason, traces = module.predict_trace(
            data.blank([1, 2, 4], 7), {"programs": [self.program]})
        self.assertIsNone(output)
        self.assertEqual(reason, "invalid_predicted_symbol")
        self.assertEqual(len(traces[0]["trace"]["written_rows"]), 1)
        self.assertEqual(traces[0]["trace"]["logical_semantic_steps"], 25)

    def test_wrong_runtime_changes_fitting_not_just_postfit_execution(self):
        module = subject.LearnedCyclicBroadcast(subject.transfer.Runtime([0] * 576), self.config)
        self.assertIsNone(module.fit(data.fixtures()["extent"]["pairs"])[0])

    def test_neural_path_cannot_call_reference_semantics(self):
        fixture = data.fixtures()["extent"]
        with patch.object(data, "reference_render", side_effect=AssertionError("reference leak")), \
             patch.object(data.ExactTeacher, "draw", side_effect=AssertionError("teacher leak")), \
             patch.object(subject.transfer.cell, "semantic_target", side_effect=AssertionError("target leak")), \
             patch.object(subject.transfer.cell, "oracle_step", side_effect=AssertionError("oracle leak")):
            rule, reason, _ = self.module.fit(fixture["pairs"])
            self.assertIsNone(reason)
            self.assertIsNotNone(rule)
            for pair in fixture["pairs"]:
                self.assertEqual(self.module.execute(pair["input"], rule)[0], pair["output"])
        tree = ast.parse(inspect.getsource(subject.LearnedCyclicBroadcast))
        self.assertFalse(any(isinstance(node, ast.Mod) for node in ast.walk(tree)))
        # Exact equality in this class may check budgets/indexes, never phase versus width.
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare):
                expression = ast.unparse(node)
                self.assertNotIn("incremented == width", expression)
                self.assertNotIn("phase + 1 == width", expression)

    def test_extent_ambiguity_retained_and_refuses_new_extent(self):
        fixture = data.fixtures()["extent"]
        rule, reason, attempts = self.module.fit(fixture["pairs"])
        self.assertEqual((reason, attempts), (None, 16))
        self.assertEqual({p["extent_mode"] for p in rule["programs"]},
                         {"fill_available", "two_cycles_only"})
        self.assertIn({"orientation": 0, "extent_mode": "two_cycles_only"}, rule["programs"])
        self.assertEqual(self.module.execute(fixture["query"], rule),
                         (None, fixture["expected_refusal"]))

    def test_orientation_ambiguity_not_deduplicated_on_fit_outputs(self):
        fixture = data.fixtures()["orientation"]
        rule, reason, _ = self.module.fit(fixture["pairs"])
        self.assertIsNone(reason)
        self.assertEqual({p["orientation"] for p in rule["programs"]}, {0, 4})
        output, error, traces = self.module.predict_trace(fixture["query"], rule)
        self.assertIsNone(output)
        self.assertEqual(error, fixture["expected_refusal"])
        self.assertEqual(len(traces), 2)

    def test_empty_incomplete_and_unsupported_fits_refuse(self):
        for pairs in ([], [{}], [{"input": [[1]]}], [{"input": [[1]], "output": []}]):
            self.assertIsNone(self.module.fit(pairs)[0])
        self.assertEqual(self.module.execute([[0]], {"programs": []}),
                         (None, "empty_version_space"))
        self.assertEqual(self.module.execute([[0]], None), (None, "empty_version_space"))

    def test_omitted_target_never_selects_the_program_or_prediction(self):
        fixture = data.fixtures()["extent"]
        pairs = copy.deepcopy(fixture["pairs"])
        before = self.module.evaluate(pairs, self.config)["omitted_demo_folds"][0]
        pairs[0]["output"][2][0] = 9
        after = self.module.evaluate(pairs, self.config)["omitted_demo_folds"][0]
        self.assertEqual(before["rule"], after["rule"])
        self.assertEqual(before["prediction"], after["prediction"])
        self.assertTrue(before["exact"])
        self.assertFalse(after["exact"])

    def test_budget_limits_hold_with_cached_comparisons(self):
        grid = data.blank([1, 2, 4], 30)
        _, trace = self.module.draw(grid, self.program, with_trace=True)
        self.assertEqual(trace["logical_semantic_steps"], 675)
        _, cached = self.module.draw(grid, self.program, with_trace=True)
        self.assertEqual(trace, cached)
        self.config["runtime"]["maximum_semantic_steps_per_program"] = 674
        with self.assertRaisesRegex(subject.Refusal, "program_semantic_step_budget"):
            self.module.draw(grid, self.program)
        self.config["runtime"]["maximum_semantic_steps_per_program"] = 675
        self.config["runtime"]["maximum_semantic_steps_per_inference"] = 674
        self.assertEqual(self.module.execute(grid, {"programs": [self.program]})[1],
                         "inference_semantic_step_budget_exceeded")

    def test_program_budget_and_intervention_index_validation(self):
        self.assertEqual(self.module.execute(data.blank([1, 2], 4),
                         {"programs": [self.program] * 17})[1], "program_budget_exceeded")
        self.config["grammar"]["maximum_program_candidates"] = 15
        self.assertEqual(self.module.fit(data.fixtures()["extent"]["pairs"])[1],
                         "program_budget_exceeded")
        for index in (-1, 4, True):
            with self.assertRaises(ValueError):
                self.module.draw(data.blank([1, 2, 4], 7), self.program, force_advance=index)

    def test_registered_corpus_determinism_counts_and_construction(self):
        corpus = data.generate(self.config)
        self.assertEqual(corpus, data.generate(self.config))
        positives = corpus["positives"]
        self.assertEqual(len(positives), 640)
        self.assertEqual(len({row["canonical_base"] for row in positives}), 80)
        self.assertEqual(sum(row["wrap_required"] for row in positives), 352)
        self.assertEqual(sum(not row["wrap_required"] for row in positives), 288)
        self.assertEqual(len(corpus["negatives"]), 112)
        self.assertEqual(len(corpus["references"]["equalities"]), 1024)
        self.assertEqual(len(corpus["references"]["phases"]), 464)
        for case in positives:
            program = case["program"]
            canonical = subject.orient(case["input"], program["orientation"])
            expected = subject.orient(case["output"], program["orientation"])
            self.assertEqual(len(canonical), case["height"])
            self.assertEqual(len(canonical[0]), case["width"])
            self.assertEqual(canonical[:2], expected[:2])
            for row in range(2, case["height"]):
                self.assertEqual(expected[row], [canonical[0][(row - 2) % case["width"]]] * case["width"])

    def test_all_constructed_positives_execute_with_oracle_fixture(self):
        for case in data.generate(self.config)["positives"]:
            output, trace = self.module.draw(case["input"], case["program"], with_trace=True)
            self.assertEqual(output, case["output"], case["case_id"])
            self.assertEqual(trace["logical_semantic_steps"], 25 * (case["height"] - 3))

    def test_all_negative_programs_refuse_structurally_before_runtime(self):
        with patch.object(self.runtime, "compare", side_effect=AssertionError("invalid structure executed")):
            for case in data.generate(self.config)["negatives"]:
                for program in self.module.programs():
                    with self.assertRaises(subject.Refusal, msg=case["case_id"]):
                        self.module.draw(case["input"], program)

    def test_reference_backend_is_independent_of_phase_execution(self):
        pair = data.fixtures()["extent"]["pairs"][0]
        with patch.object(subject.LearnedCyclicBroadcast, "advance", side_effect=AssertionError("phase reuse")):
            output, _ = data.ExactTeacher(self.config).draw(pair["input"], self.program)
            self.assertEqual(output, pair["output"])


if __name__ == "__main__":
    unittest.main()

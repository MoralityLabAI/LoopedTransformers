import json
from pathlib import Path
import unittest
from unittest.mock import patch
import torch
from research_gym.benchmarks import verified_reasoning_rollout_v0_6 as v

class RolloutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.config = json.loads(Path("configs/verified_reasoning_rollout_v0_6.json").read_text())

    def test_all_576_semantics_match_independent_reference(self):
        rows = v.local_examples()
        self.assertEqual(len(rows), 576)
        self.assertEqual(len(set(rows)), 576)
        for state, instruction in rows:
            target = v.semantic_target(state, instruction)
            next_state, valid = v.apply_symbol(state, instruction, target)
            self.assertTrue(valid)
            self.assertEqual(next_state, v.oracle_step(state, instruction))

    def test_all_legal_wrong_symbols_are_applied_literally(self):
        for state, instruction in v.local_examples():
            correct = v.semantic_target(state, instruction)
            expected = v.oracle_step(state, instruction)
            for symbol in range(v.legal_count(instruction)):
                if symbol == correct: continue
                actual, valid = v.apply_symbol(state, instruction, symbol)
                self.assertTrue(valid)
                self.assertNotEqual(actual, expected)

    def test_invalid_symbol_is_not_corrected(self):
        state = v.State(0, 0, 0)
        self.assertEqual(v.apply_symbol(state, v.Instruction(0, 1, 0), 9), (state, False))

    def test_wrong_write_changes_next_predictor_input_without_oracle(self):
        program = v.Program("dependency", v.State(0, 0, 0),
                            (v.Instruction(0, 1, 0), v.Instruction(4, 0, 0)))
        received = []
        def wrong_predictor(rows):
            received.extend(rows)
            return [0 for _ in rows]
        with patch.object(v, "semantic_target", side_effect=AssertionError("Teacher used")), \
             patch.object(v, "oracle_step", side_effect=AssertionError("Oracle used")):
            traces, records = v.rollout([program], wrong_predictor)
        self.assertEqual(received[1][0], v.State(0, 0, 0))
        self.assertTrue(records[0][0]["valid"])
        self.assertEqual(traces[0][-1], v.State(0, 0, 0))
        self.assertEqual(v.oracle_trace(program)[-1], v.State(1, 1, 0))

    def test_forced_error_flows_to_subsequent_semantic_choices(self):
        program = v.Program("forced", v.State(0, 0, 0),
                            (v.Instruction(0, 1, 0), v.Instruction(4, 0, 0)))
        predictor = lambda rows: [v.semantic_target(s, i) for s, i in rows]
        normal, _ = v.rollout([program], predictor)
        forced, records = v.rollout([program], predictor, force_first=True)
        self.assertEqual(normal[0][-1], v.State(1, 1, 0))
        self.assertEqual(forced[0][-1], v.State(0, 0, 0))
        self.assertEqual(records[0][0]["proposal"], 1)
        self.assertEqual(records[0][0]["applied"], 0)

    def test_final_reconvergence_does_not_hide_trace_error(self):
        program = v.Program("overwrite", v.State(0, 0, 0),
                            (v.Instruction(0, 1, 0), v.Instruction(0, 0, 0)))
        traces, records = v.rollout([program], lambda rows: [0 for _ in rows])
        metrics = v.trace_metrics([program], traces, records)
        self.assertEqual(metrics["whole_trace_exactness"], 0)
        self.assertEqual(metrics["final_state_exactness"], 1)

    def test_oracle_solves_all_unique_programs_and_counterfactuals(self):
        programs = v.make_programs(self.config)
        self.assertEqual(len(programs), 320)
        self.assertEqual(programs, v.make_programs(self.config))
        class Oracle:
            predict = staticmethod(lambda rows: [v.semantic_target(s, i) for s, i in rows])
        evaluation = v.evaluate(Oracle(), self.config)
        self.assertEqual(evaluation["whole_trace_exactness"], 1)
        self.assertEqual(evaluation["counterfactual_trace_exactness"], 1)
        self.assertTrue(evaluation["forced_error_enters_state"])
        self.assertEqual(evaluation["invalid_outputs"], 0)

    def test_matched_counts_and_state_ablation(self):
        models = [v.Cell(self.config["model"], p).eval() for p in v.POLICIES]
        self.assertEqual(len({sum(p.numel() for p in m.parameters()) for m in models}), 1)
        rows = [(v.State(0, 0, 0), v.Instruction(3, 0, 0)),
                (v.State(1, 1, 2), v.Instruction(3, 0, 0))]
        output = models[1](v.features(rows))
        torch.testing.assert_close(output[0], output[1], rtol=0, atol=0)

    def test_aggregate_refuses_missing_runs(self):
        with self.assertRaises(ValueError):
            v.aggregate(self.config, [])

if __name__ == "__main__":
    unittest.main()

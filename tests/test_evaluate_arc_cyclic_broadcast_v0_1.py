import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from research_gym.scripts import arc_neural_cyclic_broadcast_v0_1 as compiler
from research_gym.scripts import arc_cyclic_broadcast_data_v0_1 as data
from research_gym.scripts import evaluate_arc_cyclic_broadcast_v0_1 as subject


class CyclicEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.config = compiler.load_config()

    def test_registered_matrix_and_frozen_inputs_without_predictions(self):
        with patch.object(compiler.transfer.cell.Cell, "predict", side_effect=AssertionError("premature scoring")):
            identity = subject.frozen_inputs(compiler.DEFAULT_CONFIG)
        self.assertEqual(len(identity["checkpoints"]), 9)
        self.assertEqual([row["parameters"] for row in identity["checkpoints"]], [9796] * 9)
        self.assertEqual([(row["policy"], row["seed"]) for row in identity["checkpoints"]],
                         subject.matrix(self.config))
        self.assertEqual(len(identity["source_hashes"]), 3)
        self.assertFalse(identity["closed_predecessor_gates"]["equivariance"])

    def test_corpus_audit_rejects_reference_corruption_and_denominator_changes(self):
        corpus = data.generate(self.config)
        counts, failures = subject.corpus_checks(corpus, self.config)
        self.assertEqual(failures, [])
        self.assertGreater(counts["distinct_positive_inputs"], 0)
        self.assertLessEqual(counts["distinct_negative_inputs"], 112)
        corpus["positives"][0]["output"][2][0] = 0
        corpus["references"]["equalities"][0]["expected"] = 0
        corpus["references"]["phases"][0]["expected"] = 0
        corpus["negatives"].pop()
        _, failures = subject.corpus_checks(corpus, self.config)
        self.assertIn("count:negative_cases", failures)
        self.assertIn("equality_references", failures)
        self.assertIn("phase_references", failures)
        self.assertTrue(any(value.startswith("positive_reference:") for value in failures))

    def test_writer_is_exclusive_and_digest_canonical(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            subject.write_json(path, {"z": 2, "a": 1})
            with self.assertRaises(FileExistsError):
                subject.write_json(path, {"z": 0})
            self.assertEqual(subject.read_json(path), {"a": 1, "z": 2})
        self.assertEqual(subject.digest({"a": 1, "z": 2}), subject.digest({"z": 2, "a": 1}))

    def test_preparation_preserves_failed_corpus_and_forbids_regeneration(self):
        with tempfile.TemporaryDirectory() as directory:
            config = copy.deepcopy(self.config)
            config["outputs"]["directory"] = str(Path(directory) / "experiment")
            config_path = Path(directory) / "config.json"
            subject.write_json(config_path, config)
            corpus = data.generate(config)
            corpus["positives"].pop()
            with patch.object(subject, "frozen_inputs", return_value={"registration_sha256": "fixture"}), \
                 patch.object(data, "generate", return_value=corpus):
                with self.assertRaisesRegex(RuntimeError, "Preparation failed"):
                    subject.prepare(config_path)
                saved = subject.read_json(Path(config["outputs"]["directory"]) / "manifest.json")
                self.assertEqual(saved["status"], "failed")
                self.assertIn("count:positive_cases", saved["failures"])
                with self.assertRaisesRegex(RuntimeError, "Refusing to regenerate"):
                    subject.prepare(config_path)

    def test_probes_expose_actual_state_and_both_ambiguities(self):
        table = [compiler.transfer.cell.semantic_target(s, i)
                 for s, i in compiler.transfer.cell.local_examples()]
        module = compiler.LearnedCyclicBroadcast(compiler.transfer.Runtime(table), self.config)
        result = subject.probes(module, data.fixtures(), True)
        self.assertTrue(all(row["passed"] for row in result["ambiguity"].values()))
        self.assertTrue(result["interventions"]["early_passed"])
        self.assertTrue(result["interventions"]["boundary_passed"])
        self.assertEqual(result["interventions"]["boundary"]["trace"]["advances"][-1]["next_phase"], 3)

    def test_failed_runtime_probes_are_failures_not_exceptions_or_repairs(self):
        module = compiler.LearnedCyclicBroadcast(compiler.transfer.Runtime([3] * 576), self.config)
        result = subject.probes(module, data.fixtures(), True)
        self.assertFalse(result["interventions"]["early_passed"])
        self.assertFalse(result["interventions"]["boundary_passed"])
        self.assertFalse(any(row["passed"] for row in result["ambiguity"].values()))
        local = subject.local_cases(module, data.generate(self.config))
        self.assertEqual(len(local["equalities"]), 1024)
        self.assertEqual(len(local["phases"]), 464)
        self.assertFalse(any(row["exact"] for row in local["equalities"] + local["phases"]))

    def test_score_covers_denominators_and_omitted_fold_trace_isolation(self):
        # Synthetic oracle fixture only; no trained checkpoint or live ARC scoring.
        table = [compiler.transfer.cell.semantic_target(s, i)
                 for s, i in compiler.transfer.cell.local_examples()]
        module = compiler.LearnedCyclicBroadcast(compiler.transfer.Runtime(table), self.config)
        pairs = data.fixtures()["extent"]["pairs"]
        def fake_arc(config_path, evaluator):
            before = evaluator(pairs, self.config)
            changed = copy.deepcopy(pairs)
            changed[0]["output"][2][0] = 9
            after = evaluator(changed, self.config)
            first, altered = before["omitted_demo_folds"][0], after["omitted_demo_folds"][0]
            self.assertEqual(first["execution_traces"], altered["execution_traces"])
            self.assertEqual(first["prediction"], altered["prediction"])
            self.assertNotEqual(first["exact"], altered["exact"])
            return {"selected_tasks": 90, "official_rows_evaluated": 0,
                    "protected_evaluation_accessed": False, "accepted_source_indices": [[2457]]}
        with patch.object(subject.base, "run", side_effect=fake_arc):
            result = subject.score(compiler.DEFAULT_CONFIG, module, data.generate(self.config), True)
        self.assertEqual(result["summary"]["positive_exact"], 640)
        self.assertEqual(result["summary"]["negative_exact"], 112)
        self.assertEqual(result["summary"]["wrap_required_exact"], 352)
        self.assertEqual(result["summary"]["equality_exact"], 1024)
        self.assertEqual(result["summary"]["phase_exact"], 464)


if __name__ == "__main__":
    unittest.main()

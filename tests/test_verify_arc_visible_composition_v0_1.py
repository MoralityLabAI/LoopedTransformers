import json
from pathlib import Path
import tempfile
import unittest
from research_gym.scripts.arc_visible_composition_v0_1 import sha, search
from research_gym.scripts.verify_arc_visible_composition_v0_1 import verify


class ReplayAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        pairs = [{"input": [[1]], "output": [[3]]}]
        row = dict(split="fit", is_augmented=False, label="REFUSE", source_index=7,
                   source_indices=[7], canonical_sha256="fixture", pairs=pairs)
        self.write("source.jsonl", row)
        self.write("baseline.json", dict(split="training", evaluation_target_leakage=False, failures=[{"source_index": 7}]))
        (self.root / "catalog.py").write_text("def increment(grid):\n    return [[c + 1 for c in row] for row in grid]\n")
        limits = dict(maximum_grid_height=30, maximum_grid_width=30, maximum_depth=3,
                      maximum_operator_attempts_per_task=20, maximum_retained_states=10)
        self.config = dict(search=limits, operators=["increment"], boundaries=["fit-only fixture"])
        for key, name in [("source", "source.jsonl"), ("baseline", "baseline.json"), ("catalog", "catalog.py")]:
            self.config[key] = dict(path=name, sha256=sha(self.root / name))
        self.write("config.json", self.config)
        found = search(pairs, [("increment", lambda g: [[c+1 for c in r] for r in g])], limits)
        found.update(canonical_sha256="fixture", source_indices=[7], independent_replay_exact=True)
        self.result = dict(status="diagnostic_complete", registration_sha256=sha(self.root / "config.json"),
                           inputs={key: self.config[key] for key in ("source", "baseline", "catalog")},
                           selected_original_fit_tasks=1, baseline_failure_rows=1, results=[found],
                           official_rows_evaluated=0, protected_evaluation_accessed=False,
                           boundaries=self.config["boundaries"], visible_exact_matches=1, multistep_matches=1,
                           decision="candidate_trace_data_available")

    def write(self, name, value):
        (self.root / name).write_text(json.dumps(value), encoding="utf-8")

    def audit(self):
        self.write("result.json", self.result)
        return verify(self.root / "config.json", self.root / "result.json", self.root)

    def test_valid_trace_passes(self):
        receipt = self.audit()
        self.assertEqual(receipt["demonstration_states_replayed"], 3)
        self.assertEqual(receipt["multistep_matches_replayed"], 1)

    def test_corrupt_intermediate_is_rejected(self):
        self.result["results"][0]["trace"][1][0][0][0] = 8
        with self.assertRaisesRegex(ValueError, "Intermediate replay"):
            self.audit()

    def test_identity_mismatch_is_rejected(self):
        self.result["results"][0]["source_indices"] = [8]
        with self.assertRaisesRegex(ValueError, "identity"):
            self.audit()

    def test_budget_violation_is_rejected(self):
        self.result["results"][0]["attempts"] = 21
        with self.assertRaisesRegex(ValueError, "Attempt cap"):
            self.audit()

    def test_changed_input_is_rejected(self):
        self.write("source.jsonl", {})
        with self.assertRaisesRegex(ValueError, "Input mismatch"):
            self.audit()

    def test_incorrect_aggregate_is_rejected(self):
        self.result["multistep_matches"] = 0
        with self.assertRaisesRegex(ValueError, "Aggregate mismatch"):
            self.audit()


if __name__ == "__main__":
    unittest.main()

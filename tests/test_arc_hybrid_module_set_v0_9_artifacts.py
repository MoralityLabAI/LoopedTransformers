"""Independent audit of the registered v0.9 integration artifact."""
from pathlib import Path
import json
import unittest

from research_gym.scripts import arc_hybrid_module_set_v0_9 as hybrid


class HybridV9ArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = hybrid.audit.read_json(hybrid.DEFAULT_CONFIG)
        cls.result = hybrid.audit.read_json(cls.config["outputs"]["result"])
        cls.receipt = hybrid.audit.read_json(cls.config["outputs"]["replay"])
        cls.old = hybrid.audit.read_json(cls.config["components"]["base_result"]["path"])
        operator = hybrid.audit.read_json(cls.config["components"]["operator_config"]["path"])
        prior = hybrid.audit.read_json(operator["prior_registration"])
        root = Path(operator["source_root"])
        baseline = hybrid.audit.read_json(root / prior["baseline"]["path"])
        with (root / prior["source"]["path"]).open(encoding="utf-8") as stream:
            cls.rows = hybrid.cyclic.base.select_rows(
                (json.loads(line) for line in stream if line.strip()),
                {r["source_index"] for r in baseline["failures"]})

    def test_raw_full_and_omitted_predictions_against_visible_demonstrations(self):
        self.assertEqual(len(self.rows), 90)
        self.assertEqual(len(self.result["results"]), 90)
        accepted = []
        for case, measured, old in zip(self.rows, self.result["results"], self.old["results"]):
            self.assertEqual(measured["source_indices"], case["source_indices"])
            self.assertEqual(measured["canonical_sha256"], case["canonical_sha256"])
            self.assertEqual(len(measured["full_predictions"]), len(case["pairs"]))
            full = bool(measured["bundle"]) and all(
                output == pair["output"] for output, pair in zip(measured["full_predictions"], case["pairs"]))
            self.assertEqual(measured["full_fit_exact"], full)
            self.assertEqual({k: v for k, v in measured["bundle"].items() if k != "cyclic_broadcast"},
                             old["bundle"])
            self.assertEqual(len(measured["omitted_demo_folds"]), len(case["pairs"]))
            for index, (fold, old_fold) in enumerate(zip(measured["omitted_demo_folds"], old["omitted_demo_folds"])):
                self.assertEqual(fold["omitted_pair_index"], index)
                self.assertEqual(fold["exact"], fold["prediction"] is not None
                                 and fold["prediction"] == case["pairs"][index]["output"])
                self.assertEqual({k: v for k, v in fold["bundle"].items() if k != "cyclic_broadcast"},
                                 old_fold["bundle"])
            omitted = len(case["pairs"]) >= 2 and all(f["exact"] for f in measured["omitted_demo_folds"])
            self.assertEqual(measured["all_omitted_demonstrations_exact"], omitted)
            if full and omitted:
                accepted.extend(case["source_indices"])
        reported = sorted(i for ids in self.result["accepted_source_indices"] for i in ids)
        self.assertEqual(reported, sorted(accepted))
        self.assertTrue(set(self.config["old_accepted_sources"]) <= set(accepted))
        self.assertIn(2457, accepted)
        self.assertEqual(self.result["newly_accepted_sources"],
                         sorted(set(accepted) - set(self.config["old_accepted_sources"])))
        self.assertEqual(self.result["lost_previous_sources"], [])

    def test_receipt_all_gates_and_actual_runtime_identities(self):
        result, receipt = self.result, self.receipt
        self.assertEqual(receipt["result_sha256"],
                         hybrid.cyclic.base.sha(Path(self.config["outputs"]["result"])))
        self.assertEqual(set(receipt["gates"]), set(self.config["gates"]))
        self.assertTrue(all(receipt["gates"].values()))
        self.assertEqual(receipt["status"], "full_integrated_checkpoint_replay_exact")
        self.assertTrue(receipt["verified_v0_9_candidate"])
        self.assertEqual(result["inherited_records_sha256"], hybrid.audit.digest(self.old["results"]))
        self.assertEqual(result["inherited_records_sha256"], result["frozen_inherited_records_sha256"])
        identity = result["actual_identity"]
        self.assertEqual(identity["neural_table_sha256"], self.old["neural_table_sha256"])
        self.assertEqual(identity["relational_table_sha256"], self.old["relational_table_sha256"])
        self.assertEqual(identity["relational_table_sha256"], identity["cyclic_table_sha256"])
        self.assertEqual(identity["relational_checkpoint"], self.old["relational_checkpoint"])
        self.assertTrue(identity["cyclic_shares_relational_runtime"])
        self.assertTrue(identity["affine_shares_relational_runtime"])
        self.assertEqual(result["neural_optimizer_steps"], 0)
        self.assertEqual(result["official_rows_evaluated"], 0)
        self.assertFalse(result["protected_evaluation_accessed"])
        self.assertFalse(receipt["environment_mastery_established"])

    def test_joint_ambiguity_and_forced_state_evidence(self):
        probes = self.result["compatibility_probes"]
        for name in ("extent", "orientation"):
            joint = probes["joint"][name]
            self.assertIsNone(joint["prediction"])
            self.assertIsNotNone(joint["reason"])
            programs = joint["bundle"]["cyclic_broadcast"]["programs"]
            if name == "extent":
                self.assertEqual({p["extent_mode"] for p in programs},
                                 {"fill_available", "two_cycles_only"})
            else:
                self.assertEqual({p["orientation"] for p in programs}, {0, 4})
        intervention = probes["operator"]["interventions"]
        self.assertEqual(intervention["early"]["trace"]["phase_trajectory"], [0, 0, 1, 2, 0])
        self.assertEqual(intervention["early"]["trace"]["advances"][1]["left_integer"], 1)
        self.assertNotEqual(intervention["early"]["prediction"], intervention["normal"]["prediction"])
        self.assertIsNone(intervention["boundary"]["prediction"])
        self.assertEqual(intervention["boundary"]["reason"], "phase_out_of_bounds")
        self.assertEqual(intervention["boundary"]["trace"]["advances"][-1]["next_phase"], 3)


if __name__ == "__main__":
    unittest.main()

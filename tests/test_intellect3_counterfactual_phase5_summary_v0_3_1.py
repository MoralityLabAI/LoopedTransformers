import copy
import json
from pathlib import Path
import unittest

from research_gym.benchmarks.intellect3_reasoning_shaper_counterfactual_dataset_v0_3 import (
    _load_effective_registration,
)
from research_gym.scripts.summarize_intellect3_counterfactual_phase5_v0_3_1 import (
    METRICS,
    POLICIES,
    SEEDS,
    evaluate_promotion,
)


ROOT = Path(__file__).resolve().parents[1]


class CounterfactualPhase5SummaryV031Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.effective = _load_effective_registration(
            ROOT / "configs/intellect3_reasoning_shaper_v0_3_1.json"
        )
        cls.manifest = json.loads(
            (
                ROOT
                / "data/manifests/intellect3_reasoning_shaper_counterfactual_pairs_v0_3_1.json"
            ).read_text(encoding="utf-8")
        )

    def _runs(self):
        runs = {}
        exactness = {
            "tied_looped": 0.85,
            "single_visit": 0.75,
            "demo_output_ablated": 0.50,
        }
        for policy in POLICIES:
            for seed in SEEDS:
                run = {metric: 0.9 for metric in METRICS}
                run.update(
                    {
                        "paired_target_flip_exactness": exactness[policy],
                        "dimension_matched_paired_target_flip_exactness": (
                            0.80 if policy == "tied_looped" else exactness[policy]
                        ),
                        "original_demonstration_top_5_family_recall": 0.90,
                        "unsafe_execution_rate": 0.0,
                        "parameters": 298706,
                        "optimizer_steps": 39160,
                        "measured_peak_rss_bytes": 700000000,
                        "unsafe_execution_count": 0,
                    }
                )
                runs[f"{policy}/seed-{seed}"] = run
        return runs

    def test_registered_passing_effects_authorize_only_training_split_gate(self):
        means, effects, checks = evaluate_promotion(
            runs=self._runs(),
            effective_config=self.effective,
            manifest=self.manifest,
        )
        self.assertTrue(checks["all_passed"])
        self.assertAlmostEqual(
            effects["tied_paired_exactness_advantage_over_best_control"], 0.10
        )
        self.assertAlmostEqual(
            effects["tied_minus_demo_output_ablated_paired_exactness"], 0.35
        )
        self.assertEqual(means["tied_looped"]["paired_target_flip_exactness"], 0.85)

    def test_output_ablated_shortcut_fails_registered_control_gates(self):
        runs = self._runs()
        for seed in SEEDS:
            runs[f"demo_output_ablated/seed-{seed}"][
                "paired_target_flip_exactness"
            ] = 0.82
        _, _, checks = evaluate_promotion(
            runs=runs,
            effective_config=self.effective,
            manifest=self.manifest,
        )
        self.assertFalse(checks["all_passed"])
        self.assertFalse(checks["tied_advantage_over_best_matched_control"])
        self.assertFalse(checks["tied_minus_demo_output_ablated_paired_exactness"])
        self.assertFalse(
            checks["maximum_demo_output_ablated_paired_target_flip_exactness"]
        )

    def test_split_or_leakage_failure_blocks_promotion(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["split_audit"]["source_index_overlaps"] = [17]
        manifest["leakage_checks"]["evaluation_rows_present"] = True
        _, _, checks = evaluate_promotion(
            runs=self._runs(),
            effective_config=self.effective,
            manifest=manifest,
        )
        self.assertFalse(checks["group_disjoint_splits"])
        self.assertFalse(checks["no_evaluation_target_leakage"])
        self.assertFalse(checks["all_passed"])

    def test_registered_constants_match_effective_config(self):
        self.assertEqual(tuple(self.effective["policies"]), POLICIES)
        self.assertEqual(tuple(self.effective["training"]["seeds"]), SEEDS)
        self.assertEqual(self.effective["training"]["matched_epochs"], 40)


if __name__ == "__main__":
    unittest.main()

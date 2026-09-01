import json
import math
from pathlib import Path
import tempfile
import unittest

from research_gym.scripts.summarize_intellect3_candidate_reasoning_phasec_v0_2 import (
    POLICIES,
    SEEDS,
    aggregate_phasec,
)


ROOT = Path(__file__).resolve().parents[1]


class CandidateReasoningPhaseCSummaryTests(unittest.TestCase):
    def test_real_matched_result_fails_only_registered_comparative_gates(self) -> None:
        result = aggregate_phasec(
            ROOT / "experiments/intellect3_reasoning_shaper_v0_2",
            ROOT / "data/datasets/intellect3_reasoning_shaper_candidates_v0_2.jsonl",
            ROOT / "data/manifests/intellect3_reasoning_shaper_candidates_v0_2.json",
            ROOT / "configs/intellect3_reasoning_shaper_v0_2.json",
        )
        self.assertEqual(result["status"], "failed_registered_promotion_gate")
        means = result["policy_means"]
        self.assertEqual(means["tied_looped"]["top_5_family_recall"], 1.0)
        self.assertTrue(
            math.isclose(
                means["single_visit"]["top_5_family_recall"],
                0.9866666666666667,
            )
        )
        self.assertEqual(
            means["demo_output_ablated"]["top_5_family_recall"], 1.0
        )
        self.assertEqual(
            result["promotion_gate"]["failed_checks"],
            [
                "demo_output_ablation_drop",
                "tied_advantage_over_best_control",
            ],
        )
        self.assertTrue(result["candidate_dataset_audit"]["group_disjoint_splits"])
        self.assertTrue(
            result["candidate_dataset_audit"][
                "every_holdout_non_refuse_family_fit_supported"
            ]
        )
        self.assertFalse(result["decision"]["promote_to_exact_gate_integration"])

    def test_identity_mismatch_is_rejected(self) -> None:
        source_config = json.loads(
            (ROOT / "configs/intellect3_reasoning_shaper_v0_2.json").read_text()
        )
        source_config["policies"] = list(reversed(POLICIES))
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            config = tmp_path / "config.json"
            config.write_text(json.dumps(source_config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "registered policy mismatch"):
                aggregate_phasec(
                    tmp_path,
                    tmp_path / "missing.jsonl",
                    tmp_path / "missing.json",
                    config,
                )

    def test_registered_constants_match_config(self) -> None:
        config = json.loads(
            (ROOT / "configs/intellect3_reasoning_shaper_v0_2.json").read_text()
        )
        self.assertEqual(tuple(config["policies"]), POLICIES)
        self.assertEqual(tuple(config["training"]["seeds"]), SEEDS)


if __name__ == "__main__":
    unittest.main()

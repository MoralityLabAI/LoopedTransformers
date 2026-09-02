import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from research_gym.neural.candidate_reasoning_shaper import CandidateReasoningShaper
from research_gym.neural.counterfactual_candidate_reasoning_training import (
    deterministic_counterfactual_metrics,
)
from research_gym.scripts.validate_intellect3_counterfactual_smoke_v0_3_1 import (
    build_smoke_receipt,
)


ROOT = Path(__file__).resolve().parents[1]


class CounterfactualSmokeValidationV031Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        manifest = json.loads(
            (
                ROOT
                / "data/manifests/intellect3_reasoning_shaper_counterfactual_pairs_v0_3_1.json"
            ).read_text(encoding="utf-8")
        )
        cls.registration_hash = manifest["registration"]["sha256"]
        cls.dataset_hash = manifest["dataset"]["sha256"]
        cls.manifest_path = (
            ROOT
            / "data/manifests/intellect3_reasoning_shaper_counterfactual_pairs_v0_3_1.json"
        )
        cls.manifest_hash = __import__("hashlib").sha256(
            cls.manifest_path.read_bytes()
        ).hexdigest()
        cls.candidate_manifest_hash = manifest["inputs"]["candidate_manifest"][
            "sha256"
        ]
        candidate_manifest = json.loads(
            (ROOT / manifest["inputs"]["candidate_manifest"]["path"]).read_text(
                encoding="utf-8"
            )
        )
        cls.tokens = tuple(
            candidate_manifest["candidate_dataset"]["candidate_token_vocabulary"]
        )

    def _metrics(self):
        holdout = {
            "paired_target_flip_exactness": 0.8,
            "dimension_matched_paired_target_flip_exactness": 0.8,
            "counterfactual_top_1_family_recall": 0.8,
            "counterfactual_top_5_family_recall": 0.9,
            "original_demonstration_top_5_family_recall": 0.9,
            "binary_compatibility_auc": 0.9,
            "binary_cross_entropy": 0.2,
            "refuse_precision": 0.0,
            "refuse_recall": 0.0,
            "mean_exact_gate_candidate_evaluations": 1.2,
            "unsafe_execution_count": 0.0,
            "unsafe_execution_rate": 0.0,
            "pairs": 370.0,
            "dimension_matched_pairs": 265.0,
            "candidate_examples": 14800.0,
        }
        return {
            "schema": "intellect3-counterfactual-candidate-training-metrics-v0.3.1",
            "policy": "tied_looped",
            "seed": 251,
            "epochs": 5,
            "fit_pairs": 7828,
            "pair_batch_size": 8,
            "parameters": 298706,
            "pairwise_margin": 1.0,
            "pairwise_loss_weight": 1.0,
            "binary_cross_entropy_weight": 0.25,
            "registration_sha256": self.registration_hash,
            "counterfactual_dataset_sha256": self.dataset_hash,
            "counterfactual_manifest_sha256": self.manifest_hash,
            "candidate_manifest_sha256": self.candidate_manifest_hash,
            "deterministic": {
                "epoch_losses": [
                    {
                        "epoch": float(index + 1),
                        "total": 1.0,
                        "pairwise": 0.8,
                        "binary_cross_entropy": 0.8,
                    }
                    for index in range(5)
                ],
                "calibration_history": [
                    {"epoch": float(index + 1), **holdout} for index in range(5)
                ],
                "selected_epoch": 5,
                "grouped_holdout": holdout,
                "optimizer_steps": 4895,
                "finite_gradients": True,
            },
            "measured_peak_rss_bytes": 600000000,
            "wall_clock_seconds": 10.0,
            "unsafe_execution_count": 0,
            "unsafe_execution_rate": 0.0,
        }

    def _artifacts(self, directory: Path, *, changed_tensor=False, changed_metric=False):
        first = self._metrics()
        second = copy.deepcopy(first)
        if changed_metric:
            second["deterministic"]["epoch_losses"][0]["total"] = 1.1
        model = CandidateReasoningShaper(
            candidate_token_vocabulary_size=len(self.tokens) + 1
        )
        first_state = model.state_dict()
        second_state = {key: value.clone() for key, value in first_state.items()}
        if changed_tensor:
            key = next(iter(second_state))
            second_state[key].view(-1)[0] += 1.0
        paths = {}
        for label, metrics, state in (
            ("run1", first, first_state),
            ("run2", second, second_state),
        ):
            metrics_path = directory / f"{label}_metrics.json"
            deterministic_path = directory / f"{label}_deterministic.json"
            checkpoint_path = directory / f"{label}_checkpoint.pt"
            metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
            deterministic_path.write_bytes(deterministic_counterfactual_metrics(metrics))
            torch.save(
                {
                    "model_state_dict": state,
                    "policy": "tied_looped",
                    "seed": 251,
                    "token_vocabulary": self.tokens,
                    "metrics": metrics["deterministic"],
                    "registration_sha256": self.registration_hash,
                    "counterfactual_dataset_sha256": self.dataset_hash,
                    "counterfactual_manifest_sha256": self.manifest_hash,
                },
                checkpoint_path,
            )
            paths[label] = (metrics_path, deterministic_path, checkpoint_path)
        return paths

    def _receipt(self, paths):
        return build_smoke_receipt(
            config_path=ROOT / "configs/intellect3_reasoning_shaper_v0_3_1.json",
            dataset_path=ROOT
            / "data/datasets/intellect3_reasoning_shaper_counterfactual_pairs_v0_3_1.jsonl",
            manifest_path=self.manifest_path,
            dataset_receipt_path=ROOT
            / "experiments/intellect3_reasoning_shaper_v0_3_1/phase2_counterfactual_dataset_receipt.json",
            run1_metrics_path=paths["run1"][0],
            run1_deterministic_path=paths["run1"][1],
            run1_checkpoint_path=paths["run1"][2],
            run2_metrics_path=paths["run2"][0],
            run2_deterministic_path=paths["run2"][1],
            run2_checkpoint_path=paths["run2"][2],
        )

    def test_identical_registered_runs_pass(self):
        with TemporaryDirectory() as directory:
            receipt = self._receipt(self._artifacts(Path(directory)))
        self.assertEqual(receipt["status"], "passed")
        self.assertTrue(receipt["checks"]["all_passed"])
        self.assertTrue(receipt["decision"]["matched_experiment_authorized"])

    def test_changed_tensor_blocks_smoke(self):
        with TemporaryDirectory() as directory:
            receipt = self._receipt(
                self._artifacts(Path(directory), changed_tensor=True)
            )
        self.assertEqual(receipt["status"], "failed_smoke_gate")
        self.assertFalse(receipt["checks"]["checkpoint_tensors_bit_identical"])
        self.assertFalse(receipt["decision"]["matched_experiment_authorized"])

    def test_changed_deterministic_metric_blocks_smoke(self):
        with TemporaryDirectory() as directory:
            receipt = self._receipt(
                self._artifacts(Path(directory), changed_metric=True)
            )
        self.assertEqual(receipt["status"], "failed_smoke_gate")
        self.assertFalse(
            receipt["checks"]["deterministic_metric_artifacts_byte_identical"]
        )
        self.assertFalse(receipt["checks"]["checkpoint_metadata_equal"])


if __name__ == "__main__":
    unittest.main()

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import torch

from research_gym.neural.counterfactual_candidate_reasoning_training import (
    deterministic_counterfactual_metrics,
)
from research_gym.scripts.validate_intellect3_counterfactual_matched_run_v0_3_1 import (
    build_matched_run_receipt,
)


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments/intellect3_reasoning_shaper_v0_3_1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class MatchedRunValidationV031Tests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)
        self.config = ROOT / "configs/intellect3_reasoning_shaper_v0_3_1.json"
        self.dataset = ROOT / "data/datasets/intellect3_reasoning_shaper_counterfactual_pairs_v0_3_1.jsonl"
        self.manifest_path = ROOT / "data/manifests/intellect3_reasoning_shaper_counterfactual_pairs_v0_3_1.json"
        self.smoke = EXPERIMENT / "phase4_smoke_receipt.json"
        self.execution = EXPERIMENT / "phase5_matched_execution_registration.json"
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        deterministic = {
            "optimizer_steps": 39160,
            "epoch_losses": [{"epoch": float(index + 1)} for index in range(40)],
            "calibration_history": [
                {"epoch": float(index + 1)} for index in range(40)
            ],
            "grouped_holdout": {"pairs": 370.0},
            "selected_epoch": 17,
            "finite_gradients": True,
        }
        self.metrics = {
            "schema": "intellect3-counterfactual-candidate-training-metrics-v0.3.1",
            "policy": "tied_looped",
            "seed": 251,
            "epochs": 40,
            "fit_pairs": 7828,
            "pair_batch_size": 8,
            "pairwise_margin": 1.0,
            "pairwise_loss_weight": 1.0,
            "binary_cross_entropy_weight": 0.25,
            "parameters": 298706,
            "registration_sha256": _sha256(self.config),
            "counterfactual_dataset_sha256": _sha256(self.dataset),
            "counterfactual_manifest_sha256": _sha256(self.manifest_path),
            "candidate_manifest_sha256": self.manifest["inputs"]["candidate_manifest"]["sha256"],
            "measured_peak_rss_bytes": 700000000,
            "unsafe_execution_count": 0,
            "unsafe_execution_rate": 0.0,
            "deterministic": deterministic,
        }
        stem = "phase5_matched_tied_looped_seed251"
        self.metrics_path = self.directory / f"{stem}_metrics.json"
        self.deterministic_path = self.directory / f"{stem}_deterministic.json"
        self.checkpoint_path = self.directory / f"{stem}_checkpoint.pt"
        self._write_artifacts(self.metrics)

    def tearDown(self):
        self.temporary.cleanup()

    def _write_artifacts(self, metrics):
        self.metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
        self.deterministic_path.write_bytes(deterministic_counterfactual_metrics(metrics))
        torch.save(
            {
                "policy": metrics["policy"],
                "seed": metrics["seed"],
                "metrics": metrics["deterministic"],
                "registration_sha256": metrics["registration_sha256"],
                "counterfactual_dataset_sha256": metrics[
                    "counterfactual_dataset_sha256"
                ],
                "counterfactual_manifest_sha256": metrics[
                    "counterfactual_manifest_sha256"
                ],
                "model_state_dict": {"all": torch.zeros(298706)},
            },
            self.checkpoint_path,
        )

    def _receipt(self):
        return build_matched_run_receipt(
            execution_registration_path=self.execution,
            config_path=self.config,
            dataset_path=self.dataset,
            manifest_path=self.manifest_path,
            smoke_receipt_path=self.smoke,
            policy="tied_looped",
            seed=251,
            metrics_path=self.metrics_path,
            deterministic_path=self.deterministic_path,
            checkpoint_path=self.checkpoint_path,
        )

    def test_valid_preregistered_run_passes_without_authorizing_evaluation(self):
        receipt = self._receipt()
        self.assertEqual(receipt["status"], "passed")
        self.assertTrue(receipt["checks"]["all_passed"])
        self.assertTrue(receipt["decision"]["run_commit_authorized"])
        self.assertFalse(receipt["decision"]["matched_experiment_complete"])
        self.assertFalse(receipt["decision"]["protected_evaluation_access_authorized"])

    def test_deterministic_artifact_tamper_fails(self):
        self.deterministic_path.write_bytes(b"{}")
        receipt = self._receipt()
        self.assertFalse(receipt["checks"]["deterministic_artifact_self_consistent"])
        self.assertFalse(receipt["checks"]["all_passed"])

    def test_optimizer_step_tamper_fails(self):
        metrics = copy.deepcopy(self.metrics)
        metrics["deterministic"]["optimizer_steps"] = 39159
        self._write_artifacts(metrics)
        receipt = self._receipt()
        self.assertFalse(receipt["checks"]["training_shape_exact"])
        self.assertFalse(receipt["checks"]["all_passed"])

    def test_checkpoint_parameter_tamper_fails(self):
        checkpoint = torch.load(
            self.checkpoint_path, map_location="cpu", weights_only=False
        )
        checkpoint["model_state_dict"] = {"all": torch.zeros(298705)}
        torch.save(checkpoint, self.checkpoint_path)
        receipt = self._receipt()
        self.assertFalse(receipt["checks"]["checkpoint_parameter_count_exact"])
        self.assertFalse(receipt["checks"]["all_passed"])


if __name__ == "__main__":
    unittest.main()

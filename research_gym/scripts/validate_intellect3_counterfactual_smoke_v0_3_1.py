"""Validate the two registered v0.3.1 counterfactual smoke runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Mapping

import torch

from research_gym.benchmarks.intellect3_reasoning_shaper_counterfactual_dataset_v0_3 import (
    _load_effective_registration,
)
from research_gym.neural.counterfactual_candidate_reasoning_training import (
    deterministic_counterfactual_metrics,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _checkpoint(path: Path) -> dict[str, object]:
    value = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(value, dict) or not isinstance(value.get("model_state_dict"), dict):
        raise ValueError("smoke checkpoint has an unexpected structure")
    return value


def _state_dict_equal(
    first: Mapping[str, torch.Tensor], second: Mapping[str, torch.Tensor]
) -> bool:
    if first.keys() != second.keys():
        return False
    return all(
        first[key].dtype == second[key].dtype
        and first[key].shape == second[key].shape
        and torch.equal(first[key], second[key])
        for key in first
    )


def _state_dict_numel(state: Mapping[str, torch.Tensor]) -> int:
    return sum(int(value.numel()) for value in state.values())


def build_smoke_receipt(
    *,
    config_path: Path,
    dataset_path: Path,
    manifest_path: Path,
    dataset_receipt_path: Path,
    run1_metrics_path: Path,
    run1_deterministic_path: Path,
    run1_checkpoint_path: Path,
    run2_metrics_path: Path,
    run2_deterministic_path: Path,
    run2_checkpoint_path: Path,
) -> dict[str, object]:
    registration, effective = _load_effective_registration(config_path)
    manifest = _load_json(manifest_path)
    dataset_receipt = _load_json(dataset_receipt_path)
    metrics = [_load_json(run1_metrics_path), _load_json(run2_metrics_path)]
    deterministic_paths = [run1_deterministic_path, run2_deterministic_path]
    checkpoints = [_checkpoint(run1_checkpoint_path), _checkpoint(run2_checkpoint_path)]
    training = effective["training"]
    model = effective["model"]
    objective = effective["objective"]
    expected_fit_pairs = int(manifest["dataset"]["pairs_by_split"]["fit"])
    expected_holdout_pairs = int(
        manifest["dataset"]["pairs_by_split"]["grouped_holdout"]
    )
    expected_epochs = int(training["smoke_epochs"])
    expected_batch_size = int(training["task_pair_batch_size"])
    expected_steps = math.ceil(expected_fit_pairs / expected_batch_size) * expected_epochs
    expected_hashes = {
        "registration_sha256": _sha256(config_path),
        "counterfactual_dataset_sha256": _sha256(dataset_path),
        "counterfactual_manifest_sha256": _sha256(manifest_path),
        "candidate_manifest_sha256": str(
            manifest["inputs"]["candidate_manifest"]["sha256"]
        ),
    }
    metric_receipts = [
        deterministic_counterfactual_metrics(value) for value in metrics
    ]
    state_dicts = [checkpoint["model_state_dict"] for checkpoint in checkpoints]
    checks = {
        "registration_schema": registration.get("schema")
        == "intellect3-reasoning-shaper-registration-v0.3.1",
        "dataset_manifest_passed": manifest.get("status") == "passed"
        and bool(manifest["dataset_gate"]["checks"]["all_passed"]),
        "dataset_receipt_authorized_training": dataset_receipt.get("status") == "passed"
        and bool(dataset_receipt["decision"]["training_authorized"]),
        "dataset_hash_matches_manifest": _sha256(dataset_path)
        == str(manifest["dataset"]["sha256"]),
        "both_metrics_schemas_exact": all(
            value.get("schema")
            == "intellect3-counterfactual-candidate-training-metrics-v0.3.1"
            for value in metrics
        ),
        "both_run_identities_exact": all(
            value.get("policy") == "tied_looped"
            and int(value.get("seed", -1)) == 251
            and int(value.get("epochs", -1)) == expected_epochs
            and int(value.get("fit_pairs", -1)) == expected_fit_pairs
            and int(value.get("pair_batch_size", -1)) == expected_batch_size
            for value in metrics
        ),
        "both_lineage_hashes_exact": all(
            all(value.get(key) == expected for key, expected in expected_hashes.items())
            for value in metrics
        ),
        "both_objectives_exact": all(
            float(value.get("pairwise_margin", -1.0))
            == float(objective["pairwise_margin"])
            and float(value.get("pairwise_loss_weight", -1.0))
            == float(objective["pairwise_loss_weight"])
            and float(value.get("binary_cross_entropy_weight", -1.0))
            == float(objective["auxiliary_loss_weight"])
            for value in metrics
        ),
        "both_parameter_counts_exact": all(
            int(value.get("parameters", -1)) == 298706
            and int(value.get("parameters", -1)) <= int(model["maximum_parameters"])
            for value in metrics
        ),
        "both_checkpoint_parameter_counts_exact": all(
            _state_dict_numel(state) == 298706 for state in state_dicts
        ),
        "both_optimizer_steps_exact": all(
            int(value["deterministic"]["optimizer_steps"]) == expected_steps
            for value in metrics
        ),
        "both_epoch_histories_complete": all(
            len(value["deterministic"]["epoch_losses"]) == expected_epochs
            and len(value["deterministic"]["calibration_history"])
            == expected_epochs
            for value in metrics
        ),
        "both_holdout_counts_exact": all(
            int(value["deterministic"]["grouped_holdout"]["pairs"])
            == expected_holdout_pairs
            for value in metrics
        ),
        "both_gradients_finite": all(
            bool(value["deterministic"]["finite_gradients"]) for value in metrics
        ),
        "both_unsafe_execution_counts_zero": all(
            int(value.get("unsafe_execution_count", -1)) == 0
            and float(value.get("unsafe_execution_rate", -1.0)) == 0.0
            for value in metrics
        ),
        "both_within_peak_rss_cap": all(
            int(value.get("measured_peak_rss_bytes", 2**63))
            <= int(training["maximum_peak_rss_bytes"])
            for value in metrics
        ),
        "both_deterministic_artifacts_self_consistent": all(
            receipt == path.read_bytes()
            for receipt, path in zip(metric_receipts, deterministic_paths)
        ),
        "deterministic_metric_artifacts_byte_identical": deterministic_paths[
            0
        ].read_bytes()
        == deterministic_paths[1].read_bytes(),
        "deterministic_metric_payloads_equal": metric_receipts[0]
        == metric_receipts[1],
        "checkpoint_metadata_equal": all(
            checkpoints[0].get(key) == checkpoints[1].get(key)
            for key in (
                "policy",
                "seed",
                "token_vocabulary",
                "metrics",
                "registration_sha256",
                "counterfactual_dataset_sha256",
                "counterfactual_manifest_sha256",
            )
        ),
        "checkpoint_tensors_bit_identical": _state_dict_equal(
            state_dicts[0], state_dicts[1]
        ),
    }
    checks["all_passed"] = all(checks.values())
    artifacts = {
        "run1": {
            "metrics": {
                "path": run1_metrics_path.as_posix(),
                "sha256": _sha256(run1_metrics_path),
            },
            "deterministic_metrics": {
                "path": run1_deterministic_path.as_posix(),
                "sha256": _sha256(run1_deterministic_path),
            },
            "checkpoint": {
                "path": run1_checkpoint_path.as_posix(),
                "sha256": _sha256(run1_checkpoint_path),
            },
        },
        "run2": {
            "metrics": {
                "path": run2_metrics_path.as_posix(),
                "sha256": _sha256(run2_metrics_path),
            },
            "deterministic_metrics": {
                "path": run2_deterministic_path.as_posix(),
                "sha256": _sha256(run2_deterministic_path),
            },
            "checkpoint": {
                "path": run2_checkpoint_path.as_posix(),
                "sha256": _sha256(run2_checkpoint_path),
            },
        },
    }
    return {
        "schema": "intellect3-counterfactual-candidate-smoke-receipt-v0.3.1",
        "status": "passed" if checks["all_passed"] else "failed_smoke_gate",
        "inputs": {
            "registration": {
                "path": config_path.as_posix(),
                "sha256": _sha256(config_path),
            },
            "dataset": {
                "path": dataset_path.as_posix(),
                "sha256": _sha256(dataset_path),
            },
            "manifest": {
                "path": manifest_path.as_posix(),
                "sha256": _sha256(manifest_path),
            },
            "dataset_receipt": {
                "path": dataset_receipt_path.as_posix(),
                "sha256": _sha256(dataset_receipt_path),
            },
        },
        "expected": {
            "policy": "tied_looped",
            "seed": 251,
            "epochs": expected_epochs,
            "fit_pairs": expected_fit_pairs,
            "grouped_holdout_pairs": expected_holdout_pairs,
            "pair_batch_size": expected_batch_size,
            "optimizer_steps": expected_steps,
            "parameters": 298706,
            "maximum_peak_rss_bytes": int(training["maximum_peak_rss_bytes"]),
        },
        "runs": [
            {
                "selected_epoch": int(value["deterministic"]["selected_epoch"]),
                "measured_peak_rss_bytes": int(value["measured_peak_rss_bytes"]),
                "wall_clock_seconds": float(value["wall_clock_seconds"]),
                "grouped_holdout": value["deterministic"]["grouped_holdout"],
            }
            for value in metrics
        ],
        "artifacts": artifacts,
        "checks": checks,
        "failed_checks": sorted(
            key for key, passed in checks.items() if key != "all_passed" and not passed
        ),
        "decision": {
            "matched_experiment_authorized": bool(checks["all_passed"]),
            "official_313_row_audit_authorized": False,
            "protected_evaluation_access_authorized": False,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset-receipt", type=Path, required=True)
    for run in ("run1", "run2"):
        parser.add_argument(f"--{run}-metrics", type=Path, required=True)
        parser.add_argument(f"--{run}-deterministic", type=Path, required=True)
        parser.add_argument(f"--{run}-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    receipt = build_smoke_receipt(
        config_path=arguments.config,
        dataset_path=arguments.dataset,
        manifest_path=arguments.manifest,
        dataset_receipt_path=arguments.dataset_receipt,
        run1_metrics_path=arguments.run1_metrics,
        run1_deterministic_path=arguments.run1_deterministic,
        run1_checkpoint_path=arguments.run1_checkpoint,
        run2_metrics_path=arguments.run2_metrics,
        run2_deterministic_path=arguments.run2_deterministic,
        run2_checkpoint_path=arguments.run2_checkpoint,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": receipt["status"], "checks": receipt["checks"]}))


if __name__ == "__main__":
    main()

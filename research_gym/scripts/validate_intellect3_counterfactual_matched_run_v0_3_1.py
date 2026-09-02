"""Validate one preregistered v0.3.1 matched run before committing it."""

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


def _json(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _state_dict_numel(state: Mapping[str, torch.Tensor]) -> int:
    return sum(int(value.numel()) for value in state.values())


def build_matched_run_receipt(
    *,
    execution_registration_path: Path,
    config_path: Path,
    dataset_path: Path,
    manifest_path: Path,
    smoke_receipt_path: Path,
    policy: str,
    seed: int,
    metrics_path: Path,
    deterministic_path: Path,
    checkpoint_path: Path,
) -> dict[str, object]:
    execution = _json(execution_registration_path)
    _, effective = _load_effective_registration(config_path)
    manifest = _json(manifest_path)
    smoke = _json(smoke_receipt_path)
    metrics = _json(metrics_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    training = effective["training"]
    objective = effective["objective"]
    model = effective["model"]
    expected_fit_pairs = int(manifest["dataset"]["pairs_by_split"]["fit"])
    expected_holdout_pairs = int(
        manifest["dataset"]["pairs_by_split"]["grouped_holdout"]
    )
    expected_epochs = int(training["matched_epochs"])
    expected_batch = int(training["task_pair_batch_size"])
    expected_steps = expected_epochs * math.ceil(expected_fit_pairs / expected_batch)
    expected_stem = f"phase5_matched_{policy}_seed{seed}"
    registered_runs = [
        value
        for value in execution.get("run_order", [])
        if value.get("policy") == policy and int(value.get("seed", -1)) == seed
    ]
    expected_hashes = {
        "registration_sha256": _sha256(config_path),
        "counterfactual_dataset_sha256": _sha256(dataset_path),
        "counterfactual_manifest_sha256": _sha256(manifest_path),
        "candidate_manifest_sha256": str(
            manifest["inputs"]["candidate_manifest"]["sha256"]
        ),
    }
    deterministic = metrics.get("deterministic", {})
    grouped = deterministic.get("grouped_holdout", {})
    state = checkpoint.get("model_state_dict", {}) if isinstance(checkpoint, dict) else {}
    checks = {
        "execution_registration_frozen": execution.get("schema")
        == "intellect3-counterfactual-candidate-phase5-execution-registration-v0.3.1"
        and execution.get("status") == "frozen_before_matched_training",
        "execution_input_hashes_exact": execution.get("frozen_inputs", {}).get(
            "registration", {}
        ).get("sha256")
        == expected_hashes["registration_sha256"]
        and execution.get("frozen_inputs", {}).get("dataset", {}).get("sha256")
        == expected_hashes["counterfactual_dataset_sha256"]
        and execution.get("frozen_inputs", {}).get("manifest", {}).get("sha256")
        == expected_hashes["counterfactual_manifest_sha256"]
        and execution.get("authorization", {}).get("smoke_receipt_sha256")
        == _sha256(smoke_receipt_path),
        "execution_schedule_matches_registration": tuple(
            execution.get("schedule", {}).get("policies", [])
        )
        == tuple(effective["policies"])
        and tuple(execution.get("schedule", {}).get("seeds", []))
        == tuple(training["seeds"])
        and int(execution.get("schedule", {}).get("epochs_per_run", -1))
        == expected_epochs
        and int(execution.get("schedule", {}).get("pair_batch_size", -1))
        == expected_batch
        and int(execution.get("schedule", {}).get("fit_pairs", -1))
        == expected_fit_pairs
        and int(
            execution.get("schedule", {}).get(
                "expected_optimizer_steps_per_run", -1
            )
        )
        == expected_steps,
        "run_preregistered_exact": len(registered_runs) == 1
        and registered_runs[0].get("artifact_stem") == expected_stem,
        "artifact_paths_exact": metrics_path.name == f"{expected_stem}_metrics.json"
        and deterministic_path.name == f"{expected_stem}_deterministic.json"
        and checkpoint_path.name == f"{expected_stem}_checkpoint.pt",
        "smoke_authorized_matched_experiment": smoke.get("status") == "passed"
        and bool(smoke.get("decision", {}).get("matched_experiment_authorized")),
        "protected_evaluation_still_sealed": not bool(
            execution.get("authorization", {}).get(
                "official_313_row_audit_authorized", True
            )
        )
        and not bool(
            execution.get("authorization", {}).get(
                "protected_evaluation_access_authorized", True
            )
        )
        and bool(execution.get("invariants", {}).get("evaluation_split_forbidden")),
        "dataset_manifest_passed": manifest.get("status") == "passed"
        and bool(manifest["dataset_gate"]["checks"]["all_passed"]),
        "dataset_hash_matches_manifest": expected_hashes[
            "counterfactual_dataset_sha256"
        ]
        == str(manifest["dataset"]["sha256"]),
        "metrics_schema_exact": metrics.get("schema")
        == "intellect3-counterfactual-candidate-training-metrics-v0.3.1",
        "run_identity_exact": metrics.get("policy") == policy
        and int(metrics.get("seed", -1)) == seed,
        "lineage_hashes_exact": all(
            metrics.get(name) == value for name, value in expected_hashes.items()
        ),
        "objective_exact": float(metrics.get("pairwise_margin", -1.0))
        == float(objective["pairwise_margin"])
        and float(metrics.get("pairwise_loss_weight", -1.0))
        == float(objective["pairwise_loss_weight"])
        and float(metrics.get("binary_cross_entropy_weight", -1.0))
        == float(objective["auxiliary_loss_weight"]),
        "parameter_count_exact": int(metrics.get("parameters", -1)) == 298706
        and int(metrics.get("parameters", -1)) <= int(model["maximum_parameters"]),
        "checkpoint_parameter_count_exact": isinstance(state, dict)
        and _state_dict_numel(state) == 298706,
        "training_shape_exact": int(metrics.get("epochs", -1)) == expected_epochs
        and int(metrics.get("fit_pairs", -1)) == expected_fit_pairs
        and int(metrics.get("pair_batch_size", -1)) == expected_batch
        and int(deterministic.get("optimizer_steps", -1)) == expected_steps,
        "epoch_histories_complete": len(deterministic.get("epoch_losses", []))
        == expected_epochs
        and len(deterministic.get("calibration_history", [])) == expected_epochs,
        "holdout_count_exact": int(grouped.get("pairs", -1))
        == expected_holdout_pairs,
        "selected_epoch_valid": 1
        <= int(deterministic.get("selected_epoch", -1))
        <= expected_epochs,
        "gradients_finite": bool(deterministic.get("finite_gradients")),
        "unsafe_execution_zero": int(metrics.get("unsafe_execution_count", -1)) == 0
        and float(metrics.get("unsafe_execution_rate", -1.0)) == 0.0,
        "within_peak_rss_cap": int(metrics.get("measured_peak_rss_bytes", 2**63))
        <= int(training["maximum_peak_rss_bytes"]),
        "deterministic_artifact_self_consistent": deterministic_counterfactual_metrics(
            metrics
        )
        == deterministic_path.read_bytes(),
        "checkpoint_metadata_exact": isinstance(checkpoint, dict)
        and checkpoint.get("policy") == policy
        and int(checkpoint.get("seed", -1)) == seed
        and checkpoint.get("metrics") == deterministic
        and checkpoint.get("registration_sha256")
        == expected_hashes["registration_sha256"]
        and checkpoint.get("counterfactual_dataset_sha256")
        == expected_hashes["counterfactual_dataset_sha256"]
        and checkpoint.get("counterfactual_manifest_sha256")
        == expected_hashes["counterfactual_manifest_sha256"],
    }
    checks["all_passed"] = all(checks.values())
    return {
        "schema": "intellect3-counterfactual-candidate-matched-run-receipt-v0.3.1",
        "status": "passed" if checks["all_passed"] else "failed_run_gate",
        "run": {
            "policy": policy,
            "seed": seed,
            "artifact_stem": expected_stem,
            "registered_ordinal": (
                int(registered_runs[0]["ordinal"]) if len(registered_runs) == 1 else None
            ),
            "selected_epoch": int(deterministic.get("selected_epoch", -1)),
            "optimizer_steps": int(deterministic.get("optimizer_steps", -1)),
            "measured_peak_rss_bytes": int(
                metrics.get("measured_peak_rss_bytes", -1)
            ),
            "grouped_holdout": grouped,
        },
        "artifacts": {
            "metrics": {"path": metrics_path.as_posix(), "sha256": _sha256(metrics_path)},
            "deterministic_metrics": {
                "path": deterministic_path.as_posix(),
                "sha256": _sha256(deterministic_path),
            },
            "checkpoint": {
                "path": checkpoint_path.as_posix(),
                "sha256": _sha256(checkpoint_path),
            },
        },
        "checks": checks,
        "failed_checks": sorted(
            name for name, passed in checks.items() if name != "all_passed" and not passed
        ),
        "decision": {
            "run_commit_authorized": bool(checks["all_passed"]),
            "matched_experiment_complete": False,
            "official_313_row_audit_authorized": False,
            "protected_evaluation_access_authorized": False,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execution-registration", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--smoke-receipt", type=Path, required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--deterministic", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    receipt = build_matched_run_receipt(
        execution_registration_path=arguments.execution_registration,
        config_path=arguments.config,
        dataset_path=arguments.dataset,
        manifest_path=arguments.manifest,
        smoke_receipt_path=arguments.smoke_receipt,
        policy=arguments.policy,
        seed=arguments.seed,
        metrics_path=arguments.metrics,
        deterministic_path=arguments.deterministic,
        checkpoint_path=arguments.checkpoint,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": receipt["status"],
                "failed_checks": receipt["failed_checks"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

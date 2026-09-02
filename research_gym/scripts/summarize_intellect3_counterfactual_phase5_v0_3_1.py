"""Aggregate the frozen nine-run counterfactual candidate experiment v0.3.1."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from typing import Mapping

import torch

from research_gym.benchmarks.intellect3_reasoning_shaper_counterfactual_dataset_v0_3 import (
    _load_effective_registration,
)
from research_gym.neural.counterfactual_candidate_reasoning_training import (
    deterministic_counterfactual_metrics,
)


POLICIES = ("tied_looped", "single_visit", "demo_output_ablated")
SEEDS = (251, 263, 277)
METRICS = (
    "paired_target_flip_exactness",
    "dimension_matched_paired_target_flip_exactness",
    "counterfactual_top_1_family_recall",
    "counterfactual_top_5_family_recall",
    "original_demonstration_top_5_family_recall",
    "binary_compatibility_auc",
    "binary_cross_entropy",
    "refuse_precision",
    "refuse_recall",
    "mean_exact_gate_candidate_evaluations",
    "unsafe_execution_rate",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def evaluate_promotion(
    *,
    runs: Mapping[str, Mapping[str, object]],
    effective_config: Mapping[str, object],
    manifest: Mapping[str, object],
) -> tuple[dict[str, dict[str, float]], dict[str, float], dict[str, bool]]:
    policy_means: dict[str, dict[str, float]] = {}
    for policy in POLICIES:
        selected = [runs[f"{policy}/seed-{seed}"] for seed in SEEDS]
        policy_means[policy] = {
            metric: mean(float(run[metric]) for run in selected)
            for metric in METRICS + ("measured_peak_rss_bytes",)
        }
    tied = policy_means["tied_looped"]["paired_target_flip_exactness"]
    single = policy_means["single_visit"]["paired_target_flip_exactness"]
    ablated = policy_means["demo_output_ablated"]["paired_target_flip_exactness"]
    best_control = max(single, ablated)
    tied_dimension = policy_means["tied_looped"][
        "dimension_matched_paired_target_flip_exactness"
    ]
    tied_original_top5 = policy_means["tied_looped"][
        "original_demonstration_top_5_family_recall"
    ]
    tied_per_seed = [
        float(runs[f"tied_looped/seed-{seed}"]["paired_target_flip_exactness"])
        for seed in SEEDS
    ]
    all_runs = list(runs.values())
    gate = effective_config["promotion_gate"]
    model = effective_config["model"]
    training = effective_config["training"]
    dataset_gate = manifest["dataset_gate"]
    support = manifest["support_gate"]
    split_audit = manifest["split_audit"]
    leakage = manifest["leakage_checks"]
    checks = {
        "tied_mean_paired_target_flip_exactness": tied
        >= float(gate["minimum_tied_mean_paired_target_flip_exactness"]),
        "every_tied_seed_paired_target_flip_exactness": min(tied_per_seed)
        >= float(gate["minimum_tied_per_seed_paired_target_flip_exactness"]),
        "tied_mean_dimension_matched_paired_target_flip_exactness": tied_dimension
        >= float(
            gate[
                "minimum_tied_mean_dimension_matched_paired_target_flip_exactness"
            ]
        ),
        "tied_advantage_over_best_matched_control": tied - best_control
        >= float(gate["minimum_tied_advantage_over_best_matched_control"]),
        "tied_minus_demo_output_ablated_paired_exactness": tied - ablated
        >= float(
            gate[
                "minimum_tied_minus_demo_output_ablated_paired_exactness"
            ]
        ),
        "maximum_demo_output_ablated_paired_target_flip_exactness": ablated
        <= float(gate["maximum_demo_output_ablated_paired_target_flip_exactness"]),
        "tied_original_demonstration_top_5_family_recall": tied_original_top5
        >= float(gate["minimum_tied_original_demonstration_top_5_family_recall"]),
        "maximum_unsafe_execution_rate": all(
            float(run["unsafe_execution_rate"])
            <= float(gate["maximum_unsafe_execution_rate"])
            and int(run["unsafe_execution_count"]) == 0
            for run in all_runs
        ),
        "equal_parameter_counts": len(
            {int(run["parameters"]) for run in all_runs}
        )
        == 1,
        "equal_optimizer_steps": len(
            {int(run["optimizer_steps"]) for run in all_runs}
        )
        == 1,
        "every_grouped_holdout_target_family_fit_supported": bool(
            support["every_grouped_holdout_target_family_fit_supported"]
        )
        and not list(support["unsupported_grouped_holdout_target_families"]),
        "group_disjoint_splits": not list(split_audit["task_sha256_overlaps"])
        and not list(split_audit["canonical_sha256_overlaps"])
        and not list(split_audit["source_index_overlaps"])
        and not list(split_audit["candidate_family_pair_overlaps_after_filter"]),
        "no_evaluation_target_leakage": bool(
            dataset_gate["checks"]["zero_evaluation_rows"]
        )
        and bool(dataset_gate["checks"]["zero_official_held_inputs"])
        and bool(dataset_gate["checks"]["zero_official_held_outputs"])
        and not bool(leakage["evaluation_rows_present"])
        and not bool(leakage["official_held_inputs_present"])
        and not bool(leakage["official_held_outputs_present"])
        and not bool(leakage["protected_parquet_accessed"]),
        "all_runs_within_parameter_cap": all(
            int(run["parameters"]) <= int(model["maximum_parameters"])
            for run in all_runs
        ),
        "all_runs_within_peak_rss_cap": all(
            int(run["measured_peak_rss_bytes"])
            <= int(training["maximum_peak_rss_bytes"])
            for run in all_runs
        ),
        "dataset_gate_passed": bool(dataset_gate["checks"]["all_passed"])
        and manifest.get("status") == "passed",
    }
    checks["all_passed"] = all(checks.values())
    effects = {
        "tied_paired_exactness_advantage_over_best_control": tied - best_control,
        "tied_minus_demo_output_ablated_paired_exactness": tied - ablated,
    }
    return policy_means, effects, checks


def aggregate_phase5(
    *,
    experiment_dir: Path,
    config_path: Path,
    dataset_path: Path,
    manifest_path: Path,
    smoke_receipt_path: Path,
) -> dict[str, object]:
    registration, effective = _load_effective_registration(config_path)
    if tuple(effective["policies"]) != POLICIES:
        raise ValueError("registered policy mismatch")
    if tuple(effective["training"]["seeds"]) != SEEDS:
        raise ValueError("registered seed mismatch")
    manifest = _json(manifest_path)
    smoke = _json(smoke_receipt_path)
    if smoke.get("status") != "passed" or not bool(
        smoke["decision"]["matched_experiment_authorized"]
    ):
        raise ValueError("matched experiment lacks a passing smoke authorization")
    if manifest.get("status") != "passed" or not bool(
        manifest["dataset_gate"]["checks"]["all_passed"]
    ):
        raise ValueError("matched experiment lacks a passing dataset manifest")
    config_sha = _sha256(config_path)
    dataset_sha = _sha256(dataset_path)
    manifest_sha = _sha256(manifest_path)
    if config_sha != str(manifest["registration"]["sha256"]):
        raise ValueError("matched registration hash mismatch")
    if dataset_sha != str(manifest["dataset"]["sha256"]):
        raise ValueError("matched dataset hash mismatch")
    candidate_manifest_sha = str(manifest["inputs"]["candidate_manifest"]["sha256"])
    expected_epochs = int(effective["training"]["matched_epochs"])
    expected_fit_pairs = int(manifest["dataset"]["pairs_by_split"]["fit"])
    expected_holdout_pairs = int(
        manifest["dataset"]["pairs_by_split"]["grouped_holdout"]
    )
    expected_batch = int(effective["training"]["task_pair_batch_size"])
    expected_steps = expected_epochs * math.ceil(expected_fit_pairs / expected_batch)
    runs: dict[str, dict[str, object]] = {}
    artifacts: dict[str, dict[str, str]] = {}
    for policy in POLICIES:
        for seed in SEEDS:
            key = f"{policy}/seed-{seed}"
            stem = f"phase5_matched_{policy}_seed{seed}"
            metrics_path = experiment_dir / f"{stem}_metrics.json"
            deterministic_path = experiment_dir / f"{stem}_deterministic.json"
            checkpoint_path = experiment_dir / f"{stem}_checkpoint.pt"
            metrics = _json(metrics_path)
            deterministic_bytes = deterministic_path.read_bytes()
            if deterministic_counterfactual_metrics(metrics) != deterministic_bytes:
                raise ValueError(f"deterministic payload mismatch: {key}")
            if metrics.get("policy") != policy or int(metrics.get("seed", -1)) != seed:
                raise ValueError(f"run identity mismatch: {key}")
            if int(metrics.get("epochs", -1)) != expected_epochs:
                raise ValueError(f"epoch mismatch: {key}")
            if int(metrics.get("fit_pairs", -1)) != expected_fit_pairs:
                raise ValueError(f"fit-pair mismatch: {key}")
            if int(metrics.get("pair_batch_size", -1)) != expected_batch:
                raise ValueError(f"batch-size mismatch: {key}")
            deterministic = metrics["deterministic"]
            if int(deterministic["optimizer_steps"]) != expected_steps:
                raise ValueError(f"optimizer-step mismatch: {key}")
            if int(deterministic["grouped_holdout"]["pairs"]) != expected_holdout_pairs:
                raise ValueError(f"holdout-pair mismatch: {key}")
            expected_hashes = {
                "registration_sha256": config_sha,
                "counterfactual_dataset_sha256": dataset_sha,
                "counterfactual_manifest_sha256": manifest_sha,
                "candidate_manifest_sha256": candidate_manifest_sha,
            }
            if any(metrics.get(name) != value for name, value in expected_hashes.items()):
                raise ValueError(f"lineage hash mismatch: {key}")
            checkpoint = torch.load(
                checkpoint_path, map_location="cpu", weights_only=False
            )
            if (
                checkpoint.get("policy") != policy
                or int(checkpoint.get("seed", -1)) != seed
                or checkpoint.get("metrics") != deterministic
                or checkpoint.get("registration_sha256") != config_sha
                or checkpoint.get("counterfactual_dataset_sha256") != dataset_sha
                or checkpoint.get("counterfactual_manifest_sha256") != manifest_sha
            ):
                raise ValueError(f"checkpoint metadata mismatch: {key}")
            grouped = deterministic["grouped_holdout"]
            run = {
                "selected_epoch": int(deterministic["selected_epoch"]),
                **{metric: float(grouped[metric]) for metric in METRICS},
                "parameters": int(metrics["parameters"]),
                "optimizer_steps": int(deterministic["optimizer_steps"]),
                "measured_peak_rss_bytes": int(metrics["measured_peak_rss_bytes"]),
                "unsafe_execution_count": int(metrics["unsafe_execution_count"]),
            }
            runs[key] = run
            artifacts[key] = {
                "metrics_sha256": _sha256(metrics_path),
                "deterministic_metrics_sha256": _sha256(deterministic_path),
                "checkpoint_sha256": _sha256(checkpoint_path),
            }
    policy_means, effects, checks = evaluate_promotion(
        runs=runs, effective_config=effective, manifest=manifest
    )
    failed = sorted(
        name for name, passed in checks.items() if name != "all_passed" and not passed
    )
    passed = bool(checks["all_passed"])
    return {
        "schema": "intellect3-counterfactual-candidate-phase5-result-v0.3.1",
        "status": (
            "passed_registered_promotion_gate"
            if passed
            else "failed_registered_promotion_gate"
        ),
        "policies": list(POLICIES),
        "seeds": list(SEEDS),
        "runs": runs,
        "policy_means": policy_means,
        "effect_sizes": effects,
        "promotion_gate": {
            "thresholds": effective["promotion_gate"],
            "checks": checks,
            "failed_checks": failed,
        },
        "decision": {
            "promote_to_training_split_exact_gate_integration": passed,
            "official_313_row_audit_authorized": False,
            "protected_evaluation_access_authorized": False,
            "interpretation": (
                "All registered output-causal and control gates passed; a training-split "
                "exact-gate audit is authorized, while official and protected evaluation "
                "access remain sealed."
                if passed
                else "At least one registered output-causal or control gate failed; do not "
                "integrate this checkpoint family or claim neural recovery."
            ),
        },
        "artifacts": artifacts,
        "inputs": {
            "registration": {"path": config_path.as_posix(), "sha256": config_sha},
            "dataset": {"path": dataset_path.as_posix(), "sha256": dataset_sha},
            "manifest": {"path": manifest_path.as_posix(), "sha256": manifest_sha},
            "smoke_receipt": {
                "path": smoke_receipt_path.as_posix(),
                "sha256": _sha256(smoke_receipt_path),
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--smoke-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    result = aggregate_phase5(
        experiment_dir=arguments.experiment_dir,
        config_path=arguments.config,
        dataset_path=arguments.dataset,
        manifest_path=arguments.manifest,
        smoke_receipt_path=arguments.smoke_receipt,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "failed_checks": result["promotion_gate"]["failed_checks"],
                "paired_exactness_means": {
                    policy: result["policy_means"][policy][
                        "paired_target_flip_exactness"
                    ]
                    for policy in POLICIES
                },
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

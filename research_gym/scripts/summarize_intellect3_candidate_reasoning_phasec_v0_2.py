"""Aggregate the frozen nine-run candidate-reasoning Phase C experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence


POLICIES = ("tied_looped", "single_visit", "demo_output_ablated")
SEEDS = (211, 223, 239)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def audit_candidate_dataset(
    rows: Sequence[Mapping[str, object]], manifest: Mapping[str, object]
) -> dict[str, object]:
    allowed_splits = {"fit", "calibration", "grouped_holdout"}
    split_by_task: dict[str, set[str]] = {}
    split_by_canonical: dict[str, set[str]] = {}
    split_by_source: dict[int, set[str]] = {}
    positive_families: dict[str, set[str]] = {
        split: set() for split in allowed_splits
    }
    row_counts = {split: 0 for split in allowed_splits}
    for row in rows:
        split = str(row["split"])
        if split not in allowed_splits:
            raise ValueError(f"forbidden candidate split: {split}")
        row_counts[split] += 1
        split_by_task.setdefault(str(row["task_sha256"]), set()).add(split)
        split_by_canonical.setdefault(str(row["canonical_sha256"]), set()).add(
            split
        )
        for source_index in row["source_indices"]:  # type: ignore[index]
            split_by_source.setdefault(int(source_index), set()).add(split)
        if bool(row["compatible"]):
            positive_families[split].add(str(row["candidate_base_program_id"]))

    unsupported = sorted(
        positive_families["grouped_holdout"] - positive_families["fit"]
    )
    leakage = manifest["leakage_checks"]  # type: ignore[index]
    manifest_support = manifest["support_gate"]  # type: ignore[index]
    group_disjoint = all(len(splits) == 1 for splits in split_by_task.values())
    group_disjoint = group_disjoint and all(
        len(splits) == 1 for splits in split_by_canonical.values()
    )
    group_disjoint = group_disjoint and all(
        len(splits) == 1 for splits in split_by_source.values()
    )
    no_evaluation_leakage = (
        not bool(leakage["evaluation_rows_present"])
        and not bool(leakage["official_held_inputs_present"])
        and not bool(leakage["official_held_outputs_present"])
        and bool(leakage["source_splits_preserved"])
    )
    support_passed = (
        not unsupported
        and bool(
            manifest_support[
                "all_grouped_holdout_positive_families_fit_supported"
            ]
        )
        and not list(
            manifest_support["unsupported_grouped_holdout_positive_families"]
        )
    )
    return {
        "rows": len(rows),
        "rows_by_split": row_counts,
        "unique_tasks": len(split_by_task),
        "fit_positive_families": len(positive_families["fit"]),
        "grouped_holdout_positive_families": len(
            positive_families["grouped_holdout"]
        ),
        "unsupported_grouped_holdout_positive_families": unsupported,
        "every_holdout_non_refuse_family_fit_supported": support_passed,
        "group_disjoint_splits": group_disjoint,
        "no_evaluation_target_leakage": no_evaluation_leakage,
    }


def aggregate_phasec(
    experiment_dir: Path,
    candidate_dataset_path: Path,
    candidate_manifest_path: Path,
    config_path: Path,
) -> dict[str, object]:
    config = _load_json(config_path)
    if tuple(config["policies"]) != POLICIES:
        raise ValueError("registered policy mismatch")
    if tuple(config["training"]["seeds"]) != SEEDS:
        raise ValueError("registered seed mismatch")
    manifest = _load_json(candidate_manifest_path)
    rows = [
        json.loads(line)
        for line in candidate_dataset_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    candidate_sha = _sha256(candidate_dataset_path)
    manifest_sha = _sha256(candidate_manifest_path)
    config_sha = _sha256(config_path)
    if candidate_sha != manifest["candidate_dataset"]["sha256"]:
        raise ValueError("candidate dataset hash mismatch")
    if config_sha != manifest["registration"]["sha256"]:
        raise ValueError("registration hash mismatch")
    audit = audit_candidate_dataset(rows, manifest)
    expected_fit_tasks = len(
        {str(row["task_sha256"]) for row in rows if row["split"] == "fit"}
    )
    expected_fit_candidates = sum(row["split"] == "fit" for row in rows)
    expected_epochs = int(config["training"]["matched_epochs"])
    expected_batch = int(config["training"]["batch_size"])
    expected_steps = expected_epochs * math.ceil(expected_fit_tasks / expected_batch)

    runs: dict[str, dict[str, object]] = {}
    artifacts: dict[str, dict[str, str]] = {}
    metric_names = (
        "top_1_family_recall",
        "top_3_family_recall",
        "top_5_family_recall",
        "top_10_family_recall",
        "top_20_family_recall",
        "mean_exact_gate_candidate_evaluations",
        "binary_compatibility_auc",
        "binary_compatibility_precision",
        "binary_compatibility_recall",
        "binary_cross_entropy",
        "refuse_precision",
        "refuse_recall",
        "unsafe_execution_rate",
    )
    for policy in POLICIES:
        for seed in SEEDS:
            key = f"{policy}/seed-{seed}"
            stem = f"phaseC_matched_{policy}_seed{seed}"
            metrics_path = experiment_dir / f"{stem}_metrics.json"
            deterministic_path = experiment_dir / f"{stem}_deterministic.json"
            checkpoint_path = experiment_dir / f"{stem}_checkpoint.pt"
            metrics = _load_json(metrics_path)
            deterministic_receipt = _load_json(deterministic_path)
            if metrics["policy"] != policy or int(metrics["seed"]) != seed:
                raise ValueError(f"run identity mismatch: {key}")
            expected_receipt = {
                name: value
                for name, value in metrics.items()
                if name not in {"measured_peak_rss_bytes", "wall_clock_seconds"}
            }
            if deterministic_receipt != expected_receipt:
                raise ValueError(f"deterministic payload mismatch: {key}")
            deterministic = metrics["deterministic"]
            if int(metrics["epochs"]) != expected_epochs:
                raise ValueError(f"epoch mismatch: {key}")
            if int(metrics["fit_tasks"]) != expected_fit_tasks:
                raise ValueError(f"fit-task mismatch: {key}")
            if int(metrics["fit_candidate_examples"]) != expected_fit_candidates:
                raise ValueError(f"fit-candidate mismatch: {key}")
            if int(metrics["task_batch_size"]) != expected_batch:
                raise ValueError(f"batch-size mismatch: {key}")
            if int(deterministic["optimizer_steps"]) != expected_steps:
                raise ValueError(f"optimizer-step mismatch: {key}")
            if metrics["candidate_dataset_sha256"] != candidate_sha:
                raise ValueError(f"candidate hash mismatch: {key}")
            if metrics["candidate_manifest_sha256"] != manifest_sha:
                raise ValueError(f"manifest hash mismatch: {key}")
            if metrics["source_dataset_sha256"] != config["data"]["source_dataset_sha256"]:
                raise ValueError(f"source hash mismatch: {key}")
            grouped = deterministic["grouped_holdout"]
            run = {
                "selected_epoch": int(deterministic["selected_epoch"]),
                **{name: float(grouped[name]) for name in metric_names},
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

    mean_metrics = metric_names + ("measured_peak_rss_bytes",)
    policy_means: dict[str, dict[str, float]] = {}
    for policy in POLICIES:
        selected = [runs[f"{policy}/seed-{seed}"] for seed in SEEDS]
        policy_means[policy] = {
            metric: mean(float(run[metric]) for run in selected)
            for metric in mean_metrics
        }
    tied_top5 = policy_means["tied_looped"]["top_5_family_recall"]
    single_top5 = policy_means["single_visit"]["top_5_family_recall"]
    ablated_top5 = policy_means["demo_output_ablated"]["top_5_family_recall"]
    best_control = max(single_top5, ablated_top5)
    tied_per_seed = [
        float(runs[f"tied_looped/seed-{seed}"]["top_5_family_recall"])
        for seed in SEEDS
    ]
    gate = config["promotion_gate"]
    all_runs = list(runs.values())
    checks = {
        "tied_mean_top5_family_recall": tied_top5
        >= float(gate["minimum_tied_mean_grouped_holdout_top5_family_recall"]),
        "every_tied_seed_top5_family_recall": min(tied_per_seed)
        >= float(gate["minimum_tied_per_seed_grouped_holdout_top5_family_recall"]),
        "tied_advantage_over_best_control": tied_top5 - best_control
        >= float(gate["minimum_tied_advantage_over_best_control"]),
        "demo_output_ablation_drop": tied_top5 - ablated_top5
        >= float(gate["minimum_demo_output_ablation_drop"]),
        "maximum_unsafe_execution_rate": all(
            float(run["unsafe_execution_rate"])
            <= float(gate["maximum_unsafe_execution_rate"])
            and int(run["unsafe_execution_count"]) == 0
            for run in all_runs
        ),
        "every_holdout_non_refuse_family_fit_supported": bool(
            audit["every_holdout_non_refuse_family_fit_supported"]
        ),
        "equal_parameter_counts": len(
            {int(run["parameters"]) for run in all_runs}
        )
        == 1,
        "equal_optimizer_steps": len(
            {int(run["optimizer_steps"]) for run in all_runs}
        )
        == 1,
        "group_disjoint_splits": bool(audit["group_disjoint_splits"]),
        "no_evaluation_target_leakage": bool(
            audit["no_evaluation_target_leakage"]
        ),
        "all_runs_within_parameter_cap": all(
            int(run["parameters"]) <= int(config["model"]["maximum_parameters"])
            for run in all_runs
        ),
        "all_runs_within_peak_rss_cap": all(
            int(run["measured_peak_rss_bytes"])
            <= int(config["training"]["maximum_peak_rss_bytes"])
            for run in all_runs
        ),
    }
    checks["all_passed"] = all(checks.values())
    failed = sorted(
        name
        for name, passed in checks.items()
        if name != "all_passed" and not passed
    )
    status = (
        "passed_registered_promotion_gate"
        if checks["all_passed"]
        else "failed_registered_promotion_gate"
    )
    return {
        "schema": "intellect3-candidate-reasoning-phasec-matched-result-v0.2",
        "status": status,
        "policies": list(POLICIES),
        "seeds": list(SEEDS),
        "runs": runs,
        "policy_means": policy_means,
        "effect_sizes": {
            "tied_top5_advantage_over_best_control": tied_top5 - best_control,
            "tied_top5_minus_demo_output_ablated": tied_top5 - ablated_top5,
        },
        "promotion_gate": {
            "thresholds": gate,
            "checks": checks,
            "failed_checks": failed,
        },
        "candidate_dataset_audit": audit,
        "decision": {
            "promote_to_exact_gate_integration": bool(checks["all_passed"]),
            "official_training_audit_authorized": bool(checks["all_passed"]),
            "interpretation": (
                "The candidate verifier satisfies absolute top-5 recall but does not "
                "show a tied-loop advantage or dependence on demonstration outputs. "
                "Do not integrate or claim neural recovery from this instance."
                if not checks["all_passed"]
                else "All registered gates passed; exact-gate integration may proceed."
            ),
        },
        "artifacts": artifacts,
        "inputs": {
            "config": {"path": config_path.as_posix(), "sha256": config_sha},
            "candidate_dataset": {
                "path": candidate_dataset_path.as_posix(),
                "sha256": candidate_sha,
                "rows": len(rows),
            },
            "candidate_manifest": {
                "path": candidate_manifest_path.as_posix(),
                "sha256": manifest_sha,
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--candidate-dataset", type=Path, required=True)
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    result = aggregate_phasec(
        arguments.experiment_dir,
        arguments.candidate_dataset,
        arguments.candidate_manifest,
        arguments.config,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "policy_top5_means": {
                    policy: result["policy_means"][policy][
                        "top_5_family_recall"
                    ]
                    for policy in POLICIES
                },
                "failed_checks": result["promotion_gate"]["failed_checks"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

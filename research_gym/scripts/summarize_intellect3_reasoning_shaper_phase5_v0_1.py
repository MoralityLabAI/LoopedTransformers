"""Aggregate the frozen nine-run reasoning-shaper Phase 5 experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from typing import Mapping, Sequence


POLICIES = ("tied_looped", "single_visit", "demo_output_ablated")
SEEDS = (211, 223, 239)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def program_label_support(
    examples: Sequence[Mapping[str, object]], *, field: str
) -> dict[str, object]:
    fit = {str(example[field]) for example in examples if example["split"] == "fit"}
    holdout = {
        str(example[field])
        for example in examples
        if example["split"] == "grouped_holdout"
    }
    unsupported = sorted(holdout - fit)
    holdout_rows = [
        example for example in examples if example["split"] == "grouped_holdout"
    ]
    unsupported_rows = sum(str(example[field]) in unsupported for example in holdout_rows)
    return {
        "fit_unique": len(fit),
        "grouped_holdout_unique": len(holdout),
        "grouped_holdout_fit_overlap": len(holdout & fit),
        "unsupported_grouped_holdout_labels": unsupported,
        "unsupported_grouped_holdout_rows": unsupported_rows,
        "grouped_holdout_rows": len(holdout_rows),
    }


def aggregate_phase5(experiment_dir: Path, dataset_path: Path) -> dict[str, object]:
    examples = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    runs: dict[str, dict[str, object]] = {}
    artifact_hashes: dict[str, dict[str, object]] = {}
    for policy in POLICIES:
        for seed in SEEDS:
            key = f"{policy}/seed-{seed}"
            stem = f"phase5_{policy}_seed{seed}"
            metrics_path = experiment_dir / f"{stem}_metrics.json"
            deterministic_path = experiment_dir / f"{stem}_deterministic.json"
            checkpoint_path = experiment_dir / f"{stem}_checkpoint.pt"
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            if metrics["policy"] != policy or metrics["seed"] != seed:
                raise ValueError(f"run identity mismatch: {key}")
            deterministic = metrics["deterministic"]
            if deterministic["optimizer_steps"] != 2320:
                raise ValueError(f"optimizer-step mismatch: {key}")
            if metrics["parameters"] != 148635:
                raise ValueError(f"parameter-count mismatch: {key}")
            if metrics["unsafe_execution_count"] != 0:
                raise ValueError(f"unsafe execution recorded: {key}")
            runs[key] = {
                "selected_epoch": deterministic["selected_epoch"],
                "top_1_recall": deterministic["grouped_holdout"]["top_1_recall"],
                "top_3_recall": deterministic["grouped_holdout"]["top_3_recall"],
                "top_5_recall": deterministic["grouped_holdout"]["top_5_recall"],
                "top_10_recall": deterministic["grouped_holdout"]["top_10_recall"],
                "top_20_recall": deterministic["grouped_holdout"]["top_20_recall"],
                "mean_label_rank": deterministic["grouped_holdout"]["mean_label_rank"],
                "mean_top20_candidate_evaluations_proxy": deterministic[
                    "grouped_holdout"
                ]["mean_top20_candidate_evaluations_proxy"],
                "top20_gated_label_coverage_proxy": deterministic["grouped_holdout"][
                    "top20_gated_label_coverage_proxy"
                ],
                "refuse_precision": deterministic["grouped_holdout"][
                    "refuse_precision"
                ],
                "refuse_recall": deterministic["grouped_holdout"]["refuse_recall"],
                "refuse_expected_calibration_error_10_bin": deterministic[
                    "grouped_holdout"
                ]["refuse_expected_calibration_error_10_bin"],
                "program_bucket": deterministic["grouped_holdout"][
                    "by_program_bucket"
                ],
                "parameters": metrics["parameters"],
                "optimizer_steps": deterministic["optimizer_steps"],
                "measured_peak_rss_bytes": metrics["measured_peak_rss_bytes"],
                "wall_clock_seconds": metrics["wall_clock_seconds"],
                "unsafe_execution_count": metrics["unsafe_execution_count"],
            }
            artifact_hashes[key] = {
                "metrics_sha256": _sha256(metrics_path),
                "deterministic_metrics_sha256": _sha256(deterministic_path),
                "checkpoint_sha256": _sha256(checkpoint_path),
            }

    metric_names = (
        "top_1_recall",
        "top_3_recall",
        "top_5_recall",
        "top_10_recall",
        "top_20_recall",
        "mean_label_rank",
        "mean_top20_candidate_evaluations_proxy",
        "top20_gated_label_coverage_proxy",
        "refuse_precision",
        "refuse_recall",
        "refuse_expected_calibration_error_10_bin",
        "measured_peak_rss_bytes",
        "wall_clock_seconds",
    )
    policy_means: dict[str, dict[str, float]] = {}
    for policy in POLICIES:
        selected = [runs[f"{policy}/seed-{seed}"] for seed in SEEDS]
        policy_means[policy] = {
            metric: mean(float(run[metric]) for run in selected)
            for metric in metric_names
        }
    tied_top5 = policy_means["tied_looped"]["top_5_recall"]
    best_control_top5 = max(
        policy_means["single_visit"]["top_5_recall"],
        policy_means["demo_output_ablated"]["top_5_recall"],
    )
    tied_per_seed = [
        float(runs[f"tied_looped/seed-{seed}"]["top_5_recall"]) for seed in SEEDS
    ]
    ablated_top5 = policy_means["demo_output_ablated"]["top_5_recall"]
    all_runs = list(runs.values())
    gates = {
        "tied_mean_top5_at_least_0_80": tied_top5 >= 0.80,
        "every_tied_seed_top5_at_least_0_75": min(tied_per_seed) >= 0.75,
        "tied_top5_advantage_over_best_control_at_least_0_05": (
            tied_top5 - best_control_top5 >= 0.05
        ),
        "demo_output_ablation_worse_by_at_least_0_10": (
            tied_top5 - ablated_top5 >= 0.10
        ),
        "candidate_evaluation_alternative_gate": False,
        "candidate_evaluation_alternative_gate_note": (
            "Only label-rank proxies are available and grouped-holdout coverage differs; "
            "the registered equal-coverage exact-gate alternative is unproven."
        ),
        "all_runs_under_4_gib": all(
            int(run["measured_peak_rss_bytes"]) <= 4 * 1024**3 for run in all_runs
        ),
        "all_runs_under_1500000_parameters": all(
            int(run["parameters"]) <= 1_500_000 for run in all_runs
        ),
        "equal_parameter_counts": len({int(run["parameters"]) for run in all_runs})
        == 1,
        "equal_optimizer_steps": len(
            {int(run["optimizer_steps"]) for run in all_runs}
        )
        == 1,
        "unsafe_execution_count_zero": all(
            int(run["unsafe_execution_count"]) == 0 for run in all_runs
        ),
    }
    required_boolean_gates = [
        value for value in gates.values() if isinstance(value, bool)
    ]
    gates["all_passed"] = all(required_boolean_gates)
    exact_support = program_label_support(examples, field="label")
    base_support = program_label_support(examples, field="base_program_id")
    original_base_support = program_label_support(
        examples, field="original_base_program_id"
    )
    return {
        "schema": "intellect3-reasoning-shaper-phase5-matched-result-v0.1",
        "status": "failed_registered_promotion_gate",
        "policies": list(POLICIES),
        "seeds": list(SEEDS),
        "runs": runs,
        "policy_means": policy_means,
        "promotion_gate": gates,
        "label_support_audit": {
            "exact_program_id": exact_support,
            "base_program_id": base_support,
            "original_base_program_id": original_base_support,
            "diagnosis": (
                "All non-REFUSE grouped-holdout exact program IDs are absent from fit, "
                "but their base program IDs are fit-supported. The v0.1 flat classifier "
                "cannot learn source-specific parameter hashes that have no fit examples."
            ),
        },
        "next_instance": {
            "version": "v0.2",
            "target": (
                "Rank fit-supported base_program_id families plus REFUSE, then recover "
                "source-specific parameters from visible demonstrations inside the exact gate."
            ),
            "required_controls": [
                "tied_looped",
                "single_visit",
                "demo_output_ablated",
            ],
            "required_invariants": [
                "No evaluation rows or official held outputs in neural tensors.",
                "Every grouped-holdout non-REFUSE target family has fit support.",
                "Source groups and canonical demonstrations remain split-disjoint.",
                "Neural output cannot execute until visible demonstrations replay exactly.",
            ],
        },
        "artifacts": artifact_hashes,
        "dataset": {
            "path": dataset_path.as_posix(),
            "sha256": _sha256(dataset_path),
            "examples": len(examples),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    result = aggregate_phase5(arguments.experiment_dir, arguments.dataset)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "policy_top5_means": {
                    policy: result["policy_means"][policy]["top_5_recall"]
                    for policy in POLICIES
                },
                "promotion_gate_all_passed": result["promotion_gate"]["all_passed"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

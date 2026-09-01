"""Run one v0.2 candidate-conditioned reasoning-shaper training job."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from research_gym.neural.candidate_reasoning_training import (
    deterministic_candidate_metrics,
    load_candidate_corpus,
    run_candidate_training,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dataset", type=Path, required=True)
    parser.add_argument("--candidate-dataset", type=Path, required=True)
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument(
        "--policy",
        choices=("tied_looped", "single_visit", "demo_output_ablated"),
        required=True,
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--maximum-fit-tasks", type=int, required=True)
    parser.add_argument("--task-batch-size", type=int, choices=(4, 8, 16), default=8)
    parser.add_argument("--no-calibration-selection", action="store_true")
    parser.add_argument("--metrics-output", type=Path, required=True)
    parser.add_argument("--deterministic-metrics-output", type=Path, required=True)
    parser.add_argument("--checkpoint-output", type=Path, required=True)
    parser.add_argument("--quiet", action="store_true")
    arguments = parser.parse_args()
    corpus = load_candidate_corpus(
        source_dataset_path=arguments.source_dataset,
        candidate_dataset_path=arguments.candidate_dataset,
        manifest_path=arguments.candidate_manifest,
    )
    run = run_candidate_training(
        corpus,
        policy=arguments.policy,
        seed=arguments.seed,
        epochs=arguments.epochs,
        maximum_fit_tasks=arguments.maximum_fit_tasks,
        task_batch_size=arguments.task_batch_size,
        calibration_selection=not arguments.no_calibration_selection,
    )
    for path in (
        arguments.metrics_output,
        arguments.deterministic_metrics_output,
        arguments.checkpoint_output,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
    arguments.metrics_output.write_text(
        json.dumps(run.metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    arguments.deterministic_metrics_output.write_bytes(
        deterministic_candidate_metrics(run.metrics)
    )
    torch.save(
        {
            "model_state_dict": run.model.state_dict(),
            "policy": arguments.policy,
            "seed": arguments.seed,
            "token_vocabulary": corpus.token_vocabulary,
            "metrics": run.metrics["deterministic"],
        },
        arguments.checkpoint_output,
    )
    summary = {
        "policy": arguments.policy,
        "seed": arguments.seed,
        "selected_epoch": run.metrics["deterministic"]["selected_epoch"],
        "grouped_holdout_top5_family_recall": run.metrics["deterministic"][
            "grouped_holdout"
        ]["top_5_family_recall"],
        "measured_peak_rss_bytes": run.metrics["measured_peak_rss_bytes"],
    }
    print(json.dumps(summary if arguments.quiet else run.metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

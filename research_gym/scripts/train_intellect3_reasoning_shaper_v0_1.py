"""Run one registered Intellect-3 reasoning-shaper training experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from research_gym.neural.reasoning_shaper_training import (
    deterministic_metric_payload,
    load_reasoning_shaper_corpus,
    run_training,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--policy",
        choices=("tied_looped", "single_visit", "demo_output_ablated"),
        required=True,
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--maximum-fit-examples", type=int, required=True)
    parser.add_argument("--batch-size", type=int, choices=(8, 16, 32))
    parser.add_argument("--class-balanced-loss", action="store_true")
    parser.add_argument("--calibration-selection", action="store_true")
    parser.add_argument("--metrics-output", type=Path, required=True)
    parser.add_argument("--deterministic-metrics-output", type=Path, required=True)
    parser.add_argument("--checkpoint-output", type=Path, required=True)
    parser.add_argument("--quiet", action="store_true")
    arguments = parser.parse_args()

    corpus = load_reasoning_shaper_corpus(arguments.dataset, arguments.manifest)
    run = run_training(
        corpus,
        policy=arguments.policy,
        seed=arguments.seed,
        epochs=arguments.epochs,
        maximum_fit_examples=arguments.maximum_fit_examples,
        batch_size=arguments.batch_size,
        class_balanced_loss=arguments.class_balanced_loss,
        calibration_selection=arguments.calibration_selection,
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
        deterministic_metric_payload(run.metrics)
    )
    torch.save(
        {
            "model_state_dict": run.model.state_dict(),
            "policy": arguments.policy,
            "seed": arguments.seed,
            "program_vocabulary": corpus.program_vocabulary,
            "metrics": run.metrics["deterministic"],
        },
        arguments.checkpoint_output,
    )
    if not arguments.quiet:
        print(json.dumps(run.metrics, indent=2, sort_keys=True))
    else:
        print(
            json.dumps(
                {
                    "policy": run.metrics["policy"],
                    "seed": run.metrics["seed"],
                    "selected_epoch": run.metrics["deterministic"]["selected_epoch"],
                    "grouped_holdout_top5": run.metrics["deterministic"][
                        "grouped_holdout"
                    ]["top_5_recall"],
                    "measured_peak_rss_bytes": run.metrics["measured_peak_rss_bytes"],
                },
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()

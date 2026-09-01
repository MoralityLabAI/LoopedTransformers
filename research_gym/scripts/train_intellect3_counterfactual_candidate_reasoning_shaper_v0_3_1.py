"""Run one registered v0.3.1 paired candidate-reasoning training job."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from research_gym.benchmarks.intellect3_reasoning_shaper_counterfactual_dataset_v0_3 import (
    _load_effective_registration,
)
from research_gym.neural.candidate_reasoning_shaper import CandidateReasoningConfig
from research_gym.neural.counterfactual_candidate_reasoning_training import (
    deterministic_counterfactual_metrics,
    load_counterfactual_corpus,
    run_counterfactual_training,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--policy",
        choices=("tied_looped", "single_visit", "demo_output_ablated"),
        required=True,
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--metrics-output", type=Path, required=True)
    parser.add_argument("--deterministic-metrics-output", type=Path, required=True)
    parser.add_argument("--checkpoint-output", type=Path, required=True)
    parser.add_argument("--quiet", action="store_true")
    arguments = parser.parse_args()
    registration, effective = _load_effective_registration(arguments.config)
    training = effective["training"]
    objective = effective["objective"]
    model_registration = effective["model"]
    if arguments.seed not in training["seeds"]:
        raise ValueError("seed is outside the frozen v0.3.1 registration")
    if arguments.epochs not in (
        int(training["smoke_epochs"]),
        int(training["matched_epochs"]),
    ):
        raise ValueError("epoch count is outside the frozen v0.3.1 registration")
    if registration["dataset_gate"] != effective["dataset_gate"]:
        raise ValueError("effective v0.3.1 dataset gate changed")
    corpus = load_counterfactual_corpus(
        dataset_path=arguments.dataset,
        manifest_path=arguments.manifest,
        registration_path=arguments.config,
    )
    model_config = CandidateReasoningConfig(
        d_model=int(model_registration["d_model"]),
        nhead=int(model_registration["nhead"]),
        dim_feedforward=int(model_registration["dim_feedforward"]),
        loop_visits=int(model_registration["loop_visits"]),
        dropout=float(model_registration["dropout"]),
    )
    run = run_counterfactual_training(
        corpus,
        policy=arguments.policy,
        seed=arguments.seed,
        epochs=arguments.epochs,
        pair_batch_size=int(training["task_pair_batch_size"]),
        learning_rate=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
        gradient_clip=float(training["gradient_clip"]),
        margin=float(objective["pairwise_margin"]),
        binary_cross_entropy_weight=float(objective["auxiliary_loss_weight"]),
        config=model_config,
    )
    if run.metrics["parameters"] > int(model_registration["maximum_parameters"]):
        raise RuntimeError("trained model exceeds frozen parameter cap")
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
        deterministic_counterfactual_metrics(run.metrics)
    )
    torch.save(
        {
            "model_state_dict": run.model.state_dict(),
            "policy": arguments.policy,
            "seed": arguments.seed,
            "token_vocabulary": corpus.token_vocabulary,
            "metrics": run.metrics["deterministic"],
            "registration_sha256": corpus.registration_sha256,
            "counterfactual_dataset_sha256": corpus.dataset_sha256,
            "counterfactual_manifest_sha256": corpus.manifest_sha256,
        },
        arguments.checkpoint_output,
    )
    holdout = run.metrics["deterministic"]["grouped_holdout"]
    summary = {
        "policy": arguments.policy,
        "seed": arguments.seed,
        "selected_epoch": run.metrics["deterministic"]["selected_epoch"],
        "paired_target_flip_exactness": holdout["paired_target_flip_exactness"],
        "dimension_matched_paired_target_flip_exactness": holdout[
            "dimension_matched_paired_target_flip_exactness"
        ],
        "measured_peak_rss_bytes": run.metrics["measured_peak_rss_bytes"],
    }
    print(json.dumps(summary if arguments.quiet else run.metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

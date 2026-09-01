"""Build the sealed Intellect-3 reasoning-shaper training dataset."""
from __future__ import annotations

import argparse
from pathlib import Path

from research_gym.benchmarks.intellect3_reasoning_shaper_dataset_v0_1 import (
    build_reasoning_shaper_dataset,
)
from research_gym.benchmarks.intellect3_reasoning_shaper_v0_1 import require_training_split


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/intellect3_reasoning_shaper_v0_1.json"),
    )
    parser.add_argument(
        "--receipt",
        type=Path,
        default=Path(
            "data/benchmarks/intellect3_logic_solver_tranche_v0_23_training_iteration_153.json"
        ),
    )
    parser.add_argument(
        "--training-questions",
        type=Path,
        default=Path(".venv/intellect3-cache/arc-agi-training-questions-v0_1.jsonl"),
    )
    parser.add_argument(
        "--training-profile",
        type=Path,
        default=Path("data/benchmarks/intellect3_logic_arc_agi_training_profile_v0_1.json"),
    )
    parser.add_argument(
        "--input-seal",
        type=Path,
        default=Path("data/manifests/intellect3_reasoning_shaper_input_seal_v0_1.json"),
    )
    parser.add_argument(
        "--dataset-out",
        type=Path,
        default=Path("data/datasets/intellect3_reasoning_shaper_v0_1.jsonl"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/manifests/intellect3_reasoning_shaper_v0_1.json"),
    )
    parser.add_argument("--split", required=True)
    args = parser.parse_args()

    require_training_split(args.split)
    manifest = build_reasoning_shaper_dataset(
        config_path=args.config,
        receipt_path=args.receipt,
        training_questions_path=args.training_questions,
        training_profile_path=args.training_profile,
        input_seal_path=args.input_seal,
        dataset_output_path=args.dataset_out,
        manifest_output_path=args.out,
        split_name=args.split,
    )
    dataset = manifest["dataset"]
    print(
        f"built {dataset['examples']} examples "
        f"({dataset['original_examples']} original, {dataset['augmented_examples']} augmented); "
        f"sha256={dataset['sha256']}"
    )


if __name__ == "__main__":
    main()

"""CLI for the sealed v0.2 candidate-conditioned reasoning dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from research_gym.benchmarks.intellect3_reasoning_shaper_candidate_dataset_v0_2 import (
    build_candidate_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--source-dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    arguments = parser.parse_args()
    manifest = build_candidate_dataset(
        config_path=arguments.config,
        source_dataset_path=arguments.source_dataset,
        output_path=arguments.output,
        manifest_path=arguments.manifest,
    )
    print(
        json.dumps(
            {
                "candidate_dataset": manifest["candidate_dataset"],
                "support_gate": manifest["support_gate"],
                "leakage_checks": manifest["leakage_checks"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

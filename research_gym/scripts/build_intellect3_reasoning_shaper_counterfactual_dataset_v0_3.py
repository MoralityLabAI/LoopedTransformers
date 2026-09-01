"""CLI for the registered paired counterfactual reasoning dataset v0.3."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from research_gym.benchmarks.intellect3_reasoning_shaper_counterfactual_dataset_v0_3 import (
    build_counterfactual_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--source-dataset", type=Path, required=True)
    parser.add_argument("--candidate-dataset", type=Path, required=True)
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audit-sample", type=Path, required=True)
    arguments = parser.parse_args()
    manifest = build_counterfactual_dataset(
        config_path=arguments.config,
        source_dataset_path=arguments.source_dataset,
        candidate_dataset_path=arguments.candidate_dataset,
        candidate_manifest_path=arguments.candidate_manifest,
        output_path=arguments.output,
        manifest_path=arguments.manifest,
        audit_sample_path=arguments.audit_sample,
    )
    print(
        json.dumps(
            {
                "dataset": manifest["dataset"],
                "dataset_gate": manifest["dataset_gate"],
                "leakage_checks": manifest["leakage_checks"],
                "status": manifest["status"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
from pathlib import Path

from research_gym.benchmarks.verified_reasoning_gated_register_transformer_v0_4 import (
    run_benchmark,
    summary_markdown,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Candidate C v0.4 information-gated register benchmark."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/verified_reasoning_gated_register_transformer_v0_4.json"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/benchmarks/verified_reasoning_gated_register_transformer_v0_4.json"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("reports/verified_reasoning_gated_register_transformer_v0_4.md"),
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("experiments/verified_reasoning_gated_register_transformer_v0_4/checkpoints"),
    )
    args = parser.parse_args()
    payload = run_benchmark(args.config, checkpoint_dir=args.checkpoint_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report = summary_markdown(payload)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

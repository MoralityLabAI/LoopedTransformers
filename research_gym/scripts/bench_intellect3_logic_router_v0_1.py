from __future__ import annotations

import argparse
import json
from pathlib import Path

from research_gym.benchmarks.intellect3_logic_router_v0_1 import (
    run_benchmark,
    summary_markdown,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the official INTELLECT-3 logic task router."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/intellect3_logic_curriculum_v0_1.json"),
    )
    parser.add_argument(
        "--parquet",
        type=Path,
        default=Path(".venv/intellect3-cache/logic-train.parquet"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/benchmarks/intellect3_logic_router_v0_1.json"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("reports/intellect3_logic_router_v0_1.md"),
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("experiments/intellect3_logic_router_v0_1/checkpoints"),
    )
    args = parser.parse_args()
    payload = run_benchmark(
        args.config, args.parquet, checkpoint_dir=args.checkpoint_dir
    )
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

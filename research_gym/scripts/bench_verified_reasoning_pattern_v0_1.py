from __future__ import annotations

import argparse
import json
from pathlib import Path

from research_gym.benchmarks.verified_reasoning_pattern_v0_1 import (
    run_benchmark,
    summary_markdown,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Candidate C v0.1 mechanism benchmark.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/verified_reasoning_pattern_v0_1.json"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/benchmarks/verified_reasoning_pattern_v0_1.json"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("reports/verified_reasoning_pattern_v0_1.md"),
    )
    args = parser.parse_args()
    payload = run_benchmark(args.config)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report = summary_markdown(payload)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

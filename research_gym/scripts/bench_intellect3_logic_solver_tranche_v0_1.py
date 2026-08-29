"""Run the preregistered first INTELLECT-3 answer-producing solver tranche."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_1 import evaluate_registered_split


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registration", type=Path, default=Path("configs/intellect3_logic_solver_tranche_v0_1.json"))
    parser.add_argument("--curriculum", type=Path, default=Path("configs/intellect3_logic_curriculum_v0_1.json"))
    parser.add_argument("--parquet", type=Path, default=Path(".venv/intellect3-cache/logic-train.parquet"))
    parser.add_argument(
        "--router-checkpoint", type=Path,
        default=Path("experiments/intellect3_logic_router_v0_1/checkpoints/seed-193.pt"),
    )
    parser.add_argument(
        "--environment-root", type=Path,
        default=Path(".venv/intellect3-cache/logic-env-36de2d0"),
    )
    parser.add_argument("--split", choices=("training", "evaluation"), required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = evaluate_registered_split(
        registration_path=args.registration, curriculum_config_path=args.curriculum,
        parquet_path=args.parquet, router_checkpoint_path=args.router_checkpoint,
        environment_root=args.environment_root, split_name=args.split,
    )
    payload = json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()

"""Audit official Futoshiki prompts for question-visible satisfiability."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from research_gym.benchmarks.intellect3_logic_router_v0_1 import (
    load_official_rows,
    split_is_verified,
    split_rows,
)
from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_1 import SolverError
from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_7 import solve_futoshiki


def audit(*, registration_path: Path, parquet_path: Path) -> dict[str, object]:
    registration = json.loads(registration_path.read_text(encoding="utf-8"))
    rows = load_official_rows(
        parquet_path,
        expected_sha256=str(registration["dataset"]["sha256"]),
    )
    training, evaluation = split_rows(rows, float(registration["split"]["evaluation_fraction"]))
    if not split_is_verified(training, evaluation):
        raise SolverError("registered split failed")
    selected = [row for row in evaluation if row.task_name == "futoshiki"]
    satisfiable: list[int] = []
    unsatisfiable: list[int] = []
    unexpected: list[dict[str, object]] = []
    for row in selected:
        try:
            solve_futoshiki(row.question)
            satisfiable.append(row.source_index)
        except SolverError as exc:
            if str(exc) == "Futoshiki has no satisfying completion":
                unsatisfiable.append(row.source_index)
            else:
                unexpected.append({"source_index": row.source_index, "error": str(exc)})
    return {
        "schema": "intellect3-logic-futoshiki-satisfiability-audit-v0.1",
        "split": "evaluation",
        "method": "question-only exhaustive Latin-square CSP search over all visible givens and inequalities",
        "rows": len(selected),
        "satisfiable_rows": len(satisfiable),
        "unsatisfiable_rows": len(unsatisfiable),
        "unexpected_errors": unexpected,
        "satisfiable_source_indices": satisfiable,
        "unsatisfiable_source_indices": unsatisfiable,
        "checks": {
            "registered_split_verified": True,
            "all_rows_classified": len(satisfiable) + len(unsatisfiable) == len(selected),
            "unexpected_error_count_zero": not unexpected,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--registration",
        type=Path,
        default=Path("configs/intellect3_logic_solver_tranche_v0_7.json"),
    )
    parser.add_argument(
        "--parquet",
        type=Path,
        default=Path(".venv/intellect3-cache/logic-train.parquet"),
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(registration_path=args.registration, parquet_path=args.parquet)
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()

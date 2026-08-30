"""Profile registered ARC-AGI training demonstrations without opening evaluation."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from research_gym.benchmarks.intellect3_logic_router_v0_1 import (
    load_official_rows,
    split_is_verified,
    split_rows,
)
from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_1 import SolverError
from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_23 import (
    Grid,
    parse_arc_question,
    synthesize_arc,
)


def _shape(grid: Grid) -> tuple[int, int]:
    return len(grid), len(grid[0])


def _colors(grid: Grid) -> set[int]:
    return {cell for row in grid for cell in row}


def _shape_family(pairs: list[tuple[Grid, Grid]]) -> str:
    relations = []
    for source, target in pairs:
        hi, wi = _shape(source)
        ho, wo = _shape(target)
        if (hi, wi) == (ho, wo):
            relations.append("same")
        elif ho <= hi and wo <= wi:
            relations.append("reduction")
        elif ho >= hi and wo >= wi:
            relations.append("expansion")
        else:
            relations.append("axis_mixed")
    return relations[0] if len(set(relations)) == 1 else "example_mixed"


def _color_family(pairs: list[tuple[Grid, Grid]]) -> str:
    additions = []
    removals = []
    for source, target in pairs:
        additions.append(bool(_colors(target) - _colors(source)))
        removals.append(bool(_colors(source) - _colors(target)))
    if all(not add and not remove for add, remove in zip(additions, removals)):
        return "same_palette"
    if all(add and not remove for add, remove in zip(additions, removals)):
        return "adds_colors"
    if all(remove and not add for add, remove in zip(additions, removals)):
        return "removes_colors"
    if all(add and remove for add, remove in zip(additions, removals)):
        return "replaces_colors"
    return "example_mixed"


def profile(*, registration_path: Path, parquet_path: Path) -> dict[str, object]:
    registration = json.loads(registration_path.read_text(encoding="utf-8"))
    rows = load_official_rows(
        parquet_path,
        expected_sha256=str(registration["dataset"]["sha256"]),
    )
    training, evaluation = split_rows(rows, float(registration["split"]["evaluation_fraction"]))
    if not split_is_verified(training, evaluation):
        raise SolverError("registered split failed")
    selected = [row for row in training if row.task_name == "arc_agi"]
    shape_families: Counter[str] = Counter()
    color_families: Counter[str] = Counter()
    joint_families: Counter[str] = Counter()
    demonstration_counts: Counter[int] = Counter()
    supported: list[int] = []
    unsupported: list[dict[str, object]] = []
    for row in selected:
        pairs, test = parse_arc_question(row.question)
        shape_family = _shape_family(pairs)
        color_family = _color_family(pairs)
        shape_families[shape_family] += 1
        color_families[color_family] += 1
        joint_families[f"{shape_family}/{color_family}"] += 1
        demonstration_counts[len(pairs)] += 1
        try:
            synthesize_arc(pairs)
            supported.append(row.source_index)
        except SolverError:
            first_input, first_output = pairs[0]
            unsupported.append({
                "source_index": row.source_index,
                "demonstrations": len(pairs),
                "shape_family": shape_family,
                "color_family": color_family,
                "first_input_shape": list(_shape(first_input)),
                "first_output_shape": list(_shape(first_output)),
                "test_input_shape": list(_shape(test)),
            })
    return {
        "schema": "intellect3-logic-arc-agi-training-profile-v0.1",
        "registration": str(registration_path).replace("\\", "/"),
        "split": "training",
        "evaluation_rows_inspected": 0,
        "rows": len(selected),
        "current_dsl_demonstration_supported_rows": len(supported),
        "current_dsl_demonstration_unsupported_rows": len(unsupported),
        "supported_source_indices": supported,
        "shape_families": dict(sorted(shape_families.items())),
        "color_families": dict(sorted(color_families.items())),
        "joint_families": dict(sorted(joint_families.items())),
        "demonstration_counts": {str(key): value for key, value in sorted(demonstration_counts.items())},
        "unsupported": unsupported,
        "checks": {
            "registered_split_verified": True,
            "all_training_rows_profiled": len(supported) + len(unsupported) == len(selected),
            "evaluation_rows_inspected_zero": True,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--registration",
        type=Path,
        default=Path("configs/intellect3_logic_solver_tranche_v0_23.json"),
    )
    parser.add_argument(
        "--parquet",
        type=Path,
        default=Path(".venv/intellect3-cache/logic-train.parquet"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = profile(registration_path=args.registration, parquet_path=args.parquet)
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload, encoding="utf-8")
    print(json.dumps({
        "rows": result["rows"],
        "supported": result["current_dsl_demonstration_supported_rows"],
        "unsupported": result["current_dsl_demonstration_unsupported_rows"],
        "shape_families": result["shape_families"],
        "color_families": result["color_families"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

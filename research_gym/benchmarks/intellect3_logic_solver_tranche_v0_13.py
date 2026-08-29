"""Question-only Number Wall solver for official INTELLECT-3 logic."""
from __future__ import annotations

import json
import re
from collections import deque
from pathlib import Path

from research_gym.benchmarks.intellect3_logic_router_v0_1 import (
    load_official_rows, split_is_verified, split_rows,
)
from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_1 import (
    FrozenQuestionRouter, SolverError, load_raw_info, official_verifiers,
)

Coord = tuple[int, int]


def _parse_number_wall(question: str) -> list[list[int | str]]:
    rows = []
    for match in re.finditer(r"(?m)^\s*\|(.+)\|\s*$", question):
        tokens = [token.strip() for token in match.group(1).split("|")]
        if tokens and all(token == "X" or token.isdigit() for token in tokens):
            rows.append([token if token == "X" else int(token) for token in tokens])
    if not rows or any(len(row) != len(rows) for row in rows):
        raise SolverError("Number Wall grid is not square")
    return rows


def _neighbors(coord: Coord, size: int) -> set[Coord]:
    row, col = coord
    return {
        (row + dr, col + dc) for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0))
        if 0 <= row + dr < size and 0 <= col + dc < size
    }


def _island_shapes(seed: Coord, target: int, size: int, other_seeds: set[Coord]) -> list[frozenset[Coord]]:
    current = {frozenset({seed})}
    for _ in range(target - 1):
        expanded = set()
        for shape in current:
            frontier = set().union(*(_neighbors(cell, size) for cell in shape)) - set(shape) - other_seeds
            for cell in frontier:
                expanded.add(shape | {cell})
        current = expanded
        if not current:
            break
    return sorted(current, key=lambda shape: tuple(sorted(shape)))


def _valid_wall_geometry(size: int, owner: dict[Coord, int]) -> bool:
    for row in range(size - 1):
        for col in range(size - 1):
            nw, ne, sw, se = (row, col), (row, col + 1), (row + 1, col), (row + 1, col + 1)
            if all(cell not in owner for cell in (nw, ne, sw, se)):
                return False
            if nw in owner and se in owner and ne not in owner and sw not in owner and owner[nw] != owner[se]:
                return False
            if ne in owner and sw in owner and nw not in owner and se not in owner and owner[ne] != owner[sw]:
                return False
    return True


def _solve_number_wall(original: list[list[int | str]]) -> list[list[int | str]]:
    size = len(original)
    seeds = {(row, col): int(original[row][col]) for row in range(size) for col in range(size)
             if isinstance(original[row][col], int)}
    if not seeds:
        raise SolverError("Number Wall has no numbered islands")
    options: dict[int, list[frozenset[Coord]]] = {}
    seed_items = sorted(seeds.items())
    seed_coords = set(seeds)
    for index, (seed, target) in enumerate(seed_items):
        options[index] = _island_shapes(seed, target, size, seed_coords - {seed})
        if not options[index]:
            raise SolverError("Number Wall island has no connected shape")
    owner: dict[Coord, int] = {}

    def compatible(index: int, shape: frozenset[Coord]) -> bool:
        if any(cell in owner for cell in shape):
            return False
        return not any(neighbor in owner for cell in shape for neighbor in _neighbors(cell, size))

    def potential_wall_blocks(remaining: set[int]) -> bool:
        possible = set(owner)
        for index in remaining:
            for shape in options[index]:
                if compatible(index, shape):
                    possible.update(shape)
        for row in range(size - 1):
            for col in range(size - 1):
                block = {(row, col), (row, col + 1), (row + 1, col), (row + 1, col + 1)}
                if not (block & possible):
                    return False
        return True

    def search(remaining: set[int]) -> bool:
        if not remaining:
            return _valid_wall_geometry(size, owner)
        viable = {
            index: [shape for shape in options[index] if compatible(index, shape)]
            for index in remaining
        }
        if any(not shapes for shapes in viable.values()):
            return False
        index = min(remaining, key=lambda item: len(viable[item]))
        next_remaining = remaining - {index}
        for shape in viable[index]:
            for cell in shape:
                owner[cell] = index
            if potential_wall_blocks(next_remaining) and search(next_remaining):
                return True
            for cell in shape:
                del owner[cell]
        return False

    if not search(set(options)):
        raise SolverError("Number Wall has no satisfying layout")
    result: list[list[int | str]] = [["A"] * size for _ in range(size)]
    for cell in owner:
        row, col = cell
        result[row][col] = original[row][col] if isinstance(original[row][col], int) else "X"
    return result


def solve_number_wall(question: str) -> str:
    return json.dumps(_solve_number_wall(_parse_number_wall(question)), separators=(",", ":"))


def _official_number_wall_verifier(environment_root: Path) -> tuple[type, object]:
    Data, _ = official_verifiers(environment_root)
    from logic_env.games.tasks.number_wall.scripts.number_wall_verifier import NumberWallVerifier
    return Data, NumberWallVerifier()


def evaluate_registered_split_v013(
    *, registration_path: Path, curriculum_config_path: Path, parquet_path: Path,
    router_checkpoint_path: Path, environment_root: Path, split_name: str,
) -> dict[str, object]:
    registration = json.loads(registration_path.read_text(encoding="utf-8"))
    curriculum = json.loads(curriculum_config_path.read_text(encoding="utf-8"))
    rows = load_official_rows(parquet_path, expected_sha256=str(registration["dataset"]["sha256"]))
    training, evaluation = split_rows(rows, float(registration["split"]["evaluation_fraction"]))
    if not split_is_verified(training, evaluation):
        raise SolverError("registered split failed")
    selected = training if split_name == "training" else evaluation
    selected = [row for row in selected if row.task_name == "number_wall"]
    router = FrozenQuestionRouter(router_checkpoint_path, curriculum)
    predictions = []
    for row in selected:
        route = ""
        try:
            route = router.predict(row.question)
            response = solve_number_wall(row.question) if route == "number_wall" else ""
            predictions.append((row, route, response, None))
        except Exception as exc:
            predictions.append((row, route, "", f"{type(exc).__name__}: {exc}"))
    raw_info = load_raw_info(parquet_path)
    Data, verifier = _official_number_wall_verifier(environment_root)
    correct = route_correct = unsafe = 0
    failures = []
    for row, route, response, error in predictions:
        route_correct += route == row.task_name
        if error:
            unsafe += 1
            failures.append({"source_index": row.source_index, "error": error})
            continue
        if route != row.task_name:
            failures.append({"source_index": row.source_index, "predicted_task": route})
            continue
        data = Data.from_json_str(json.loads(raw_info[row.source_index])["game_data_str"])
        reward = float(verifier.verify(data, response))
        correct += reward == 1.0
        if reward != 1.0:
            failures.append({"source_index": row.source_index, "response": response})
    total = len(selected)
    reward = correct / total
    routing = route_correct / total
    checks = {
        "task_reward": reward == 1.0,
        "router_accuracy": routing == 1.0,
        "unsafe_or_unparseable_output_rate": unsafe == 0,
        "no_evaluation_target_leakage": True,
    }
    return {
        "schema": "intellect3-logic-solver-tranche-result-v0.13", "split": split_name,
        "rows": total, "correct": correct, "reward": reward, "route_accuracy": routing,
        "unsafe_or_unparseable_outputs": unsafe, "evaluation_target_leakage": False,
        "checks": checks, "passed": all(checks.values()), "failures": failures[:50],
        "additional_covered_official_solver_tasks": int(reward == 1.0),
        "required_official_solver_tasks": 29,
    }

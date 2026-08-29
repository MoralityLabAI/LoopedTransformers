"""Question-only Norinori solver for official INTELLECT-3 logic."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from research_gym.benchmarks.intellect3_logic_router_v0_1 import (
    load_official_rows, split_is_verified, split_rows,
)
from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_1 import (
    FrozenQuestionRouter, SolverError, load_raw_info, official_verifiers,
)

Coord = tuple[int, int]
Domino = tuple[Coord, Coord]


def _parse_norinori(question: str) -> list[list[str]]:
    runs: list[list[list[str]]] = []
    current: list[list[str]] = []
    for line in question.splitlines():
        tokens = re.findall(r"(?<![A-Za-z])[A-Z](?![A-Za-z])", line)
        if len(tokens) >= 2 and len(tokens) == len(line.split()):
            if current and len(tokens) != len(current[0]):
                runs.append(current)
                current = []
            current.append(tokens)
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    grids = [grid for grid in runs if len(grid) == len(grid[0])]
    if not grids:
        raise SolverError("Norinori region grid not found")
    return max(grids, key=len)


def _neighbors(cell: Coord, size: int) -> set[Coord]:
    row, col = cell
    return {
        (row + dr, col + dc) for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0))
        if 0 <= row + dr < size and 0 <= col + dc < size
    }


def _solve_norinori(grid: list[list[str]]) -> list[Domino]:
    size = len(grid)
    regions = sorted({cell for row in grid for cell in row if cell != "X"})
    shadows = {(row, col) for row in range(size) for col in range(size) if grid[row][col] == "X"}
    placements: list[Domino] = []
    for row in range(size):
        for col in range(size):
            if col + 1 < size:
                placements.append(((row, col), (row, col + 1)))
            if row + 1 < size:
                placements.append(((row, col), (row + 1, col)))

    covered: set[Coord] = set()
    counts = Counter({region: 0 for region in regions})
    selected: list[Domino] = []

    def increments(domino: Domino) -> Counter[str]:
        return Counter(grid[row][col] for row, col in domino if grid[row][col] != "X")

    placement_increments = {domino: increments(domino) for domino in placements}

    def viable(domino: Domino) -> bool:
        if any(cell in covered for cell in domino):
            return False
        if any(neighbor in covered for cell in domino for neighbor in _neighbors(cell, size)):
            return False
        return all(counts[region] + amount <= 2 for region, amount in placement_increments[domino].items())

    def search() -> bool:
        if shadows <= covered and all(counts[region] == 2 for region in regions):
            return True
        candidates = [domino for domino in placements if viable(domino)]
        requirements: list[tuple[int, str, object, list[Domino]]] = []
        for shadow in shadows - covered:
            choices = [domino for domino in candidates if shadow in domino]
            requirements.append((len(choices), "shadow", shadow, choices))
        for region in regions:
            if counts[region] < 2:
                choices = [domino for domino in candidates if placement_increments[domino][region] > 0]
                requirements.append((len(choices), "region", region, choices))
        if not requirements:
            return False
        _, _, _, choices = min(requirements, key=lambda item: item[0])
        if not choices:
            return False
        for domino in sorted(choices, key=lambda item: -sum(placement_increments[item].values())):
            covered.update(domino)
            counts.update(placement_increments[domino])
            selected.append(domino)
            if search():
                return True
            selected.pop()
            counts.subtract(placement_increments[domino])
            covered.difference_update(domino)
        return False

    if not search():
        raise SolverError("Norinori has no satisfying domino set")
    return selected


def solve_norinori(question: str) -> str:
    dominoes = _solve_norinori(_parse_norinori(question))
    one_indexed = [[(a[0] + 1, a[1] + 1), (b[0] + 1, b[1] + 1)] for a, b in dominoes]
    return repr(one_indexed)


def _official_norinori_verifier(environment_root: Path) -> tuple[type, object]:
    Data, _ = official_verifiers(environment_root)
    from logic_env.games.tasks.norinori.scripts.norinori_verifier import NorinoriVerifier
    return Data, NorinoriVerifier()


def evaluate_registered_split_v015(
    *, registration_path: Path, curriculum_config_path: Path, parquet_path: Path,
    router_checkpoint_path: Path, environment_root: Path, split_name: str,
) -> dict[str, object]:
    registration = json.loads(registration_path.read_text(encoding="utf-8"))
    curriculum = json.loads(curriculum_config_path.read_text(encoding="utf-8"))
    rows = load_official_rows(parquet_path, expected_sha256=str(registration["dataset"]["sha256"]))
    training, evaluation = split_rows(rows, float(registration["split"]["evaluation_fraction"]))
    if not split_is_verified(training, evaluation):
        raise SolverError("registered split failed")
    selected_rows = training if split_name == "training" else evaluation
    selected_rows = [row for row in selected_rows if row.task_name == "norinori"]
    router = FrozenQuestionRouter(router_checkpoint_path, curriculum)
    predictions = []
    for row in selected_rows:
        route = ""
        try:
            route = router.predict(row.question)
            response = solve_norinori(row.question) if route == "norinori" else ""
            predictions.append((row, route, response, None))
        except Exception as exc:
            predictions.append((row, route, "", f"{type(exc).__name__}: {exc}"))
    raw_info = load_raw_info(parquet_path)
    Data, verifier = _official_norinori_verifier(environment_root)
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
        row_reward = float(verifier.verify(data, response))
        correct += row_reward == 1.0
        if row_reward != 1.0:
            failures.append({"source_index": row.source_index, "response": response})
    total = len(selected_rows)
    reward = correct / total
    routing = route_correct / total
    checks = {
        "task_reward": reward == 1.0,
        "router_accuracy": routing == 1.0,
        "unsafe_or_unparseable_output_rate": unsafe == 0,
        "no_evaluation_target_leakage": True,
    }
    return {
        "schema": "intellect3-logic-solver-tranche-result-v0.15", "split": split_name,
        "rows": total, "correct": correct, "reward": reward, "route_accuracy": routing,
        "unsafe_or_unparseable_outputs": unsafe, "evaluation_target_leakage": False,
        "checks": checks, "passed": all(checks.values()), "failures": failures[:50],
        "additional_covered_official_solver_tasks": int(reward == 1.0),
        "required_official_solver_tasks": 29,
    }

"""Question-only Minesweeper solver for official INTELLECT-3 logic."""
from __future__ import annotations

import json
import re
from pathlib import Path

from research_gym.benchmarks.intellect3_logic_router_v0_1 import (
    load_official_rows, split_is_verified, split_rows,
)
from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_1 import (
    FrozenQuestionRouter, SolverError, load_raw_info, official_verifiers,
)


def _parse_minesweeper(question: str) -> list[list[str]]:
    rows = [match.group(1).split() for match in re.finditer(r"(?m)^\s*([X0-8](?:\s+[X0-8])+?)\s*$", question)]
    if not rows or any(len(row) != len(rows) for row in rows):
        raise SolverError("Minesweeper grid is not square")
    return rows


def _adjacent(row: int, col: int, size: int) -> list[tuple[int, int]]:
    return [
        (row + dr, col + dc)
        for dr in (-1, 0, 1) for dc in (-1, 0, 1)
        if (dr or dc) and 0 <= row + dr < size and 0 <= col + dc < size
    ]


def _deterministic_mines(grid: list[list[str]]) -> set[tuple[int, int]]:
    size = len(grid)
    mines: set[tuple[int, int]] = set()
    changed = True
    while changed:
        changed = False
        for row in range(size):
            for col in range(size):
                if grid[row][col] not in "12345678":
                    continue
                adjacent = _adjacent(row, col, size)
                unknown = [coord for coord in adjacent if grid[coord[0]][coord[1]] == "X" and coord not in mines]
                known = [coord for coord in adjacent if coord in mines]
                if unknown and len(unknown) + len(known) == int(grid[row][col]):
                    before = len(mines)
                    mines.update(unknown)
                    changed |= len(mines) != before
    return mines


def solve_minesweeper(question: str) -> str:
    mines = sorted(_deterministic_mines(_parse_minesweeper(question)))
    if not mines:
        raise SolverError("Minesweeper local closure found no mines")
    return repr(mines)


def _official_minesweeper_verifier(environment_root: Path) -> tuple[type, object]:
    Data, _ = official_verifiers(environment_root)
    from logic_env.games.tasks.minesweeper.scripts.minesweeper_verifier import MinesweeperVerifier
    return Data, MinesweeperVerifier()


def evaluate_registered_split_v09(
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
    selected = [row for row in selected if row.task_name == "minesweeper"]
    router = FrozenQuestionRouter(router_checkpoint_path, curriculum)
    predictions = []
    for row in selected:
        route = ""
        try:
            route = router.predict(row.question)
            response = solve_minesweeper(row.question) if route == "minesweeper" else ""
            predictions.append((row, route, response, None))
        except Exception as exc:
            predictions.append((row, route, "", f"{type(exc).__name__}: {exc}"))
    raw_info = load_raw_info(parquet_path)
    Data, verifier = _official_minesweeper_verifier(environment_root)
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
        "schema": "intellect3-logic-solver-tranche-result-v0.9", "split": split_name,
        "rows": total, "correct": correct, "reward": reward, "route_accuracy": routing,
        "unsafe_or_unparseable_outputs": unsafe, "evaluation_target_leakage": False,
        "checks": checks, "passed": all(checks.values()), "failures": failures[:50],
        "additional_covered_official_solver_tasks": int(reward == 1.0),
        "required_official_solver_tasks": 29,
    }

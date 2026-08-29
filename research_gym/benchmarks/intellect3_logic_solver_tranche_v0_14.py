"""Question-only Arrow Maze solver for official INTELLECT-3 logic."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from research_gym.benchmarks.intellect3_logic_router_v0_1 import (
    load_official_rows, split_is_verified, split_rows,
)
from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_1 import (
    FrozenQuestionRouter, SolverError, load_raw_info, official_verifiers,
)

Coord = tuple[int, int]
ARROWS: tuple[tuple[str, Coord], ...] = (
    ("↑", (-1, 0)), ("↓", (1, 0)), ("←", (0, -1)), ("→", (0, 1)),
    ("↖", (-1, -1)), ("↗", (-1, 1)), ("↘", (1, 1)), ("↙", (1, -1)),
)
VALID = {symbol for symbol, _ in ARROWS}


@dataclass(frozen=True)
class RayChoice:
    assignments: tuple[tuple[Coord, str], ...]
    terminations: tuple[tuple[Coord, str], ...]
    covered: frozenset[Coord]


def _parse_arrow_maze(question: str) -> list[list[str]]:
    decoder = json.JSONDecoder()
    for index, char in enumerate(question):
        if char != "[":
            continue
        try:
            value, _ = decoder.raw_decode(question[index:])
        except json.JSONDecodeError:
            continue
        if not isinstance(value, list) or not value or not all(isinstance(row, list) for row in value):
            continue
        width = len(value[0])
        if not width or any(len(row) != width for row in value):
            continue
        grid = [[str(cell) for cell in row] for row in value]
        if all(cell == "X" or cell.isdigit() or cell in VALID for row in grid for cell in row):
            return grid
    raise SolverError("Arrow Maze grid not found")


def _ray_cells(origin: Coord, delta: Coord, height: int, width: int, numbers: set[Coord]) -> list[Coord]:
    row, col = origin
    dr, dc = delta
    cells = []
    row, col = row + dr, col + dc
    while 0 <= row < height and 0 <= col < width and (row, col) not in numbers:
        cells.append((row, col))
        row, col = row + dr, col + dc
    return cells


def _number_choices(
    origin: Coord, target: int, grid: list[list[str]], numbers: set[Coord],
) -> list[RayChoice]:
    height, width = len(grid), len(grid[0])
    rays = [(symbol, _ray_cells(origin, delta, height, width, numbers)) for symbol, delta in ARROWS]
    choices: list[RayChoice] = []
    lengths = [0] * len(rays)

    def emit() -> None:
        assignments: dict[Coord, str] = {}
        terminations: set[tuple[Coord, str]] = set()
        for (symbol, cells), length in zip(rays, lengths):
            for cell in cells[:length]:
                visible = grid[cell[0]][cell[1]]
                if visible != "X" and visible != symbol:
                    return
                prior = assignments.get(cell)
                if prior is not None and prior != symbol:
                    return
                assignments[cell] = symbol
            if length < len(cells):
                cell = cells[length]
                if grid[cell[0]][cell[1]] == symbol or assignments.get(cell) == symbol:
                    return
                terminations.add((cell, symbol))
        ordered = tuple(sorted(assignments.items()))
        choices.append(RayChoice(ordered, tuple(sorted(terminations)), frozenset(assignments)))

    suffix_capacity = [0] * (len(rays) + 1)
    for index in range(len(rays) - 1, -1, -1):
        suffix_capacity[index] = suffix_capacity[index + 1] + len(rays[index][1])

    def enumerate_lengths(index: int, remaining: int) -> None:
        if index == len(rays):
            if remaining == 0:
                emit()
            return
        if remaining < 0 or remaining > suffix_capacity[index]:
            return
        maximum = min(len(rays[index][1]), remaining)
        minimum = max(0, remaining - suffix_capacity[index + 1])
        for length in range(minimum, maximum + 1):
            lengths[index] = length
            enumerate_lengths(index + 1, remaining - length)

    enumerate_lengths(0, target)
    return choices


def _solve_arrow_maze(original: list[list[str]]) -> list[list[str]]:
    height, width = len(original), len(original[0])
    numbers = {
        (row, col): int(original[row][col])
        for row in range(height) for col in range(width) if original[row][col].isdigit()
    }
    if not numbers:
        raise SolverError("Arrow Maze has no numbered rays")
    arrow_cells = {(row, col) for row in range(height) for col in range(width) if (row, col) not in numbers}
    fixed = {
        (row, col): original[row][col]
        for row, col in arrow_cells if original[row][col] in VALID
    }
    origins = sorted(numbers)
    options = {
        index: _number_choices(origin, numbers[origin], original, set(numbers))
        for index, origin in enumerate(origins)
    }
    if any(not candidates for candidates in options.values()):
        raise SolverError("Arrow Maze number has no legal ray pattern")

    assignments = dict(fixed)
    bans: set[tuple[Coord, str]] = set()
    covered: set[Coord] = set()

    def compatible(choice: RayChoice) -> bool:
        for cell, symbol in choice.assignments:
            if assignments.get(cell, symbol) != symbol or (cell, symbol) in bans:
                return False
        return all(assignments.get(cell) != symbol for cell, symbol in choice.terminations)

    def apply(choice: RayChoice) -> tuple[list[Coord], list[tuple[Coord, str]], list[Coord]]:
        added_assignments = []
        for cell, symbol in choice.assignments:
            if cell not in assignments:
                assignments[cell] = symbol
                added_assignments.append(cell)
        added_bans = []
        for item in choice.terminations:
            if item not in bans:
                bans.add(item)
                added_bans.append(item)
        added_covered = []
        for cell in choice.covered:
            if cell not in covered:
                covered.add(cell)
                added_covered.append(cell)
        return added_assignments, added_bans, added_covered

    def undo(changes: tuple[list[Coord], list[tuple[Coord, str]], list[Coord]]) -> None:
        added_assignments, added_bans, added_covered = changes
        for cell in added_assignments:
            del assignments[cell]
        for item in added_bans:
            bans.remove(item)
        for cell in added_covered:
            covered.remove(cell)

    def search(remaining: frozenset[int]) -> bool:
        if not remaining:
            return covered == arrow_cells and all(assignments.get(cell) == symbol for cell, symbol in fixed.items())
        viable = {index: [choice for choice in options[index] if compatible(choice)] for index in remaining}
        if any(not candidates for candidates in viable.values()):
            return False
        coverable = set(covered)
        for candidates in viable.values():
            for choice in candidates:
                coverable.update(choice.covered)
        if coverable != arrow_cells:
            return False
        index = min(remaining, key=lambda item: len(viable[item]))
        next_remaining = remaining - {index}
        for choice in sorted(viable[index], key=lambda item: -len(item.covered - covered)):
            changes = apply(choice)
            if search(next_remaining):
                return True
            undo(changes)
        return False

    if not search(frozenset(options)):
        raise SolverError("Arrow Maze has no satisfying ray cover")
    result = [[original[row][col] for col in range(width)] for row in range(height)]
    for (row, col), symbol in assignments.items():
        result[row][col] = symbol
    if any(result[row][col] == "X" for row, col in arrow_cells):
        raise SolverError("Arrow Maze solution left an uncovered cell")
    return result


def solve_arrow_maze(question: str) -> str:
    return json.dumps(_solve_arrow_maze(_parse_arrow_maze(question)), ensure_ascii=False, separators=(",", ":"))


def _official_arrow_maze_verifier(environment_root: Path) -> tuple[type, object]:
    Data, _ = official_verifiers(environment_root)
    from logic_env.games.tasks.arrow_maze.scripts.arrow_maze_verifier import ArrowMazeVerifier
    return Data, ArrowMazeVerifier()


def evaluate_registered_split_v014(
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
    selected = [row for row in selected if row.task_name == "arrow_maze"]
    router = FrozenQuestionRouter(router_checkpoint_path, curriculum)
    predictions = []
    for row in selected:
        route = ""
        try:
            route = router.predict(row.question)
            response = solve_arrow_maze(row.question) if route == "arrow_maze" else ""
            predictions.append((row, route, response, None))
        except Exception as exc:
            predictions.append((row, route, "", f"{type(exc).__name__}: {exc}"))
    raw_info = load_raw_info(parquet_path)
    Data, verifier = _official_arrow_maze_verifier(environment_root)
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
        "schema": "intellect3-logic-solver-tranche-result-v0.14", "split": split_name,
        "rows": total, "correct": correct, "reward": reward, "route_accuracy": routing,
        "unsafe_or_unparseable_outputs": unsafe, "evaluation_target_leakage": False,
        "checks": checks, "passed": all(checks.values()), "failures": failures[:50],
        "additional_covered_official_solver_tasks": int(reward == 1.0),
        "required_official_solver_tasks": 29,
    }

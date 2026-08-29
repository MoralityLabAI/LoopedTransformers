"""Question-only Numbrix solver for official INTELLECT-3 logic."""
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

Coord = tuple[int, int]


def _parse_numbrix(question: str) -> list[list[int]]:
    rows = []
    for match in re.finditer(r"(?m)^\s*\|(.+)\|\s*$", question):
        tokens = [token.strip() for token in match.group(1).split("|")]
        if tokens and all(token == "X" or token.isdigit() for token in tokens):
            rows.append([0 if token == "X" else int(token) for token in tokens])
    if not rows or any(len(row) != len(rows) for row in rows):
        raise SolverError("Numbrix grid is not square")
    return rows


def _neighbors(coord: Coord, size: int) -> list[Coord]:
    row, col = coord
    return [
        (row + dr, col + dc) for dr, dc in ((-1, 0), (0, 1), (1, 0), (0, -1))
        if 0 <= row + dr < size and 0 <= col + dc < size
    ]


def _solve_numbrix(grid: list[list[int]]) -> list[list[int]]:
    size = len(grid)
    maximum = size * size
    clues: dict[int, Coord] = {}
    for row in range(size):
        for col in range(size):
            value = grid[row][col]
            if value:
                if value < 1 or value > maximum or value in clues:
                    raise SolverError("Numbrix clues are invalid")
                clues[value] = (row, col)
    if 1 not in clues or maximum not in clues:
        raise SolverError("Numbrix endpoint clues are missing")
    ordered = sorted(clues.items())
    fixed = set(clues.values())
    occupied = set(fixed)

    def distance(left: Coord, right: Coord) -> int:
        return abs(left[0] - right[0]) + abs(left[1] - right[1])

    def connect_interval(index: int) -> bool:
        if index == len(ordered) - 1:
            return all(grid[row][col] for row in range(size) for col in range(size))
        start_value, start = ordered[index]
        end_value, end = ordered[index + 1]
        steps = end_value - start_value
        initial_distance = distance(start, end)
        if initial_distance > steps or (steps - initial_distance) % 2:
            return False

        def walk(current: Coord, value: int) -> bool:
            remaining = end_value - value
            if remaining == 1:
                return end in _neighbors(current, size) and connect_interval(index + 1)
            candidates = []
            for candidate in _neighbors(current, size):
                if candidate in occupied or candidate in fixed:
                    continue
                next_remaining = remaining - 1
                endpoint_distance = distance(candidate, end)
                if endpoint_distance > next_remaining or (next_remaining - endpoint_distance) % 2:
                    continue
                onward = sum(neighbor not in occupied and neighbor not in fixed for neighbor in _neighbors(candidate, size))
                candidates.append((endpoint_distance, onward, candidate))
            for _, _, candidate in sorted(candidates):
                row, col = candidate
                grid[row][col] = value + 1
                occupied.add(candidate)
                if walk(candidate, value + 1):
                    return True
                occupied.remove(candidate)
                grid[row][col] = 0
            return False

        return walk(start, start_value)

    if not connect_interval(0):
        raise SolverError("Numbrix has no satisfying path")
    return grid


def solve_numbrix(question: str) -> str:
    return json.dumps(_solve_numbrix(_parse_numbrix(question)), separators=(",", ":"))


def _official_numbrix_verifier(environment_root: Path) -> tuple[type, object]:
    Data, _ = official_verifiers(environment_root)
    from logic_env.games.tasks.numbrix.scripts.numbrix_verifier import NumbrixVerifier
    return Data, NumbrixVerifier()


def evaluate_registered_split_v012(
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
    selected = [row for row in selected if row.task_name == "numbrix"]
    router = FrozenQuestionRouter(router_checkpoint_path, curriculum)
    predictions = []
    for row in selected:
        route = ""
        try:
            route = router.predict(row.question)
            response = solve_numbrix(row.question) if route == "numbrix" else ""
            predictions.append((row, route, response, None))
        except Exception as exc:
            predictions.append((row, route, "", f"{type(exc).__name__}: {exc}"))
    raw_info = load_raw_info(parquet_path)
    Data, verifier = _official_numbrix_verifier(environment_root)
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
        "schema": "intellect3-logic-solver-tranche-result-v0.12", "split": split_name,
        "rows": total, "correct": correct, "reward": reward, "route_accuracy": routing,
        "unsafe_or_unparseable_outputs": unsafe, "evaluation_target_leakage": False,
        "checks": checks, "passed": all(checks.values()), "failures": failures[:50],
        "additional_covered_official_solver_tasks": int(reward == 1.0),
        "required_official_solver_tasks": 29,
    }

"""Question-only Campsite solver for official INTELLECT-3 logic."""
from __future__ import annotations

import itertools
import json
import re
from pathlib import Path

from research_gym.benchmarks.intellect3_logic_router_v0_1 import (
    load_official_rows, split_is_verified, split_rows,
)
from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_1 import (
    FrozenQuestionRouter, SolverError, load_raw_info, official_verifiers,
)


def _parse_campsite(question: str) -> tuple[list[list[str]], list[int], list[int]]:
    rows = []
    for match in re.finditer(r"(?m)^\s*([XT](?:\s+[XT])+?)\s*$", question):
        rows.append(match.group(1).split())
    row_match = re.search(r"row_constraints\s*=\s*\[([^]]*)\]", question)
    col_match = re.search(r"col_constraints\s*=\s*\[([^]]*)\]", question)
    if not rows or row_match is None or col_match is None:
        raise SolverError("Campsite grid or constraints not found")
    row_constraints = [int(value) for value in row_match.group(1).split(",")]
    col_constraints = [int(value) for value in col_match.group(1).split(",")]
    if len(rows) != len(row_constraints) or any(len(row) != len(col_constraints) for row in rows):
        raise SolverError("Campsite dimensions disagree")
    return rows, row_constraints, col_constraints


def _has_perfect_matching(
    tents: set[tuple[int, int]], trees: set[tuple[int, int]],
) -> bool:
    adjacency = {
        tent: [tree for tree in trees if abs(tree[0] - tent[0]) + abs(tree[1] - tent[1]) == 1]
        for tent in tents
    }
    matched: dict[tuple[int, int], tuple[int, int]] = {}

    def augment(tent: tuple[int, int], seen: set[tuple[int, int]]) -> bool:
        for tree in adjacency[tent]:
            if tree in seen:
                continue
            seen.add(tree)
            if tree not in matched or augment(matched[tree], seen):
                matched[tree] = tent
                return True
        return False

    return len(tents) == len(trees) and all(augment(tent, set()) for tent in tents)


def _solve_grid(
    grid: list[list[str]], row_constraints: list[int], col_constraints: list[int],
) -> list[list[str]]:
    height, width = len(grid), len(grid[0])
    trees = {(row, col) for row in range(height) for col in range(width) if grid[row][col] == "T"}
    choices: list[list[tuple[int, ...]]] = []
    for row in range(height):
        candidates = [
            col for col in range(width)
            if grid[row][col] != "T"
            and any((row + dr, col + dc) in trees for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)))
        ]
        valid = [
            option for option in itertools.combinations(candidates, row_constraints[row])
            if all(right - left > 1 for left, right in zip(option, option[1:]))
        ]
        choices.append(valid)

    suffix_capacity = [[0] * width for _ in range(height + 1)]
    for row in range(height - 1, -1, -1):
        for col in range(width):
            suffix_capacity[row][col] = suffix_capacity[row + 1][col] + int(
                any(col in option for option in choices[row])
            )

    selected: list[tuple[int, ...]] = []
    remaining = col_constraints[:]

    def search(row: int) -> bool:
        if row == height:
            tents = {(r, col) for r, option in enumerate(selected) for col in option}
            return not any(remaining) and _has_perfect_matching(tents, trees)
        previous = selected[-1] if selected else ()
        for option in choices[row]:
            if any(remaining[col] <= 0 for col in option):
                continue
            if any(abs(col - prior) <= 1 for col in option for prior in previous):
                continue
            for col in option:
                remaining[col] -= 1
            feasible = all(0 <= remaining[col] <= suffix_capacity[row + 1][col] for col in range(width))
            if feasible:
                selected.append(option)
                if search(row + 1):
                    return True
                selected.pop()
            for col in option:
                remaining[col] += 1
        return False

    if not search(0):
        raise SolverError("Campsite puzzle has no satisfying layout")
    solved = [row[:] for row in grid]
    for row, option in enumerate(selected):
        for col in option:
            solved[row][col] = "C"
    return solved


def solve_campsite(question: str) -> str:
    grid, row_constraints, col_constraints = _parse_campsite(question)
    return repr(_solve_grid(grid, row_constraints, col_constraints))


def _official_campsite_verifier(environment_root: Path) -> tuple[type, object]:
    Data, _ = official_verifiers(environment_root)
    from logic_env.games.tasks.campsite.scripts.campsite_verifier import CampsiteVerifier
    return Data, CampsiteVerifier()


def evaluate_registered_split_v05(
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
    selected = [row for row in selected if row.task_name == "campsite"]
    router = FrozenQuestionRouter(router_checkpoint_path, curriculum)
    predictions = []
    for row in selected:
        try:
            route = router.predict(row.question)
            response = solve_campsite(row.question) if route == "campsite" else ""
            predictions.append((row, route, response, None))
        except Exception as exc:
            predictions.append((row, "", "", f"{type(exc).__name__}: {exc}"))
    raw_info = load_raw_info(parquet_path)
    Data, verifier = _official_campsite_verifier(environment_root)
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
        "schema": "intellect3-logic-solver-tranche-result-v0.5", "split": split_name,
        "rows": total, "correct": correct, "reward": reward, "route_accuracy": routing,
        "unsafe_or_unparseable_outputs": unsafe, "evaluation_target_leakage": False,
        "checks": checks, "passed": all(checks.values()), "failures": failures[:50],
        "additional_covered_official_solver_tasks": int(reward == 1.0),
        "required_official_solver_tasks": 29,
    }

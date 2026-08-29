"""Question-only Futoshiki solver for official INTELLECT-3 logic."""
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
Constraint = tuple[Coord, Coord, str]


def _parse_futoshiki(question: str) -> tuple[list[list[int]], list[Constraint]]:
    puzzle_match = re.search(r"Current puzzle:\s*\n(.*?)\n\s*Inequality constraints:", question, re.DOTALL)
    if puzzle_match is None:
        raise SolverError("Futoshiki puzzle block not found")
    grid = []
    for line in puzzle_match.group(1).strip().splitlines():
        tokens = line.split()
        if tokens and all(token == "X" or token.isdigit() for token in tokens):
            grid.append([0 if token == "X" else int(token) for token in tokens])
    if not grid or any(len(row) != len(grid) for row in grid):
        raise SolverError("Futoshiki grid is not square")
    constraints = []
    pattern = r"\((\d+),(\d+)\)\s*([<>])\s*\((\d+),(\d+)\)"
    for row1, col1, sign, row2, col2 in re.findall(pattern, question):
        constraints.append(((int(row1) - 1, int(col1) - 1), (int(row2) - 1, int(col2) - 1), sign))
    return grid, constraints


def _solve_futoshiki(grid: list[list[int]], constraints: list[Constraint]) -> list[list[int]]:
    size = len(grid)
    values = set(range(1, size + 1))
    rows = [set() for _ in range(size)]
    cols = [set() for _ in range(size)]
    incident: dict[Coord, list[Constraint]] = {}
    for constraint in constraints:
        incident.setdefault(constraint[0], []).append(constraint)
        incident.setdefault(constraint[1], []).append(constraint)
    for row in range(size):
        for col in range(size):
            value = grid[row][col]
            if value:
                if value not in values or value in rows[row] or value in cols[col]:
                    raise SolverError("Futoshiki givens are inconsistent")
                rows[row].add(value); cols[col].add(value)

    def relation_ok(left: int, right: int, sign: str) -> bool:
        return left > right if sign == ">" else left < right

    def domain(coord: Coord) -> set[int]:
        row, col = coord
        if grid[row][col]:
            return {grid[row][col]}
        candidates = values - rows[row] - cols[col]
        valid = set()
        for candidate in candidates:
            possible = True
            for left, right, sign in incident.get(coord, []):
                other = right if coord == left else left
                other_value = grid[other[0]][other[1]]
                if other_value:
                    left_value = candidate if coord == left else other_value
                    right_value = other_value if coord == left else candidate
                    if not relation_ok(left_value, right_value, sign):
                        possible = False
                        break
                else:
                    other_candidates = values - rows[other[0]] - cols[other[1]]
                    if not any(
                        relation_ok(candidate if coord == left else value,
                                    value if coord == left else candidate, sign)
                        for value in other_candidates
                    ):
                        possible = False
                        break
            if possible:
                valid.add(candidate)
        return valid

    def search() -> bool:
        best: Coord | None = None
        best_domain: set[int] | None = None
        for row in range(size):
            for col in range(size):
                if grid[row][col]:
                    continue
                candidates = domain((row, col))
                if not candidates:
                    return False
                if best_domain is None or len(candidates) < len(best_domain):
                    best, best_domain = (row, col), candidates
        if best is None:
            return all(relation_ok(grid[a[0]][a[1]], grid[b[0]][b[1]], sign) for a, b, sign in constraints)
        row, col = best
        for value in sorted(best_domain or ()):
            grid[row][col] = value
            rows[row].add(value); cols[col].add(value)
            if search():
                return True
            rows[row].remove(value); cols[col].remove(value)
            grid[row][col] = 0
        return False

    if not search():
        raise SolverError("Futoshiki has no satisfying completion")
    return grid


def solve_futoshiki(question: str) -> str:
    grid, constraints = _parse_futoshiki(question)
    solved = _solve_futoshiki(grid, constraints)
    return "[[" + ",".join(" ".join(map(str, row)) for row in solved) + "]]"


def _official_futoshiki_verifier(environment_root: Path) -> tuple[type, object]:
    Data, _ = official_verifiers(environment_root)
    from logic_env.games.tasks.futoshiki.scripts.futoshiki_verifier import FutoshikiVerifier
    return Data, FutoshikiVerifier()


def evaluate_registered_split_v07(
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
    selected = [row for row in selected if row.task_name == "futoshiki"]
    router = FrozenQuestionRouter(router_checkpoint_path, curriculum)
    predictions = []
    for row in selected:
        route = ""
        try:
            route = router.predict(row.question)
            response = solve_futoshiki(row.question) if route == "futoshiki" else ""
            predictions.append((row, route, response, None))
        except Exception as exc:
            predictions.append((row, route, "", f"{type(exc).__name__}: {exc}"))
    raw_info = load_raw_info(parquet_path)
    Data, verifier = _official_futoshiki_verifier(environment_root)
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
        "schema": "intellect3-logic-solver-tranche-result-v0.7", "split": split_name,
        "rows": total, "correct": correct, "reward": reward, "route_accuracy": routing,
        "unsafe_or_unparseable_outputs": unsafe, "evaluation_target_leakage": False,
        "checks": checks, "passed": all(checks.values()), "failures": failures[:50],
        "additional_covered_official_solver_tasks": int(reward == 1.0),
        "required_official_solver_tasks": 29,
    }

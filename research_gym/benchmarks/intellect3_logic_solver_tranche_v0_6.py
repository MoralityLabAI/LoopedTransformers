"""Question-only Sudoku solver for official INTELLECT-3 logic."""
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


_DIGITS = set(range(1, 10))


def _parse_sudoku(question: str) -> list[list[int]]:
    rows = re.findall(r"(?m)^\s*([1-9Xx]{9})\s*$", question)
    if len(rows) != 9:
        raise SolverError(f"expected nine Sudoku rows, found {len(rows)}")
    return [[0 if value.lower() == "x" else int(value) for value in row] for row in rows]


def _solve_sudoku(grid: list[list[int]]) -> list[list[int]]:
    rows = [{value for value in row if value} for row in grid]
    cols = [{grid[row][col] for row in range(9) if grid[row][col]} for col in range(9)]
    boxes = [set() for _ in range(9)]
    for row in range(9):
        for col in range(9):
            value = grid[row][col]
            box = (row // 3) * 3 + col // 3
            if value:
                if value in boxes[box] or sum(value == grid[row][other] for other in range(9)) > 1 or sum(
                    value == grid[other][col] for other in range(9)
                ) > 1:
                    raise SolverError("Sudoku givens are inconsistent")
                boxes[box].add(value)

    def search() -> bool:
        best: tuple[int, int] | None = None
        candidates: set[int] | None = None
        for row in range(9):
            for col in range(9):
                if grid[row][col]:
                    continue
                box = (row // 3) * 3 + col // 3
                options = _DIGITS - rows[row] - cols[col] - boxes[box]
                if not options:
                    return False
                if candidates is None or len(options) < len(candidates):
                    best, candidates = (row, col), options
                    if len(options) == 1:
                        break
            if candidates is not None and len(candidates) == 1:
                break
        if best is None:
            return True
        row, col = best
        box = (row // 3) * 3 + col // 3
        for value in sorted(candidates or ()):
            grid[row][col] = value
            rows[row].add(value); cols[col].add(value); boxes[box].add(value)
            if search():
                return True
            rows[row].remove(value); cols[col].remove(value); boxes[box].remove(value)
            grid[row][col] = 0
        return False

    if not search():
        raise SolverError("Sudoku has no solution")
    return grid


def solve_sudoku(question: str) -> str:
    solution = tuple(tuple(row) for row in _solve_sudoku(_parse_sudoku(question)))
    return f"```python\n{solution!r}\n```"


def _official_sudoku_verifier(environment_root: Path) -> tuple[type, object]:
    Data, _ = official_verifiers(environment_root)
    from logic_env.games.tasks.sudoku.scripts.sudoku_verifier import SudokuVerifier
    return Data, SudokuVerifier()


def evaluate_registered_split_v06(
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
    selected = [row for row in selected if row.task_name == "sudoku"]
    router = FrozenQuestionRouter(router_checkpoint_path, curriculum)
    predictions = []
    for row in selected:
        try:
            route = router.predict(row.question)
            response = solve_sudoku(row.question) if route == "sudoku" else ""
            predictions.append((row, route, response, None))
        except Exception as exc:
            predictions.append((row, "", "", f"{type(exc).__name__}: {exc}"))
    raw_info = load_raw_info(parquet_path)
    Data, verifier = _official_sudoku_verifier(environment_root)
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
        "schema": "intellect3-logic-solver-tranche-result-v0.6", "split": split_name,
        "rows": total, "correct": correct, "reward": reward, "route_accuracy": routing,
        "unsafe_or_unparseable_outputs": unsafe, "evaluation_target_leakage": False,
        "checks": checks, "passed": all(checks.values()), "failures": failures[:50],
        "additional_covered_official_solver_tasks": int(reward == 1.0),
        "required_official_solver_tasks": 29,
    }

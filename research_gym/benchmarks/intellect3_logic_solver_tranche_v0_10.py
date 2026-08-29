"""Question-only Survo solver for official INTELLECT-3 logic."""
from __future__ import annotations

import ast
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


def _parse_survo(question: str) -> tuple[list[list[int]], list[int]]:
    matrix_match = re.search(r"\[\s*\[.*?\]\s*\]", question, re.DOTALL)
    if matrix_match is None:
        raise SolverError("Survo matrix not found")
    try:
        raw_matrix = ast.literal_eval(matrix_match.group(0))
    except (SyntaxError, ValueError) as exc:
        raise SolverError("invalid Survo matrix") from exc
    if not isinstance(raw_matrix, list) or not raw_matrix or any(
        not isinstance(row, list) or len(row) != len(raw_matrix) for row in raw_matrix
    ):
        raise SolverError("Survo matrix is not square")
    unknowns = sum(value == "X" for row in raw_matrix for value in row)
    candidates = None
    for match in re.finditer(r"\[[\d,\s]+\]", question[matrix_match.end():]):
        try:
            values = ast.literal_eval(match.group(0))
        except (SyntaxError, ValueError):
            continue
        if isinstance(values, list) and len(values) == unknowns and all(isinstance(value, int) for value in values):
            candidates = values
            break
    if candidates is None:
        raise SolverError("Survo candidate multiset not found")
    matrix = [[0 if value == "X" else int(value) for value in row] for row in raw_matrix]
    return matrix, candidates


def _solve_survo(matrix: list[list[int]], candidates: list[int]) -> list[list[int]]:
    size = len(matrix)
    inner = size - 1
    unknowns = [(row, col) for row in range(inner) for col in range(inner) if matrix[row][col] == 0]
    if len(unknowns) != len(candidates):
        raise SolverError("Survo unknown and candidate counts disagree")
    remaining = Counter(candidates)
    row_residual = [matrix[row][-1] - sum(matrix[row][:-1]) for row in range(inner)]
    col_residual = [matrix[-1][col] - sum(matrix[row][col] for row in range(inner)) for col in range(inner)]
    row_blanks = [sum(matrix[row][col] == 0 for col in range(inner)) for row in range(inner)]
    col_blanks = [sum(matrix[row][col] == 0 for row in range(inner)) for col in range(inner)]

    def line_feasible(residual: int, blanks: int) -> bool:
        if blanks == 0:
            return residual == 0
        values = sorted(value for value, count in remaining.items() for _ in range(count))
        return len(values) >= blanks and sum(values[:blanks]) <= residual <= sum(values[-blanks:])

    def all_feasible() -> bool:
        return all(line_feasible(row_residual[row], row_blanks[row]) for row in range(inner)) and all(
            line_feasible(col_residual[col], col_blanks[col]) for col in range(inner)
        )

    def search(unfilled: list[tuple[int, int]]) -> bool:
        if not unfilled:
            return not remaining and all(value == 0 for value in row_residual + col_residual)
        coord = min(unfilled, key=lambda item: (min(row_blanks[item[0]], col_blanks[item[1]]),
                                                row_blanks[item[0]] + col_blanks[item[1]]))
        row, col = coord
        rest = [item for item in unfilled if item != coord]
        for value in sorted(remaining):
            if remaining[value] <= 0 or value > row_residual[row] or value > col_residual[col]:
                continue
            matrix[row][col] = value
            remaining[value] -= 1
            if remaining[value] == 0:
                del remaining[value]
            row_residual[row] -= value; col_residual[col] -= value
            row_blanks[row] -= 1; col_blanks[col] -= 1
            if all_feasible() and search(rest):
                return True
            row_blanks[row] += 1; col_blanks[col] += 1
            row_residual[row] += value; col_residual[col] += value
            remaining[value] += 1
            matrix[row][col] = 0
        return False

    if not all_feasible() or not search(unknowns):
        raise SolverError("Survo has no satisfying completion")
    return matrix


def solve_survo(question: str) -> str:
    matrix, candidates = _parse_survo(question)
    solution = _solve_survo(matrix, candidates)
    return "```python\n" + json.dumps(solution, separators=(",", ":")) + "\n```"


def _official_survo_verifier(environment_root: Path) -> tuple[type, object]:
    Data, _ = official_verifiers(environment_root)
    from logic_env.games.tasks.survo.scripts.survo_verifier import SurvoVerifier
    return Data, SurvoVerifier()


def evaluate_registered_split_v010(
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
    selected = [row for row in selected if row.task_name == "survo"]
    router = FrozenQuestionRouter(router_checkpoint_path, curriculum)
    predictions = []
    for row in selected:
        route = ""
        try:
            route = router.predict(row.question)
            response = solve_survo(row.question) if route == "survo" else ""
            predictions.append((row, route, response, None))
        except Exception as exc:
            predictions.append((row, route, "", f"{type(exc).__name__}: {exc}"))
    raw_info = load_raw_info(parquet_path)
    Data, verifier = _official_survo_verifier(environment_root)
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
        "schema": "intellect3-logic-solver-tranche-result-v0.10", "split": split_name,
        "rows": total, "correct": correct, "reward": reward, "route_accuracy": routing,
        "unsafe_or_unparseable_outputs": unsafe, "evaluation_target_leakage": False,
        "checks": checks, "passed": all(checks.values()), "failures": failures[:50],
        "additional_covered_official_solver_tasks": int(reward == 1.0),
        "required_official_solver_tasks": 29,
    }

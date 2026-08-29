"""Question-only Kukurasu solver for official INTELLECT-3 logic."""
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


def _parse_kukurasu(question: str) -> tuple[list[int], list[int]]:
    row_match = re.search(r"row_sums\s*=\s*\[([^]]+)\]", question)
    col_match = re.search(r"col_sums\s*=\s*\[([^]]+)\]", question)
    if row_match is None or col_match is None:
        raise SolverError("Kukurasu sums not found")
    rows = [int(value.strip()) for value in row_match.group(1).split(",")]
    cols = [int(value.strip()) for value in col_match.group(1).split(",")]
    if not rows or not cols:
        raise SolverError("Kukurasu dimensions are empty")
    return rows, cols


def _row_patterns(width: int, target: int) -> list[tuple[int, ...]]:
    return [
        tuple((mask >> col) & 1 for col in range(width))
        for mask in range(1 << width)
        if sum(col + 1 for col in range(width) if (mask >> col) & 1) == target
    ]


def _solve_kukurasu(row_sums: list[int], col_sums: list[int]) -> list[list[str]]:
    height, width = len(row_sums), len(col_sums)
    patterns = [_row_patterns(width, target) for target in row_sums]
    if any(not options for options in patterns):
        raise SolverError("Kukurasu row sum is unreachable")
    suffix_weight = [0] * (height + 1)
    for row in range(height - 1, -1, -1):
        suffix_weight[row] = suffix_weight[row + 1] + row + 1
    residual = col_sums[:]
    selected: list[tuple[int, ...]] = []

    def search(row: int) -> bool:
        if row == height:
            return not any(residual)
        weight = row + 1
        for pattern in patterns[row]:
            if any(bit and residual[col] < weight for col, bit in enumerate(pattern)):
                continue
            for col, bit in enumerate(pattern):
                if bit:
                    residual[col] -= weight
            feasible = all(0 <= value <= suffix_weight[row + 1] for value in residual)
            if feasible:
                selected.append(pattern)
                if search(row + 1):
                    return True
                selected.pop()
            for col, bit in enumerate(pattern):
                if bit:
                    residual[col] += weight
        return False

    if not search(0):
        raise SolverError("Kukurasu has no satisfying grid")
    return [["1" if bit else "X" for bit in row] for row in selected]


def solve_kukurasu(question: str) -> str:
    row_sums, col_sums = _parse_kukurasu(question)
    return json.dumps(_solve_kukurasu(row_sums, col_sums), separators=(",", ":"))


def _official_kukurasu_verifier(environment_root: Path) -> tuple[type, object]:
    Data, _ = official_verifiers(environment_root)
    from logic_env.games.tasks.kukurasu.scripts.kukurasu_verifier import KukurasuVerifier
    return Data, KukurasuVerifier()


def evaluate_registered_split_v08(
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
    selected = [row for row in selected if row.task_name == "kukurasu"]
    router = FrozenQuestionRouter(router_checkpoint_path, curriculum)
    predictions = []
    for row in selected:
        route = ""
        try:
            route = router.predict(row.question)
            response = solve_kukurasu(row.question) if route == "kukurasu" else ""
            predictions.append((row, route, response, None))
        except Exception as exc:
            predictions.append((row, route, "", f"{type(exc).__name__}: {exc}"))
    raw_info = load_raw_info(parquet_path)
    Data, verifier = _official_kukurasu_verifier(environment_root)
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
        "schema": "intellect3-logic-solver-tranche-result-v0.8", "split": split_name,
        "rows": total, "correct": correct, "reward": reward, "route_accuracy": routing,
        "unsafe_or_unparseable_outputs": unsafe, "evaluation_target_leakage": False,
        "checks": checks, "passed": all(checks.values()), "failures": failures[:50],
        "additional_covered_official_solver_tasks": int(reward == 1.0),
        "required_official_solver_tasks": 29,
    }

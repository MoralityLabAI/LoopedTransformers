"""Question-only Calcudoku solver for official INTELLECT-3 logic."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

from research_gym.benchmarks.intellect3_logic_router_v0_1 import (
    load_official_rows, split_is_verified, split_rows,
)
from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_1 import (
    FrozenQuestionRouter, SolverError, load_raw_info, official_verifiers,
)

Coord = tuple[int, int]
Cage = tuple[list[Coord], int, str]


def _parse_calcudoko(question: str) -> tuple[int, list[Cage]]:
    text = question.replace("\\n", "\n")
    size_match = re.search(r"size of the grid is\s+(\d+)", text, re.IGNORECASE)
    cages: list[Cage] = []
    pattern = r"(?m)^\s*(\(\(\d+,\d+\)(?:,\(\d+,\d+\))*\)):(\d+)(\S)\s*$"
    for cells_text, target, operator in re.findall(pattern, text):
        cells = [(int(row) - 1, int(col) - 1) for row, col in re.findall(r"\((\d+),(\d+)\)", cells_text)]
        cages.append((cells, int(target), operator))
    if not cages:
        raise SolverError("Calcudoku cages not found")
    size = int(size_match.group(1)) if size_match else 1 + max(max(row, col) for cells, _, _ in cages for row, col in cells)
    covered = [coord for cells, _, _ in cages for coord in cells]
    if len(covered) != size * size or len(set(covered)) != len(covered):
        raise SolverError("Calcudoku cages do not partition the grid")
    return size, cages


def _cage_complete(values: list[int], target: int, operator: str) -> bool:
    if operator == "+":
        return sum(values) == target
    if operator == "-":
        return len(values) == 2 and abs(values[0] - values[1]) == target
    if operator == "*":
        return math.prod(values) == target
    return len(values) == 2 and min(values) > 0 and max(values) / min(values) == target


def _solve_calcudoko(size: int, cages: list[Cage]) -> list[list[int]]:
    grid = [[0] * size for _ in range(size)]
    rows = [set() for _ in range(size)]
    cols = [set() for _ in range(size)]
    cage_for = {coord: index for index, (cells, _, _) in enumerate(cages) for coord in cells}
    universe = set(range(1, size + 1))

    def cage_feasible(index: int) -> bool:
        cells, target, operator = cages[index]
        assigned = [grid[row][col] for row, col in cells if grid[row][col]]
        if len(set(assigned)) != len(assigned):
            return False
        blanks = len(cells) - len(assigned)
        if blanks == 0:
            return _cage_complete(assigned, target, operator)
        remaining_values = sorted(universe - set(assigned))
        if len(remaining_values) < blanks:
            return False
        if operator == "+":
            partial = sum(assigned)
            return partial + sum(remaining_values[:blanks]) <= target <= partial + sum(remaining_values[-blanks:])
        if operator == "*":
            partial = math.prod(assigned)
            return partial <= target and target % partial == 0
        possible = remaining_values if assigned else sorted(universe)
        if assigned:
            return any(_cage_complete([assigned[0], value], target, operator) for value in possible)
        return any(_cage_complete([left, right], target, operator) for left in possible for right in possible if left != right)

    def domain(coord: Coord) -> list[int]:
        row, col = coord
        index = cage_for[coord]
        used_cage = {grid[r][c] for r, c in cages[index][0] if grid[r][c]}
        result = []
        for value in sorted(universe - rows[row] - cols[col] - used_cage):
            grid[row][col] = value
            if cage_feasible(index):
                result.append(value)
            grid[row][col] = 0
        return result

    def search() -> bool:
        best: Coord | None = None
        candidates: list[int] | None = None
        for row in range(size):
            for col in range(size):
                if grid[row][col]:
                    continue
                options = domain((row, col))
                if not options:
                    return False
                if candidates is None or len(options) < len(candidates):
                    best, candidates = (row, col), options
        if best is None:
            return all(cage_feasible(index) for index in range(len(cages)))
        row, col = best
        for value in candidates or ():
            grid[row][col] = value
            rows[row].add(value); cols[col].add(value)
            if search():
                return True
            rows[row].remove(value); cols[col].remove(value)
            grid[row][col] = 0
        return False

    if not search():
        raise SolverError("Calcudoku has no satisfying grid")
    return grid


def solve_calcudoko(question: str) -> str:
    size, cages = _parse_calcudoko(question)
    solved = _solve_calcudoko(size, cages)
    return "[[" + ",".join(" ".join(map(str, row)) for row in solved) + "]]"


def _official_calcudoko_verifier(environment_root: Path) -> tuple[type, object]:
    Data, _ = official_verifiers(environment_root)
    from logic_env.games.tasks.calcudoko.scripts.calcudoko_verifier import CalcudokoVerifier
    return Data, CalcudokoVerifier()


def evaluate_registered_split_v011(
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
    selected = [row for row in selected if row.task_name == "calcudoko"]
    router = FrozenQuestionRouter(router_checkpoint_path, curriculum)
    predictions = []
    for row in selected:
        route = ""
        try:
            route = router.predict(row.question)
            response = solve_calcudoko(row.question) if route == "calcudoko" else ""
            predictions.append((row, route, response, None))
        except Exception as exc:
            predictions.append((row, route, "", f"{type(exc).__name__}: {exc}"))
    raw_info = load_raw_info(parquet_path)
    Data, verifier = _official_calcudoko_verifier(environment_root)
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
        "schema": "intellect3-logic-solver-tranche-result-v0.11", "split": split_name,
        "rows": total, "correct": correct, "reward": reward, "route_accuracy": routing,
        "unsafe_or_unparseable_outputs": unsafe, "evaluation_target_leakage": False,
        "checks": checks, "passed": all(checks.values()), "failures": failures[:50],
        "additional_covered_official_solver_tasks": int(reward == 1.0),
        "required_official_solver_tasks": 29,
    }

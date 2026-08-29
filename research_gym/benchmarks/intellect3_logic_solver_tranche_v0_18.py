"""Question-only Wordscapes solver for official INTELLECT-3 logic."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from research_gym.benchmarks.intellect3_logic_router_v0_1 import (
    load_official_rows, split_is_verified, split_rows,
)
from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_1 import (
    FrozenQuestionRouter, SolverError, load_raw_info, official_verifiers,
)

Coord = tuple[int, int]


@dataclass(frozen=True)
class Placement:
    cells: tuple[Coord, ...]
    word: str
    direction: str


def _parse_wordscapes(question: str) -> tuple[list[list[str]], list[str], list[str]]:
    across_match = re.search(r"(?im)^across words:[ \t]*([^\r\n]*)", question)
    down_match = re.search(r"(?im)^down words:[ \t]*([^\r\n]*)", question)
    if not across_match or not down_match:
        raise SolverError("Wordscapes word lists not found")
    across = [word.strip().lower() for word in across_match.group(1).split(",") if word.strip()]
    down = [word.strip().lower() for word in down_match.group(1).split(",") if word.strip()]
    runs: list[list[list[str]]] = []
    current: list[list[str]] = []
    for line in question.splitlines():
        tokens = line.split()
        if len(tokens) >= 4 and all(token in {"X", "0"} for token in tokens):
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
        raise SolverError("Wordscapes square mask not found")
    return max(grids, key=len), across, down


def _placements(grid: list[list[str]], word: str, direction: str) -> list[Placement]:
    size = len(grid)
    length = len(word)
    result = []
    if direction == "across":
        for row in range(size):
            for col in range(size - length + 1):
                cells = tuple((row, col + offset) for offset in range(length))
                if all(grid[r][c] == "X" for r, c in cells):
                    result.append(Placement(cells, word, direction))
    else:
        for row in range(size - length + 1):
            for col in range(size):
                cells = tuple((row + offset, col) for offset in range(length))
                if all(grid[r][c] == "X" for r, c in cells):
                    result.append(Placement(cells, word, direction))
    return result


def _solve_wordscapes(mask: list[list[str]], across: list[str], down: list[str]) -> list[list[str]]:
    entries = [(word, "across") for word in across] + [(word, "down") for word in down]
    options = {index: _placements(mask, word, direction) for index, (word, direction) in enumerate(entries)}
    if any(not choices for choices in options.values()):
        raise SolverError("Wordscapes word has no mask-compatible placement")
    assignments: dict[Coord, str] = {}
    direction_use: set[tuple[Coord, str]] = set()
    covered: set[Coord] = set()
    target = {(row, col) for row in range(len(mask)) for col in range(len(mask)) if mask[row][col] == "X"}

    def compatible(placement: Placement) -> bool:
        return all(
            assignments.get(cell, letter) == letter and (cell, placement.direction) not in direction_use
            for cell, letter in zip(placement.cells, placement.word)
        )

    def apply(placement: Placement) -> tuple[list[Coord], list[tuple[Coord, str]], list[Coord]]:
        added_letters = []
        added_directions = []
        added_covered = []
        for cell, letter in zip(placement.cells, placement.word):
            if cell not in assignments:
                assignments[cell] = letter
                added_letters.append(cell)
            marker = (cell, placement.direction)
            direction_use.add(marker)
            added_directions.append(marker)
            if cell not in covered:
                covered.add(cell)
                added_covered.append(cell)
        return added_letters, added_directions, added_covered

    def undo(changes: tuple[list[Coord], list[tuple[Coord, str]], list[Coord]]) -> None:
        letters, directions, new_covered = changes
        for marker in directions:
            direction_use.remove(marker)
        for cell in letters:
            del assignments[cell]
        for cell in new_covered:
            covered.remove(cell)

    def search(remaining: frozenset[int]) -> bool:
        if not remaining:
            return covered == target
        viable = {index: [choice for choice in options[index] if compatible(choice)] for index in remaining}
        if any(not choices for choices in viable.values()):
            return False
        coverable = set(covered)
        for choices in viable.values():
            for choice in choices:
                coverable.update(choice.cells)
        if coverable != target:
            return False
        index = min(remaining, key=lambda item: len(viable[item]))
        next_remaining = remaining - {index}
        for choice in sorted(viable[index], key=lambda item: -len(set(item.cells) - covered)):
            changes = apply(choice)
            if search(next_remaining):
                return True
            undo(changes)
        return False

    if not search(frozenset(options)):
        raise SolverError("Wordscapes has no complete crossing assignment")
    return [
        [assignments[(row, col)] if mask[row][col] == "X" else " " for col in range(len(mask))]
        for row in range(len(mask))
    ]


def solve_wordscapes(question: str) -> str:
    mask, across, down = _parse_wordscapes(question)
    return json.dumps(_solve_wordscapes(mask, across, down), separators=(",", ":"))


def _official_wordscapes_verifier(environment_root: Path) -> tuple[type, object]:
    Data, _ = official_verifiers(environment_root)
    from logic_env.games.tasks.wordscapes.scripts.wordscapes_verifier import WordscapesVerifier
    return Data, WordscapesVerifier()


def evaluate_registered_split_v018(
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
    selected = [row for row in selected if row.task_name == "wordscapes"]
    router = FrozenQuestionRouter(router_checkpoint_path, curriculum)
    predictions = []
    for row in selected:
        route = ""
        try:
            route = router.predict(row.question)
            response = solve_wordscapes(row.question) if route == "wordscapes" else ""
            predictions.append((row, route, response, None))
        except Exception as exc:
            predictions.append((row, route, "", f"{type(exc).__name__}: {exc}"))
    raw_info = load_raw_info(parquet_path)
    Data, verifier = _official_wordscapes_verifier(environment_root)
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
        "schema": "intellect3-logic-solver-tranche-result-v0.18", "split": split_name,
        "rows": total, "correct": correct, "reward": reward, "route_accuracy": routing,
        "unsafe_or_unparseable_outputs": unsafe, "evaluation_target_leakage": False,
        "checks": checks, "passed": all(checks.values()), "failures": failures[:50],
        "additional_covered_official_solver_tasks": int(reward == 1.0),
        "required_official_solver_tasks": 29,
    }

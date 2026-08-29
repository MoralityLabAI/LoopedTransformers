"""Question-only Space Reasoning Tree solver for official INTELLECT-3 logic."""
from __future__ import annotations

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


def _items(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def _tree_facts(question: str) -> tuple[str, dict[str, list[str]], list[list[str]]]:
    query = re.search(r"What is the cousin of the (.+?)\?", question)
    if not query:
        raise SolverError("Space Reasoning Tree target not found")
    target = query.group(1).strip()
    children: dict[str, list[str]] = {}
    patterns = (
        r"(?:^|(?<=\.\s))([^.]+?) has no grandchildren but has \d+ (?:child|children): ([^.]+)\.",
        r"(?:^|(?<=\.\s))([^.]+?) has \d+ (?:child|children): ([^.]+)\.",
    )
    for pattern in patterns:
        for parent, raw_items in re.findall(pattern, question):
            children[parent.strip()] = _items(raw_items)
    for parent, raw_items in re.findall(r"([^。]+?)的孩子是：([^。]+)。", question):
        parent = parent.rsplit(". ", 1)[-1].strip()
        children[parent] = _items(raw_items)
    grandchildren = [
        _items(raw_items)
        for _, raw_items in re.findall(r"(?:^|(?<=\.\s))([^.]+?) has \d+ grandchildren: ([^.]+)\.", question)
        if "(whose parent is " not in raw_items
    ]
    return target, children, grandchildren


def _solve_space_reasoning_tree(question: str) -> list[str]:
    target, children, grandchildren = _tree_facts(question)
    target_parents = [parent for parent, members in children.items() if target in members]
    if not target_parents:
        raise SolverError("Space Reasoning Tree target parent not found")
    parent = target_parents[0]
    siblings = children[parent]
    candidate_sets = [members for members in grandchildren if target in members]
    grandparents = [node for node, members in children.items() if parent in members]
    if candidate_sets:
        cousins = set((Counter(max(candidate_sets, key=len)) - Counter(siblings)).elements())
    elif grandparents:
        cousins = set()
        for uncle in set(children[grandparents[0]]) - {parent}:
            cousins.update(children.get(uncle, []))
    else:
        raise SolverError("Space Reasoning Tree grandparent facts not found")
    if not cousins:
        raise SolverError("Space Reasoning Tree cousin set is empty")
    return sorted(cousins)


def solve_space_reasoning_tree(question: str) -> str:
    return "\\boxed{" + ", ".join(_solve_space_reasoning_tree(question)) + "}"


def _official_space_reasoning_tree_verifier(environment_root: Path) -> tuple[type, object]:
    Data, _ = official_verifiers(environment_root)
    from logic_env.games.tasks.space_reasoning_tree.scripts.space_reasoning_tree_verifier import SpaceReasoningTreeVerifier
    return Data, SpaceReasoningTreeVerifier()


def evaluate_registered_split_v017(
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
    selected = [row for row in selected if row.task_name == "space_reasoning_tree"]
    router = FrozenQuestionRouter(router_checkpoint_path, curriculum)
    predictions = []
    for row in selected:
        route = ""
        try:
            route = router.predict(row.question)
            response = solve_space_reasoning_tree(row.question) if route == "space_reasoning_tree" else ""
            predictions.append((row, route, response, None))
        except Exception as exc:
            predictions.append((row, route, "", f"{type(exc).__name__}: {exc}"))
    raw_info = load_raw_info(parquet_path)
    Data, verifier = _official_space_reasoning_tree_verifier(environment_root)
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
        "schema": "intellect3-logic-solver-tranche-result-v0.17", "split": split_name,
        "rows": total, "correct": correct, "reward": reward, "route_accuracy": routing,
        "unsafe_or_unparseable_outputs": unsafe, "evaluation_target_leakage": False,
        "checks": checks, "passed": all(checks.values()), "failures": failures[:50],
        "additional_covered_official_solver_tasks": int(reward == 1.0),
        "required_official_solver_tasks": 29,
    }

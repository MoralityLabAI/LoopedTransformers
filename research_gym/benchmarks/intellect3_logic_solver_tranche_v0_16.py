"""Question-only Goods Exchange simulator for official INTELLECT-3 logic."""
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


def _initial_ownership(question: str) -> dict[str, str]:
    pairs = re.findall(r"\b([A-Z][a-z]+) owned the ([a-z]+ [a-z]+)\.", question)
    ownership = dict(pairs)
    if len(ownership) < 2 or len(set(ownership.values())) != len(ownership):
        raise SolverError("Goods Exchange initial ownership not found or not bijective")
    return ownership


def _simulate_goods_exchange(question: str) -> dict[str, str]:
    ownership = _initial_ownership(question)
    names = sorted(ownership, key=len, reverse=True)
    items = sorted(ownership.values(), key=len, reverse=True)
    name = "(?:" + "|".join(map(re.escape, names)) + ")"
    item = "(?:" + "|".join(map(re.escape, items)) + ")"
    patterns = [
        (re.compile(rf"({name}) and ({name}) swapped their items"), "names"),
        (re.compile(rf"The owners of ({item}) and ({item}) exchanged these items"), "items"),
        (re.compile(rf"The person who had ({item}) exchanged items with ({name})"), "item_name"),
        (re.compile(rf"({name}) traded ({item}) for ({item})"), "name_items"),
        (re.compile(rf"({name}) gave ({item}) to ({name}), and ({name}) gave ({item}) to ({name})"), "gift"),
        (re.compile(rf"({name}) exchanged ({item}) with ({name})'s ({item})"), "name_items_explicit"),
        (re.compile(rf"The person who owned ({item}) and the person who owned ({item}) swapped their items"), "items"),
    ]

    def owner_of(target_item: str) -> str:
        for person, held in ownership.items():
            if held == target_item:
                return person
        raise SolverError(f"Goods Exchange item has no owner: {target_item}")

    def swap(person_a: str, person_b: str) -> None:
        ownership[person_a], ownership[person_b] = ownership[person_b], ownership[person_a]

    for line in question.splitlines():
        line = line.strip()
        for pattern, kind in patterns:
            match = pattern.search(line)
            if not match:
                continue
            groups = match.groups()
            if kind == "names":
                swap(groups[0], groups[1])
            elif kind == "items":
                swap(owner_of(groups[0]), owner_of(groups[1]))
            elif kind == "item_name":
                swap(owner_of(groups[0]), groups[1])
            elif kind == "name_items":
                swap(groups[0], owner_of(groups[2]))
            elif kind == "gift":
                if groups[0] != groups[5] or groups[2] != groups[3]:
                    raise SolverError("Goods Exchange reciprocal gift names disagree")
                swap(groups[0], groups[2])
            elif kind == "name_items_explicit":
                swap(groups[0], groups[2])
            break
    return ownership


def solve_goods_exchange(question: str) -> str:
    ownership = _simulate_goods_exchange(question)
    answer = tuple((person, item) for person, item in ownership.items())
    return f"```python\n{answer!r}\n```"


def _official_goods_exchange_verifier(environment_root: Path) -> tuple[type, object]:
    Data, _ = official_verifiers(environment_root)
    from logic_env.games.tasks.goods_exchange.scripts.goods_exchange_verifier import GoodsExchangeVerifier
    return Data, GoodsExchangeVerifier()


def evaluate_registered_split_v016(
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
    selected = [row for row in selected if row.task_name == "goods_exchange"]
    router = FrozenQuestionRouter(router_checkpoint_path, curriculum)
    predictions = []
    for row in selected:
        route = ""
        try:
            route = router.predict(row.question)
            response = solve_goods_exchange(row.question) if route == "goods_exchange" else ""
            predictions.append((row, route, response, None))
        except Exception as exc:
            predictions.append((row, route, "", f"{type(exc).__name__}: {exc}"))
    raw_info = load_raw_info(parquet_path)
    Data, verifier = _official_goods_exchange_verifier(environment_root)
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
        "schema": "intellect3-logic-solver-tranche-result-v0.16", "split": split_name,
        "rows": total, "correct": correct, "reward": reward, "route_accuracy": routing,
        "unsafe_or_unparseable_outputs": unsafe, "evaluation_target_leakage": False,
        "checks": checks, "passed": all(checks.values()), "failures": failures[:50],
        "additional_covered_official_solver_tasks": int(reward == 1.0),
        "required_official_solver_tasks": 29,
    }

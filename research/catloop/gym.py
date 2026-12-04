"""Bounded mathematical rewrite tasks with environment-owned exact verification.

The public fixture partitions differ in expression-context depth. Their scores
are development diagnostics. Every record retains its proposed action and the
verifier result, including deliberate negative controls. No response is executed.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

SCHEMA = "catloop.trajectory.v1"
RULES = ("add_zero_right", "transpose_involution", "compose_identity_right")
FAMILIES = (*RULES, "tied_parameter_sum", "schedule_segment")
LEAN_RULES = {
    "add_zero_right": "Catloop.matrix_add_zero_right",
    "transpose_involution": "Catloop.transpose_twice",
    "compose_identity_right": "Catloop.matrix_identity_right",
}
SPLIT_DEPTHS = {"train": (0, 1), "dev": (2, 3), "test": (4, 5)}
MAX_TASKS = 1000
MAX_BYTES = 65536


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def source_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def segment_slots(loops: int, interval: int) -> int:
    """Abstract retained-boundary + segment-state slots, with two work slots.

    This is a declared integer cost model. It is separate from allocator RSS,
    primitive workspace, parameters, and the executable checkpoint benchmark.
    """
    return (loops + interval - 1) // interval + interval + 2


def _var(name: str, rows: int, cols: int) -> dict[str, Any]:
    return {"op": "var", "name": name, "shape": [rows, cols]}


def make_task(split: str, index: int) -> dict[str, Any]:
    if split not in SPLIT_DEPTHS or type(index) is not int or not 0 <= index < MAX_TASKS:
        raise ValueError("unsupported fixture split/index")
    family = FAMILIES[index % len(FAMILIES)]
    depth = SPLIT_DEPTHS[split][(index // len(FAMILIES)) % 2]
    rows, cols = 2 + (index // 10) % 3, 2 + (index // 30) % 3
    task: dict[str, Any] = {
        "schema": "catloop.task.v1", "split": split, "index": index,
        "family": family, "context_depth": depth,
        "root_id": f"catloop:{split}:{family}:d{depth}:{index:04d}",
        "evidence_class": "public_synthetic_development_fixture",
    }
    if family in RULES:
        x = _var("x", rows, cols)
        if family == "add_zero_right":
            expr = {"op": "add", "args": [x, {"op": "zero", "shape": [rows, cols]}]}
        elif family == "transpose_involution":
            expr = {"op": "transpose", "args": [{"op": "transpose", "args": [x]}]}
        else:
            expr = {"op": "matmul", "args": [x, {"op": "identity", "size": cols}]}
        names = ["x"]
        for level in range(depth):
            name = f"context{level}"
            names.append(name)
            expr = {"op": "add", "args": [expr, _var(name, rows, cols)]}
        task["expression"] = expr
        task["values"] = {
            name: [[((index + 3 * r - 5 * c + j) % 11) - 5 for c in range(cols)] for r in range(rows)]
            for j, name in enumerate(names)
        }
        task["objective"] = "Apply one shape-preserving allowed rewrite and reduce AST nodes."
    elif family == "tied_parameter_sum":
        task["contributions"] = [
            [((index + visit * 3 + k * 2) % 17) - 8 for k in range(cols)]
            for visit in range(3 + 2 * depth)
        ]
        task["objective"] = "Return the exact sum of every visit's parameter cotangent."
    else:
        loops = 8 + index % 7 + 4 * depth
        optimum = min(segment_slots(loops, k) for k in range(1, loops + 1))
        task.update(loops=loops, budget_slots=optimum + index % 3,
                    objective="Minimize abstract peak slots, breaking ties by smallest interval.",
                    slot_model="ceil(loops / interval) + interval + 2")
    task["task_sha256"] = digest(task)
    return task


def make_tasks(split: str, count: int = 30) -> list[dict[str, Any]]:
    if type(count) is not int or not 1 <= count <= MAX_TASKS:
        raise ValueError("count must be between 1 and 1000")
    return [make_task(split, i) for i in range(count)]


def shape(expr: dict[str, Any]) -> tuple[int, int]:
    op = expr["op"]
    if op in {"var", "zero"}:
        return tuple(expr["shape"])
    if op == "identity":
        return expr["size"], expr["size"]
    args = expr["args"]
    if op == "transpose":
        a, b = shape(args[0])
        return b, a
    left, right = shape(args[0]), shape(args[1])
    if op == "add" and left == right:
        return left
    if op == "matmul" and left[1] == right[0]:
        return left[0], right[1]
    raise ValueError("ill-typed expression")


def evaluate_exact(expr: dict[str, Any], values: dict[str, Any]) -> list[list[int]]:
    op = expr["op"]
    r, c = shape(expr)
    if op == "var":
        return values[expr["name"]]
    if op == "zero":
        return [[0] * c for _ in range(r)]
    if op == "identity":
        return [[int(i == j) for j in range(c)] for i in range(r)]
    args = [evaluate_exact(a, values) for a in expr["args"]]
    if op == "transpose":
        return [list(row) for row in zip(*args[0])]
    a, b = args
    if op == "add":
        return [[a[i][j] + b[i][j] for j in range(c)] for i in range(r)]
    return [[sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(c)] for i in range(r)]


def _nodes(expr: dict[str, Any]) -> int:
    return 1 + sum(_nodes(a) for a in expr.get("args", []))


def rewrite(expr: dict[str, Any], rule: str, path: list[int]) -> dict[str, Any]:
    if rule not in RULES or len(path) > 8 or any(type(p) is not int or p not in (0, 1) for p in path):
        raise ValueError("rule/path outside grammar")
    result = copy.deepcopy(expr)
    target = result
    for index in path:
        args = target.get("args", [])
        if index >= len(args):
            raise ValueError("path does not select an expression")
        target = args[index]
    args = target.get("args", [])
    replacement = None
    if rule == "add_zero_right" and target["op"] == "add" and args[1]["op"] == "zero":
        if shape(args[0]) == shape(args[1]):
            replacement = args[0]
    elif rule == "transpose_involution" and target["op"] == "transpose":
        if args[0]["op"] == "transpose":
            replacement = args[0]["args"][0]
    elif (rule == "compose_identity_right" and target["op"] == "matmul"
          and args[1]["op"] == "identity" and shape(args[0])[1] == args[1]["size"]):
        replacement = args[0]
    if replacement is None:
        raise ValueError("rule precondition failed")
    replacement = copy.deepcopy(replacement)
    target.clear()
    target.update(replacement)
    if shape(result) != shape(expr):
        raise ValueError("rewrite changed shape")
    return result


def oracle(task: dict[str, Any]) -> dict[str, Any]:
    """Explicit structural ceiling. Its records are labelled oracle, never model."""
    family = task["family"]
    if family in RULES:
        return {"kind": "rewrite", "rule": family, "path": [0] * task["context_depth"]}
    if family == "tied_parameter_sum":
        return {"kind": "accumulate", "gradient": [sum(col) for col in zip(*task["contributions"])]}
    k = min(range(1, task["loops"] + 1), key=lambda i: (segment_slots(task["loops"], i), i))
    return {"kind": "schedule", "interval": k}


def verify(task: dict[str, Any], proposal: Any) -> dict[str, Any]:
    """Replay exact fixture custody, symbolic preconditions, and independent values."""
    failure = {"passed": False, "evidence_class": "rejected", "reward": 0.0}
    try:
        if len(canonical(task).encode()) > MAX_BYTES or len(canonical(proposal).encode()) > 8192:
            raise ValueError("payload bound")
        if task != make_task(task["split"], task["index"]):
            raise ValueError("fixture custody/hash mismatch")
        if not isinstance(proposal, dict):
            raise TypeError("proposal must be an object")
        family = task["family"]
        if family in RULES:
            if set(proposal) != {"kind", "rule", "path"} or proposal["kind"] != "rewrite":
                raise ValueError("rewrite proposal schema")
            if not isinstance(proposal["path"], list):
                raise ValueError("path must be a list")
            before = task["expression"]
            after = rewrite(before, proposal["rule"], proposal["path"])
            if evaluate_exact(before, task["values"]) != evaluate_exact(after, task["values"]):
                raise ValueError("exact value mismatch")
            saved = _nodes(before) - _nodes(after)
            if saved <= 0:
                raise ValueError("objective failed")
            return {"passed": True, "reason": "typed_symbolic_rule_and_integer_replay",
                    "evidence_class": "exact_rule_instance", "rule": proposal["rule"],
                    "symbolic_law": {"lean_declaration": LEAN_RULES[proposal["rule"]],
                                     "scope": "exact integer matrices; Python checker verified separately"},
                    "before_nodes": _nodes(before), "after_nodes": _nodes(after),
                    "output_sha256": digest(evaluate_exact(after, task["values"])), "reward": float(saved)}
        expected = oracle(task)
        if set(proposal) != set(expected) or proposal.get("kind") != expected["kind"]:
            raise ValueError("proposal schema")
        if family == "tied_parameter_sum":
            if not isinstance(proposal["gradient"], list) or any(type(x) is not int for x in proposal["gradient"]):
                raise ValueError("gradient must contain exact integers")
            if proposal != expected:
                raise ValueError("visit contributions were omitted or mis-summed")
            return {"passed": True, "reason": "all_visit_integer_sum", "evidence_class": "exact_finite_instance",
                    "visits": len(task["contributions"]), "reward": 1.0}
        k = proposal["interval"]
        if type(k) is not int or not 1 <= k <= task["loops"]:
            raise ValueError("interval outside finite domain")
        slots = segment_slots(task["loops"], k)
        if slots > task["budget_slots"] or proposal != expected:
            raise ValueError("budget or finite optimum failed")
        return {"passed": True, "reason": "enumerated_integer_cost_model", "evidence_class": "exact_finite_instance",
                "peak_slots": slots, "enumerated_intervals": task["loops"], "reward": 1.0}
    except (KeyError, TypeError, IndexError, ValueError, OverflowError, RecursionError) as exc:
        return {**failure, "reason": str(exc)[:200]}


def make_record(task: dict[str, Any], proposal: Any, *, origin: str, attempt: int = 0) -> dict[str, Any]:
    record = {"schema": SCHEMA, "episode_id": f"{task['root_id']}:{attempt}",
              "root_id": task["root_id"], "split": task["split"], "family": task["family"],
              "origin": origin, "task": task, "proposal": proposal, "verification": verify(task, proposal),
              "verifier_source_sha256": source_sha256(), "training_ready": False}
    record["record_sha256"] = digest(record)
    return record


def run_offline(count_per_split: int = 30) -> dict[str, Any]:
    records = []
    for split in SPLIT_DEPTHS:
        for task in make_tasks(split, count_per_split):
            records.append(make_record(task, {"kind": "unsupported", "claimed_passed": True},
                                       origin="negative_control", attempt=0))
            records.append(make_record(task, oracle(task), origin="structural_oracle", attempt=1))
    passed = [r for r in records if r["verification"]["passed"]]
    return {"records": records, "summary": {
        "schema": "catloop.gym.receipt.v1", "evidence_class": "public_synthetic_development_fixture",
        "records": len(records), "accepted": len(passed), "rejected": len(records) - len(passed),
        "fixture_roots": len({r["root_id"] for r in records}), "independent_sampling_units": None,
        "sampling_scope": "fixed deterministic templates", "shared_family_count": len(FAMILIES),
        "wrapper_depth_disjoint": True,
        "counts_by_split": dict(Counter(r["split"] for r in passed)),
        "split_depths": SPLIT_DEPTHS, "verifier_source_sha256": source_sha256(),
        "all_records_sha256": digest(records), "model_calls": 0, "training_ready": False,
    }}


def write_run(out: Path, result: dict[str, Any]) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=False)
    records = result["records"]
    (out / "trajectories.jsonl").write_text("".join(canonical(r) + "\n" for r in records), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(result["summary"], indent=2, sort_keys=True) + "\n")
    return result["summary"]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count-per-split", type=int, default=30)
    args = p.parse_args(argv)
    print(json.dumps(write_run(args.out, run_offline(args.count_per_split)), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

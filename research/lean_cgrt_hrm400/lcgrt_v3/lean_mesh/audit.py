"""Recompute run counts and validate receipts against saved sources without executing Lean."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from .context import SLICE
from .director import CASCADES
from .policy import size
from .search import accept, source_for
from .service import registry
from .train import sha


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def check_row(path, task, limits, row):
    record = read(path.with_suffix(".json"))
    summary = {k: v for k, v in record.items() if k not in {"steps", "queries", "certificates"}}
    check(row == summary and task.name == row["name"] and task.module == row["module"], "Row conflict")
    if "load_failure" in row:
        check(not row["accepted"] and row["kernel_calls"] == 0, "Invalid load failure")
        return Counter(load_failures=1)
    steps = record["steps"]
    queries = record["queries"]
    certs = record["certificates"]
    check(len(steps) == row["kernel_calls"] <= limits["budget"], "Transition count or cap")
    check(len({(s["state"], s["tactic"]) for s in steps}) == len(steps), "Repeated attempt")
    check(all(len(s["path"]) < limits["max_depth"] for s in steps), "Depth exceeded")
    replies = [r for q in queries for r in q.get("worker_replies", [q])]
    check(len(replies) == row["mcp_calls"], "Retrieval count")
    for r in replies:
        check(size(r["packet"]) == r["evidence_bytes"] <= limits["byte_limit"], "Packet size")
    check(sum(r["evidence_bytes"] for r in replies) == row["evidence_bytes"], "Total evidence")
    usage = [q["usage"] for q in queries if "usage" in q]
    check(len(usage) == row.get("model_calls", 0), "Planner count")
    if row["mode"] in CASCADES:
        check(len(usage) <= 1, "Escalation cap")
    check(sum(u["total_tokens"] for u in usage) == row.get("model_tokens", 0), "Token count")
    check(
        [s["path"] + [s["tactic"]] for s in steps if s["status"] == "solved"] == [c["trace"] for c in certs],
        "Missing certification",
    )
    accepted = []
    for c in certs:
        source = source_for(task, c["trace"])
        valid = accept(SimpleNamespace(**c), source)
        check(valid == c["matched"], "Certificate mismatch")
        if valid:
            check(path.with_suffix(".lean").read_bytes() == source.encode(), "Altered Lean file")
            accepted.append(c["trace"])
    check(
        accepted == ([row["proof"]] if row["accepted"] else []) and bool(row["proof"]) == row["accepted"],
        "Proof mismatch",
    )
    return Counter(
        certifications=len(certs),
        cert_s=sum(c["elapsed_s"] for c in certs),
        planner_s=sum(q.get("model_s", 0) for q in queries),
        prompt_tokens=sum(u["prompt_tokens"] for u in usage),
        completion_tokens=sum(u["completion_tokens"] for u in usage),
    )


def collect(runs, custom=None):
    tasks = registry(custom)
    combined = {}
    totals = {}
    manifest = None
    controller = None
    for run in runs:
        plan = read(run / "plan.json")
        spec = (plan["tasks"], plan["limits"], plan["training"], read(run / "versions.json"))
        if manifest is None:
            manifest = spec
        check(spec == manifest, "Different tasks, limits, training data or Lean versions")
        if "director" in plan:
            controller = controller or plan["director"]
            check(controller == plan["director"], "Different controllers")
        expected = {t["key"] for t in plan["tasks"]}
        check(len(expected) == len(plan["tasks"]) and bool(expected), "Invalid task list")
        for item in plan["tasks"]:
            task = tasks[item["key"]]
            training = plan["training"]
            check(training["dataset_sha256"] == sha(SLICE), "Different source corpus")
            check(
                task.module not in training["worker_modules"] + training["controller_modules"],
                "Training overlap",
            )
            check(hashlib.sha256(task.prefix.encode()).hexdigest() == item["prefix_sha256"], "Prefix changed")
        todo = {(k, m) for k in expected for m in plan["modes"]}
        check(not todo.intersection(combined), "Overlapping runs")
        for row in read(run / "summary.json"):
            key, mode = row["task"], row["mode"]
            check((key, mode) in todo, "Unexpected or duplicate row")
            todo.remove((key, mode))
            counts = check_row(run / f"{key}-{mode}", tasks[key], plan["limits"], row)
            counts.update(
                {
                    k: row.get(k, 0)
                    for k in (
                        "kernel_calls",
                        "model_calls",
                        "model_tokens",
                        "mcp_calls",
                        "evidence_bytes",
                        "elapsed_s",
                    )
                }
            )
            counts.update(tasks=1, accepted=int(row["accepted"]))
            totals.setdefault(mode, Counter()).update(counts)
            combined[key, mode] = row
        check(not todo, "Missing results")
    return combined, totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--custom", type=Path)
    parser.add_argument("--contrast", nargs=2)
    opts = parser.parse_args()
    rows, totals = collect(opts.runs, opts.custom)
    if opts.contrast:
        a, b = opts.contrast
        check(a != b and a in totals and b in totals, "Expected two different policies in these runs")
        for key in sorted({key for key, _ in rows}):
            print(
                json.dumps(
                    {
                        "case_id": key,
                        "root_id": rows[key, a]["module"],
                        "candidate_correct": int(rows[key, a]["accepted"]),
                        "control_correct": int(rows[key, b]["accepted"]),
                    }
                )
            )
    else:
        print(json.dumps(totals, indent=2))

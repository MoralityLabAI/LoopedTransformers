"""Validate paired proof results, with failures retained, from the pre-run manifest."""

import argparse
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from lcgrt_v3.lean_mesh.audit import check, check_row, read
from lcgrt_v3.lean_mesh.search import accept, source_for
from lcgrt_v3.lean_mesh.train import sha

from . import analogy, transfer
from .curate import manifest
from .planner import parse_script, permitted
from .split import digest, problems
from .trial import LIMITS, MODES, SCOPE, freeze


def verify_transfer(folder, run, later=False):
    tasks, hashes = manifest(folder)
    plan = read(run / "plan.json")
    if later:
        earlier = {p.path: p for p in tasks.values()}
        tasks = problems(run / "inputs.json")
        check(list(tasks) == list(plan), "Missing later queries")
        for key, p in tasks.items():
            prior = earlier[p.path]
            check(p.line > prior.line and p.prefix.startswith(prior.prefix), "Incorrect source order")
            check(
                plan[key]
                == {
                    "module": p.module,
                    "line": p.line,
                    "prefix_sha256": digest(p.prefix),
                    "proposals": analogy.propose(p),
                },
                "Changed later statement or proposal",
            )
    else:
        check(not plan["fallback"] and plan["artifacts"] == hashes, "Different transfer protocol")
        check({k: digest(p.prefix) for k, p in tasks.items()} == plan["prefixes"], "Changed transfer inputs")
    rows = read(run / "summary.json")
    check([r["task"] for r in rows] == list(tasks), "Missing or duplicate transfer result")
    counts = Counter()
    for row in rows:
        key = row["task"]
        p = tasks[key]
        check(
            (later or row == read(run / (key + ".json")))
            and row["fallback"] is None
            and row["name"] == p.name,
            "Conflicting transfer data",
        )
        queue = analogy.propose(p)
        counts.update(tasks=1, proposed=int(bool(queue)), accepted=int(row["accepted"]))
        proof = []
        for cert in row["certificates"]:
            check(not proof and queue and queue.pop(0) == cert["candidate"], "Unreproducible sketch")
            script = cert["candidate"]["tactics"]
            source = source_for(p, script)
            valid = accept(SimpleNamespace(**cert), source)
            check(valid == cert["matched"], "Inconsistent certificate")
            counts.update(attempts=1)
            if valid:
                proof = script
                check((run / (key + ".lean")).read_bytes() == source.encode(), "Mismatched Lean source")
            elif later or plan.get("repair"):
                extra = transfer.close_equality(cert)
                if extra:
                    queue.insert(0, extra)
        check(proof or not queue, "Unreported attempts")
        check(row["proof"] == proof and row["accepted"] == bool(proof), "Inconsistent solved flag")
    return counts


def verify(folder, run):
    plan = read(run / "plan.json")
    tasks, hashes = manifest(folder)
    check(plan["artifacts"] == hashes and plan["limits"] == LIMITS, "Wrong hashes or limits")
    for filename, key in [
        ("geometry.jsonl", "index"),
        ("decision/worker.pt", "worker"),
        ("premises/ranking.pt", "ranking"),
    ]:
        check(sha(folder / filename) == hashes[key], "Incorrect trained artifact")
    check(plan["modes"] == list(MODES) and read(run / "scope.json") == SCOPE, "Changed policy or scope")
    check([item["key"] for item in plan["tasks"]] == list(tasks), "Missing task or order mismatch")
    rows = read(run / "summary.json")
    index = {(r["task"], r["mode"]): r for r in rows}
    check(
        len(index) == len(rows) and set(index) == {(key, mode) for key in tasks for mode in MODES},
        "Unpaired results",
    )
    totals = {m: Counter() for m in MODES}
    pairs = []
    for item in plan["tasks"]:
        key = item["key"]
        p = tasks[key]
        check(
            digest(p.prefix) == item["prefix_sha256"]
            and item["module"] == p.module
            and item["name"] == p.name,
            "Different source statement",
        )
        roots = set()
        for m in MODES:
            row = index[key, m]
            stem = run / f"{key}-{m}"
            counts = check_row(stem, p, plan["limits"], row)
            counts.update(tasks=1, accepted=int(row["accepted"]))
            counts.update(
                {
                    field: row.get(field, 0)
                    for field in (
                        "kernel_calls",
                        "model_calls",
                        "model_tokens",
                        "evidence_bytes",
                        "elapsed_s",
                        "mcp_calls",
                    )
                }
            )
            if "load_failure" not in row:
                roots.add(row["root"])
                rec = read(stem.with_suffix(".json"))
                check(rec["model_calls"] <= LIMITS["model_limit"], "Model cap exceeded")
                for q in rec["queries"]:
                    if "packet" in q:
                        check(q["policy"] == m, "Incorrect expert")
                        check(
                            all(
                                e["source"].startswith("Mathlib.")
                                or (e["source"].startswith("line ") and 1 <= int(e["source"][5:]) < p.line)
                                for e in q["packet"]
                            ),
                            "Invalid premise source",
                        )
                    else:
                        check(q["script"] == parse_script(q["model_text"]), "Incorrect script")
                        check(
                            q["usage"]["completion_tokens"] <= plan["controller"]["completion_limit"],
                            "Completion cap",
                        )
                check(all(permitted(s["tactic"]) for s in rec["steps"]), "Unapproved tactic")
                check(
                    all(
                        c["trace"] == s["path"] + [s["tactic"]]
                        for c, s in zip(
                            rec["certificates"], [s for s in rec["steps"] if s["status"] == "solved"]
                        )
                    ),
                    "Incorrect proof trace",
                )
                counts.update({row["stop"]: 1})
                counts["changed"] += sum(
                    s["status"] == "ok" and s["next"] != s["state"] for s in rec["steps"]
                )
                counts["scripts"] += sum(bool(q.get("script")) for q in rec["queries"])
                counts["multistep"] += int(len(row["proof"]) > 1)
            totals[m].update(counts)
        check(len(roots) <= 1, "Mismatched Lean initial goal")
        pairs.append(
            {
                "case_id": key,
                "root_id": p.module,
                "candidate_correct": int(index[key, "hybrid"]["accepted"]),
                "control_correct": int(index[key, "lexical"]["accepted"]),
            }
        )
    return totals, pairs


def audit(folder, run):
    totals, pairs = verify(folder, run)
    freeze(run / "totals.json", totals)
    paired = run / "paired.jsonl"
    if paired.exists():
        check(
            [json.loads(s) for s in paired.read_text(encoding="utf8").splitlines()] == pairs, "Changed pairs"
        )
    else:
        with paired.open("x", encoding="utf8") as f:
            for item in pairs:
                print(json.dumps(item), file=f)
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("run", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--transfer", action="store_true")
    modes.add_argument("--later", action="store_true")
    args = parser.parse_args()
    if args.transfer or args.later:
        print(json.dumps(verify_transfer(args.folder, args.run, args.later), indent=2))
    else:
        audit(args.folder, args.run)

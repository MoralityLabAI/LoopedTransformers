"""Recompute every selector, replay prompts, and emit Lean checks for distinct requests."""

import json
import sys
from pathlib import Path

import torch

from lcgrt_v3.lean_profile.api import identity
from lcgrt_v3.lean_profile.tasks import parse

from .fit import KINDS, Rankers
from .lexicon import BASE, samples
from .proofs import reachable, statements, typed
from .routing import cards, interpret, rank, select, slots
from .trial import ARMS, prompt, protocol, questions


def emit(path, data):
    blob = data.encode()
    if path.exists():
        if path.read_bytes() != blob:
            raise ValueError(f"Inconsistent replay of {path.name}")
    else:
        path.write_bytes(blob)


def check_data():
    seen = set()
    corpus = {order: dict(samples(order)) for order in (False, True)}
    intent = (BASE / "intents.txt").read_text().splitlines()
    tasks = questions()
    if len(tasks) != 24 or len({t["id"] for t in tasks}) != len(tasks):
        raise ValueError("Unexpected task manifest")
    for t, line in zip(tasks, intent, strict=True):
        q = t["input"]
        labels = line.split()
        if any(s in corpus[k is None] for s, k in slots(q)):
            raise ValueError("Exact training match")
        if interpret(q, labels) != t["expected"] or str(t["expected"]) in seen:
            raise ValueError("Ambiguous task key")
        seen.add(str(t["expected"]))
        t["labels"] = labels
        t["truth"] = identity(*t["expected"])["equal"]
    if any(a["truth"] == b["truth"] for a, b in zip(tasks[::2], tasks[1::2], strict=True)):
        raise ValueError("Broken contrast")
    return tasks


def validate(records, tasks):
    p = protocol()
    order = [(t["id"], a) for i, t in enumerate(tasks) for a in ARMS[i % 3 :] + ARMS[: i % 3]]
    if [(r["id"], r["arm"]) for r in records] != order or any(r["protocol"] != p for r in records):
        raise ValueError("Wrong order, incomplete data or changed protocol")
    if len({r["model"] for r in records}) != 1:
        raise ValueError("Model changed")
    return {(r["id"], r["arm"]): r for r in records}


def outcome(pred, t):
    valid = pred is not None and len(pred) == 3
    truth = identity(*pred)["equal"] if valid else None
    return {
        "request": pred,
        "exact": pred == t["expected"],
        "valid": valid,
        "truth": truth,
        "same": truth == t["truth"],
    }


def one(t, byid, models, bindings):
    q = t["input"]
    predictions = {}
    ceilings = {}
    bindings.update(typed(q, t["labels"]))
    for name in ("nearest", *KINDS, "untyped"):
        rankings = rank(q, models, "double" if name == "untyped" else name, typed=name != "untyped")
        labels = [r[0] for r in rankings]
        try:
            pred = interpret(q, labels)
        except ValueError:
            if name != "untyped":
                raise
            pred = None
        if pred:
            bindings.update(typed(q, labels))
        predictions[name] = outcome(pred, t) | {"labels": labels}
    for name in ARMS:
        rec = byid[t["id"], name]
        pairs = cards(q, models, name) if name != "direct" else None
        if rec["pairs"] != pairs or rec["prompt"] != prompt(q, pairs):
            raise ValueError("Changed evidence or prompt")
        raw = rec["raw"]
        if pairs is None:
            predictions["direct"] = outcome(parse(raw), t)
        else:
            ceilings[name] = reachable(q, pairs, t["expected"])
            pred = select(q, pairs, raw)
            labels = None
            if pred:
                labels = [pair[int(i) - 1] for pair, i in zip(pairs, "".join(raw.split()), strict=True)]
                bindings.update(typed(q, labels))
            predictions["planner_" + name] = outcome(pred, t) | {"labels": labels}
    return t | {"runs": predictions, "reachable": ceilings}


def summarize(rows, records):
    report = {"n": len(rows), "protocol": protocol(), "startup": records[0]["startup"], "runs": {}}
    for name in rows[0]["runs"]:
        results = [t["runs"][name] for t in rows]
        stats = {k: sum(r[k] for r in results) for k in ("valid", "exact", "same")}
        stats["both"] = sum(
            a["exact"] and b["exact"] for a, b in zip(results[::2], results[1::2], strict=True)
        )
        if name == "direct" or name.startswith("planner_"):
            arm = name.removeprefix("planner_")
            selected = [r for r in records if r["arm"] == arm]
            for key in ("prompt_tokens", "completion_tokens"):
                stats[key] = sum(r["usage"][key] for r in selected)
            for key in ("seconds", "retrieval_seconds"):
                stats[key] = round(sum(r[key] for r in selected), 5)
        if name.startswith("planner_"):
            stats["reachable"] = sum(t["reachable"][arm] for t in rows)
        report["runs"][name] = stats
    agreed = [t for t in rows if t["runs"]["double"]["request"] == t["runs"]["planner_double"]["request"]]
    report["agreement"] = {"issued": len(agreed), "exact": sum(t["runs"]["double"]["exact"] for t in agreed)}
    return report


def audit(root):
    torch.set_num_threads(1)
    tasks = check_data()
    models = Rankers(root)
    records = [json.loads(line) for line in (root / "trial.jsonl").read_text(encoding="utf8").splitlines()]
    byid = validate(records, tasks)
    bindings = set()
    rows = [one(t, byid, models, bindings) for t in tasks]
    requests = []
    receipts = []
    for t in rows:
        runs = t["runs"]
        receipts.append(
            {
                "case_id": t["id"],
                "root_id": "topology",
                "candidate_correct": int(runs["planner_double"]["exact"]),
                "control_correct": int(runs["direct"]["exact"]),
            }
        )
        for q in [t["expected"], *(item["request"] for item in runs.values() if item["request"])]:
            if q not in requests:
                requests.append(q)
    report = summarize(rows, records)
    report["signed"] = len(requests)
    report["typed_sides"] = len(bindings)
    emit(root / "Readings.lean", statements(requests, sorted(bindings)))
    emit(root / "cases.jsonl", "".join(json.dumps(t) + "\n" for t in rows))
    emit(root / "paired.jsonl", "".join(json.dumps(t) + "\n" for t in receipts))
    emit(root / "report.json", json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    audit(Path(sys.argv[1]))

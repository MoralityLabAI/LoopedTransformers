"""Report explicit-mention retrieval separately from independently checked proof success."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from lcgrt_v3.lean_compose.evaluate import replay, validate
from lcgrt_v3.lean_guidance.split import digest, save
from lcgrt_v3.lean_mesh.search import source_for
from lcgrt_v3.lean_router.split import read

from .data import mentions, read_lines
from .model import MODES
from .plan import verify


def metric(labels, names):
    if not labels or len(names) > 3 or len(names) != len(set(names)):
        raise ValueError("Bad ranking")
    relevant = set(labels)
    hits = [int(n in relevant) for n in names]
    return {
        "first": int(bool(hits and hits[0])),
        "any3": int(any(hits)),
        "recall": sum(hits) / len(relevant),
        "complete": int(sum(hits) == len(relevant)),
    }


def scope(row, labels):
    if not labels:
        return {}
    seen = set(mentions(row, row["header"]))
    novel = [n for n in labels if n not in seen]
    sets = {"all": labels}
    if len(row["candidates"]) >= 4 and novel:
        sets["novel"] = novel
    return sets


def retrieval(folder):
    qs = read_lines(folder / "queries.jsonl")
    refs = read_lines(folder / "labels.jsonl")
    orders = read_lines(folder / "orders.jsonl")
    panels = defaultdict(list)
    if len(qs) != len({r["key"] for r in qs}):
        raise ValueError("Duplicate query")
    for row, ref, order in zip(qs, refs, orders, strict=True):
        names = {r["name"] for r in row["candidates"]}
        labels = ref["labels"]
        if (
            row["key"] != ref["key"]
            or row["key"] != order["key"]
            or len(set(labels)) != len(labels)
            or not set(labels) <= names
            or any(not set(ns) <= names for ns in order["orders"].values())
        ):
            raise ValueError("Bad query alignment")
        for k, gold in scope(row, labels).items():
            panels[k].append(
                {
                    "key": row["key"],
                    "module": row["module"],
                    "labels": gold,
                    "scores": {m: metric(gold, ns) for m, ns in order["orders"].items()},
                }
            )
    if set(panels) != {"all", "novel"}:
        raise ValueError("Empty evaluation")
    report = {"queries": len(qs), "modules": len({r["module"] for r in qs})}
    for key, panel in panels.items():
        stats = {}
        for policy in panel[0]["scores"]:
            by_module = defaultdict(list)
            for r in panel:
                by_module[r["module"]].append(r["scores"][policy]["first"])
            stats[policy] = {
                "top1": sum(r["scores"][policy]["first"] for r in panel),
                "top3": sum(r["scores"][policy]["any3"] for r in panel),
                "complete": sum(r["scores"][policy]["complete"] for r in panel),
                "mean_recall": mean(r["scores"][policy]["recall"] for r in panel),
                "module_top1": mean(mean(v) for v in by_module.values()),
            }
        report[key] = {
            "cases": len(panel),
            "modules": len({r["module"] for r in panel}),
            "mentions": sum(len(r["labels"]) for r in panel),
            "stats": stats,
        }
    return report, panels


def aggregate(panel):
    report = {}
    for mode in panel[0]["runs"]:
        results = [r["runs"][mode] for r in panel]
        report[mode] = {
            "solved": [
                sum(bool(s["winner"]) and len(s["attempts"]) <= k for s in results) for k in (1, 2, 3)
            ],
            "attempts": sum(len(s["attempts"]) for s in results),
            "recorded_ns": sum(a["ns"] for s in results for a in s["attempts"]),
        }
    return report


def proofs(folder, rows):
    trace = read_lines(folder / "trace.jsonl")
    panel = []
    files = {}
    for (p, runs, plans), rec in zip(rows, trace, strict=True):
        if rec.get("error"):
            from lcgrt_v3.lean_compose.batch import request

            if (
                rec.get("key") != request(p, plans)["key"]
                or rec["results"]
                or rec["reduced"] is not False
                or rec["lean"] != "4.33.1"
                or not rec["error"].startswith("error ")
            ):
                raise ValueError("Unverified context failure")
            results = []
            scores = {mode: {"attempts": [], "winner": None} for mode in runs}
        else:
            results = validate(p, plans, rec)
            ids = {x["sha256"]: x for x in results}
            scores = {k: replay(p, schedule, ids) for k, schedule in runs.items()}
            for plan, res in zip(plans, results, strict=True):
                if res["passed"]:
                    code = source_for(p, plan.proof)
                    files[p.key + "-" + digest(code)[:12]] = code
        panel.append(
            {
                "key": p.key,
                "name": p.name,
                "module": p.module,
                "error": rec["error"],
                "context_ns": rec["context_ns"],
                "programs": results,
                "runs": scores,
                "compositions": sum(item not in runs["mesh"] for item in runs["compose_mesh"]),
            }
        )
    report = {
        "cases": len(panel),
        "context_failures": sum(bool(r["error"]) for r in panel),
        "context_ns": sum(r["context_ns"] for r in panel),
        "scripts": sum(len(r["programs"]) for r in panel),
        "solvable": sum(any(p["passed"] for p in r["programs"]) for r in panel),
        "summary": aggregate(panel),
        "panel": panel,
    }
    n = len(read(folder / "dev.json"))
    report["frontier"] = aggregate(panel[:n])
    report["additional"] = aggregate(panel[n:]) if len(panel) > n else {}
    return report, files


def document(path, value, check):
    if check:
        if read(path) != json.loads(json.dumps(value)):
            raise ValueError("Different result " + path.name)
    else:
        save(path, value)


def run(root, folder, check=False):
    rows = verify(root, folder)
    scores, _ = retrieval(folder)
    document(folder / "retrieval.json", scores, check)
    report, files = proofs(folder, rows)
    document(folder / "proofs.json", report, check)
    dest = folder / "proofs"
    if check:
        if {f.stem: f.read_bytes() for f in dest.glob("*.lean")} != {k: s.encode() for k, s in files.items()}:
            raise ValueError("Changed proof")
        if files:
            from lcgrt_v3.lean_compose.evaluate import standalone

            standalone(folder, files)
    else:
        dest.mkdir()
        for name, code in files.items():
            (dest / (name + ".lean")).write_bytes(code.encode())
    print("novel", scores["novel"]["cases"], {m: scores["novel"]["stats"][m]["top1"] for m in MODES})
    print("proofs", report["cases"], report["context_failures"], report["solvable"], report["summary"])


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("folder", type=Path)
    a.add_argument("--check", action="store_true")
    run(**vars(a.parse_args()))

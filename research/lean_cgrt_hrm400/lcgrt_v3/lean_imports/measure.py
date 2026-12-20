"""Keep reference-name agreement and complete Lean proofs as distinct outcomes."""

import argparse
import json
from pathlib import Path

from lcgrt_v3.lean_compose.evaluate import replay, standalone, validate
from lcgrt_v3.lean_guidance.split import digest
from lcgrt_v3.lean_mesh.search import source_for
from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.lean_router.split import read
from lcgrt_v3.lean_transfer.assess import aggregate, document
from lcgrt_v3.lean_transfer.data import mentions, read_lines

from .director import alternatives
from .plan import check, run, validate_data
from .policy import MODES, curate, merge
from .service import models


def references(folder):
    check(folder)
    cases = []
    for r, rec, labels in zip(
        *(read_lines(folder / f"{stem}.jsonl") for stem in ("queries", "orders", "labels")), strict=True
    ):
        if r["key"] != rec["key"] or labels["key"] != r["key"]:
            raise ValueError("Different query order")
        choices = rec["orders"]
        candidates = {c["name"] for c in r["candidates"]}
        if any(len(set(seq)) != len(seq) or not set(seq) <= candidates for seq in choices.values()):
            raise ValueError("Invalid proposal")
        if choices["mesh"] != merge(choices) or not set(labels["labels"]) <= candidates:
            raise ValueError("Changed slate or label")
        seen = set(mentions(r, r["header"]))
        positives = set(labels["labels"])
        for section, truth, excluded in (("all", positives, set()), ("additional", positives - seen, seen)):
            if not truth:
                continue
            ranks = {}
            for name, seq in choices.items():
                projected = [s for s in seq if s not in excluded]
                ranks[name] = next((i for i, n in enumerate(projected, 1) if n in truth), None)
            cases.append(
                {
                    "key": r["key"],
                    "module": r["module"],
                    "section": section,
                    "rank": ranks,
                    "candidates": len(candidates),
                    "references": len(truth),
                }
            )
    summary = {}
    for tag in ("all", "additional"):
        sub = [x for x in cases if x["section"] == tag]
        summary[tag] = {
            "cases": len(sub),
            "modules": len({x["module"] for x in sub}),
            "unreachable": sum(x["rank"]["graph"] is None for x in sub),
            "counts": {
                k: [sum((x["rank"][k] or 10**6) <= limit for x in sub) for limit in (1, 2, 3)]
                for k in sub[0]["rank"]
            }
            if sub
            else {},
        }
    return {"summary": summary, "cases": cases}


def validate_director(folder):
    base = folder / "director"
    manifest = read(base / "freeze.json")
    files = ("config.json", "ballots.jsonl", "jobs.jsonl", "schedules.json")
    if manifest["files"] != {f: sha(base / f) for f in files} or read(base / "config.json")["input"] != sha(
        folder / "proof-freeze.json"
    ):
        raise ValueError("Changed controller data")


def receipts(folder, rerun):
    check(folder)
    validate_director(folder)
    cases = validate_data(folder)
    base = folder / "director"
    workers = models(folder) if rerun else None
    ranks = {x["key"]: x["orders"] for x in read_lines(folder / "orders.jsonl")}
    for p, packet, localjob, localplan, ballot, djob, dplan in zip(
        cases.values(),
        read_lines(folder / "packets.jsonl"),
        read_lines(folder / "jobs.jsonl"),
        read(folder / "schedules.json"),
        read_lines(base / "ballots.jsonl"),
        read_lines(base / "jobs.jsonl"),
        read(base / "schedules.json"),
        strict=True,
    ):
        if rerun and packet["evidence"] != curate(p, workers):
            raise ValueError("Mismatched MCP output")
        for mode in ("mesh", "graph", "trm"):
            hints = packet["evidence"][mode]["packet"]
            if not hints or hints[0]["source"] != "parent" or hints[0]["name"] != ranks[p.key][mode][0]:
                raise ValueError("Different ranking at readout")
        _, (request, index, _) = run(p, packet)
        if request != localjob or index != localplan:
            raise ValueError("Changed small worker plan")
        runs, (request, index, plans) = alternatives(p, packet, ballot)
        if request != djob or index != dplan:
            raise ValueError("Changed controller plan")
        yield p, runs, plans, djob, packet, ballot


def score_one(p, runs, plans, job, trace):
    if trace["error"]:
        if (
            trace["key"] != job["key"]
            or not trace["error"].startswith("error ")
            or trace["lean"] != "4.33.1"
            or trace["reduced"] is not False
            or trace["results"]
            or type(trace["context_ns"]) is not int
            or trace["context_ns"] < 0
        ):
            raise ValueError("Unverified context failure")
        scores = {name: {"winner": None, "attempts": []} for name in runs}
        return [], scores
    results = validate(p, plans, trace)
    table = {x["sha256"]: x for x in results}
    return results, {name: replay(p, seq, table) for name, seq in runs.items()}


def proofs(folder, verify=False, rerun=False):
    records = []
    files = {}
    for (p, runs, plans, job, packet, ballot), trace in zip(
        receipts(folder, rerun), read_lines(folder / "trace.jsonl"), strict=True
    ):
        results, scores = score_one(p, runs, plans, job, trace)
        for i, result in enumerate(results):
            if result["passed"]:
                code = source_for(p, plans[i].proof)
                files[p.key + "-" + digest(code)[:12]] = code
        records.append(
            {
                "key": p.key,
                "name": p.name,
                "module": p.module,
                "programs": results,
                "runs": scores,
                "error": trace["error"],
                "context_ns": trace["context_ns"],
                "mcp_all_s": packet["seconds"],
                "controller_s": ballot["seconds"],
                "controller_candidates": len(ballot["choices"]),
                "bytes": {m: reply["evidence_bytes"] for m, reply in packet["evidence"].items()},
            }
        )
    summary = aggregate(records)
    for m in MODES:
        summary[m]["evidence_bytes"] = sum(r["bytes"][m] for r in records)
    report = {
        "panel": records,
        "summary": summary,
        "cases": len(records),
        "loaded": sum(not r["error"] for r in records),
        "witnesses": len(files),
        "solved": sum(any(x["passed"] for x in r["programs"]) for r in records),
        "contexts_s": sum(r["context_ns"] for r in records) / 1e9,
        "controller_s": sum(r["controller_s"] for r in records),
        "scripts": sum(len(r["programs"]) for r in records),
    }
    out = folder / "proofs"
    if verify:
        if {f.stem: f.read_bytes() for f in out.glob("*.lean")} != {k: v.encode() for k, v in files.items()}:
            raise ValueError("Changed witnesses")
        if files:
            standalone(folder, files)
    else:
        out.mkdir(exist_ok=False)
        for k, text in files.items():
            (out / (k + ".lean")).write_bytes(text.encode())
    return report


def measure(folder, verify=False, rerun=False, rank_only=False):
    ref = references(folder)
    document(folder / "references.json", ref, verify or (folder / "references.json").exists())
    for tag, sub in ref["summary"].items():
        print(
            tag,
            sub["cases"],
            sub["modules"],
            sub["unreachable"],
            {k: v for k, v in sub["counts"].items() if "_" not in k},
        )
    if not rank_only:
        result = proofs(folder, verify, rerun)
        document(folder / "proofs.json", result, verify)
        print(json.dumps({k: v for k, v in result.items() if k != "panel"}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    for k in ("verify", "rerun", "rank-only"):
        ap.add_argument("--" + k, action="store_true")
    measure(**vars(ap.parse_args()))

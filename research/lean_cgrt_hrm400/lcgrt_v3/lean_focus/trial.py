"""Freeze, run and audit the local development study."""

import argparse
import asyncio
import json
from pathlib import Path
from time import perf_counter

from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.lean_router.actions import bind
from lcgrt_v3.lean_router.ledger import axiom_check
from lcgrt_v3.lean_router.split import read

from . import panel
from .kernel import DIR, Kernel, encode, source, write
from .retrieval import BUDGET as BYTES
from .retrieval import LIMIT, Expert, dependencies, registry
from .search import BUDGET, COMPARISONS, DEPTH, MODES, check_record, run
from .service import client


def specification(root):
    return {
        "tags": "development only, manually constructed statements after prior work",
        "panel": panel.panel(),
        "initial": sha(root / "focus/probe.json"),
        "inputs": dependencies(root),
        "programs": {
            name: sha(DIR / name)
            for name in (
                "Shapes.lean",
                "Server.lean",
                "panel.py",
                "kernel.py",
                "search.py",
                "retrieval.py",
                "service.py",
                "trial.py",
            )
        },
        "modes": list(MODES),
        "comparisons": [list(c) for c in COMPARISONS],
        "primary": "live versus fixed certified completion within budget",
        "sham": "replace any noninitial goal by the root seven positions ahead, wrapping at the end",
        "unit": "manually selected topic group with two examples, dependencies possible",
        "budget": {"actions": BUDGET, "depth": DEPTH, "names_per_query": LIMIT, "bytes_per_query": BYTES},
        "alpha": 0.05,
        "minimum_effect": 0.10,
        "sealed": False,
        "independence": False,
        "registration": "exploratory pre-run plan, no independent sham calibration",
        "resolution": "one success changes overall rate by 1/24, no confirmatory power claim",
        "policy": "root assumption check plus bounded applications, same Lean environment, rotated order, no cross-policy caching",
    }


def plan(root, verify=True):
    folder = root / "focus"
    spec = specification(root)
    if verify and spec != read(folder / "plan.json"):
        raise ValueError("Changed inputs")
    tasks = spec["panel"]
    probes = read(folder / "probe.json")
    for task, rec in zip(tasks, probes, strict=True):
        check_record(task, rec, ())
        if rec["status"] != "open":
            raise ValueError("Root probe failed")
    if not verify:
        write(folder / "plan.json", spec)
    print("plan", sha(folder / "plan.json"), flush=True)
    for i, task in enumerate(tasks):
        donor = (i + 7) % len(tasks)
        if tasks[donor]["family"] == task["family"]:
            raise ValueError("Same-family donor")
        offset = i % len(MODES)
        for mode in MODES[offset:] + MODES[:offset]:
            yield task, mode, probes[donor]["result"]["targets"][0]


async def trial(root):
    folder = root / "focus"
    frozen = list(plan(root, False))
    allowed = registry(root / "printable.jsonl")
    t = perf_counter()
    with (folder / "raw.jsonl").open("x", encoding="utf8", newline="\n") as f, Kernel() as kernel:
        print("lean", kernel.startup, flush=True)
        async with client(root) as fetch:
            ready = perf_counter() - t
            print("startup", ready, flush=True)
            for task, mode, donor in frozen:
                r = await run(task, mode, donor, kernel.attempt, fetch, allowed)
                print(encode(r), file=f, flush=True)
                print(
                    task["key"],
                    mode,
                    len(r["traces"]) - 1,
                    len(r["queries"]),
                    bool(r["witness"]),
                    round(r["seconds"], 2),
                    flush=True,
                )
    write(
        folder / "timing.json",
        {
            "startup": ready,
            "lean_s": kernel.startup,
            "total": perf_counter() - t,
            "lean": kernel.ready,
            "plan": sha(folder / "plan.json"),
            "raw": sha(folder / "raw.jsonl"),
        },
    )


async def verify_one(task, mode, donor, record, allowed, expert):
    steps = iter(record["traces"])
    replies = iter(record["queries"])

    def attempt(task, path):
        return next(steps)

    async def fetch(goal, algo):
        saved = next(replies)
        reply = saved["reply"]
        if expert and expert.context(goal, algo) != reply:
            raise ValueError("Changed worker order")
        return reply

    replay = await run(task, mode, donor, attempt, fetch, allowed)
    for a, b in zip(replay["queries"], record["queries"], strict=True):
        if b["seconds"] < 0:
            raise ValueError("Invalid MCP latency")
        a["seconds"] = b["seconds"]
    replay["seconds"] = record["seconds"]
    if (
        replay != record
        or record["seconds"] < 0
        or next(steps, None) is not None
        or next(replies, None) is not None
    ):
        raise ValueError("Inconsistent trace")
    if record["witness"]:
        return source(task, record["traces"][-1]["path"])


def summarize(rows):
    summary = {}
    for mode in MODES:
        items = [r for r in rows if r["mode"] == mode]
        queries = [q for r in items for q in r["queries"]]
        summary[mode] = {
            "solved": sum(bool(r["witness"]) for r in items),
            "by_budget": [
                sum(bool(r["witness"]) and len(r["traces"]) - 1 <= k for r in items)
                for k in (1, 4, 8, BUDGET)
            ],
            "actions": sum(len(r["traces"]) - 1 for r in items),
            "roots": len(items),
            "requests": len(queries),
            "bytes": sum(q["reply"]["bytes"] for q in queries),
            "seconds": sum(r["seconds"] for r in items),
            "mcp_s": sum(q["seconds"] for q in queries),
            "lean_s": sum(t["result"]["ns"] for r in items for t in r["traces"]) / 1e9,
            "closed": {r["key"]: r["traces"][-1]["path"] for r in items if r["witness"]},
        }
    return summary


def same(path, rows, verify):
    if verify:
        if read(path) != rows:
            raise ValueError("Changed " + path.name)
    else:
        write(path, rows)


async def score(root, verify=False, rerank=False):
    folder = root / "focus"
    timing = read(folder / "timing.json")
    if (
        timing["raw"] != sha(folder / "raw.jsonl")
        or timing["plan"] != sha(folder / "plan.json")
        or timing["lean"] != {"lean": "4.33.1"}
    ):
        raise ValueError("Changed experiment")
    allowed = registry(root / "printable.jsonl")
    expert = Expert(root) if rerank else None
    records = [json.loads(s) for s in (folder / "raw.jsonl").read_bytes().splitlines()]
    sources = {}
    jobs = []
    roots = {}
    for (t, m, d), rec in zip(plan(root), records, strict=True):
        src = await verify_one(t, m, d, rec, allowed, expert)
        first = rec["traces"][0]["result"]["targets"]
        if roots.setdefault(t["key"], first) != first:
            raise ValueError("Different root state")
        if src and rec["witness"] not in sources:
            sources[rec["witness"]] = src
            jobs.append(
                bind(
                    {"context": "", "attempts": [src.removeprefix("import Mathlib\n")], "reduced": None},
                    rec["witness"],
                )
            )
    dest = folder / "proofs"
    if not verify:
        dest.mkdir(exist_ok=False)
        for k, src in sources.items():
            (dest / (k + ".lean")).write_bytes(src.encode())
    if {p.stem: p.read_bytes() for p in dest.glob("*.lean")} != {k: v.encode() for k, v in sources.items()}:
        raise ValueError("Wrong source files")
    payload = "".join(encode(j) + "\n" for j in jobs).encode()
    if not verify:
        with (folder / "jobs.jsonl").open("xb") as f:
            f.write(payload)
    if (folder / "jobs.jsonl").read_bytes() != payload:
        raise ValueError("Changed recheck jobs")
    if verify:
        receipts = [json.loads(r) for r in (folder / "verified.jsonl").read_bytes().splitlines()]
        for j, r in zip(jobs, receipts, strict=True):
            if (
                j["key"] != r["key"]
                or r["error"]
                or r["reduced"] is not False
                or r["lean"] != "4.33.1"
                or len(r["results"]) != 1
                or r["context_ns"] < 0
                or r["results"][0][1] < 0
            ):
                raise ValueError("Invalid recheck")
            name = j["attempts"][0].split()[-1]
            if axiom_check(name, r["results"][0][0]) is None:
                raise ValueError("Invalid witness")
    result = summarize(records)
    same(folder / "summary.json", result, verify)
    for k, r in result.items():
        print(k, {a: b for a, b in r.items() if a != "closed"})
    print(len(sources), "unique programs")


def probe(root):
    with Kernel() as k:
        rows = [k.attempt(t, []) for t in panel.panel()]
    write(root / "focus/probe.json", rows)


def cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("mode", choices=["probe", "run", "score", "verify"])
    ap.add_argument("--rerank", action="store_true")
    args = ap.parse_args()
    if args.mode == "probe":
        probe(args.root)
    elif args.mode == "run":
        asyncio.run(trial(args.root))
    else:
        asyncio.run(score(args.root, args.mode == "verify", args.rerank))


if __name__ == "__main__":
    cli()

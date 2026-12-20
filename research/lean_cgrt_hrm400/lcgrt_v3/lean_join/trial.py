"""Predeclare policy comparisons, capture local MCP replies, plan once, then check in Lean."""

import argparse
import asyncio
from pathlib import Path
from time import perf_counter

from lcgrt_v3.lean_focus.kernel import Kernel, digest, encode, write
from lcgrt_v3.lean_mesh.director import local_model
from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.lean_router.split import read

from . import policy
from .learn import SCOPE, Controller, split
from .screen import attempt
from .service import BUDGET, check, client, registry, reply
from .snapshot import snapshot

DIR = Path(__file__).resolve().parent
PROGRAMS = (
    "policy.py",
    "trial.py",
    "index.py",
    "screen.py",
    "mine.py",
    "learn.py",
    "service.py",
    "snapshot.py",
)


def plan(root):
    out = root / "join"
    fit, dev = split(read(out / "panel.json"))
    if fit != read(out / "train.json") or len(dev) != 60:
        raise ValueError("Different split")
    info = read(out / "fit.json")
    if info["fit"] != [t["key"] for t in fit] or not set(info["used"]) <= set(info["fit"]):
        raise ValueError("Different fit")
    return {
        "inputs": {
            p: sha(root / p)
            for p in (
                *SCOPE,
                "join/fit.json",
                "join/train.json",
                "join/panel.json",
                "join/controller.pt",
                "join/pool.json",
            )
        },
        "code": {p: sha(DIR / p) for p in PROGRAMS},
        "readout": [t["key"] for t in dev],
        "policies": list(policy.ALL),
        "contrasts": [list(p) for p in policy.CONTRASTS],
        "primary": "mesh vs generic, Lean-checked completion with the same proposed pair list",
        "credit": "every method pays one call and the same elaboration time for each consumed script, even if identical",
        "dose": "one two-goal packet per task, at most four scripts per policy, one director call",
        "bytes_per_expert": BUDGET,
        "unit": "source module, one statement per module",
        "minimum_effect": 0.10,
        "alpha": 0.05,
        "resolution": "1/60",
        "exposure": "unsealed constructed development",
        "independence": False,
        "sham": "inference-time deterministic grid permutation, no independent calibration",
    }


def frozen(root):
    out = root / "join"
    if read(out / "plan.json") != plan(root):
        raise ValueError("Changed plan")
    return split(read(out / "panel.json"))[1]


def lines(path):
    return [__import__("json").loads(x) for x in path.read_bytes().splitlines()]


def append(f, row):
    f.write((encode(row) + "\n").encode())
    f.flush()


async def retrieve(root):
    tasks = frozen(root)
    out = root / "join"
    allow = registry(root)
    start = perf_counter()
    with (out / "packets.jsonl").open("xb") as dest:
        async with client(root) as ask:
            ready = perf_counter()
            for t in tasks:
                goals = t["goals"][1:]
                began = perf_counter()
                r = await ask(goals)
                duration = perf_counter() - began
                check(goals, r, allow)
                append(dest, {"key": t["key"], "response": r, "seconds": duration})
    write(out / "retrieval.json", {"startup": ready - start, "total": perf_counter() - start})
    print("retrieved", len(tasks))


def packets(root, recompute=False):
    tasks = frozen(root)
    allow = registry(root)
    engine = Controller(root) if recompute else None
    data = []
    for t, p in zip(tasks, lines(root / "join" / "packets.jsonl"), strict=True):
        if t["key"] != p["key"]:
            raise ValueError("Wrong task")
        goals = t["goals"][1:]
        plans = check(goals, p["response"], allow)
        if recompute and p["response"] != reply(engine, goals):
            raise ValueError("Changed ranking")
        data.append((t, plans))
    return data


def direct(root, server, gguf):
    data = packets(root)
    out = root / "join"
    spec = {
        "server": sha(server),
        "model": gguf.name,
        "model_hash": sha(gguf),
        "seed": 17,
        "temperature": 0,
        "limit": 112,
        "gpu_layers": 99,
    }
    start = perf_counter()
    with (out / "votes.jsonl").open("xb") as f, local_model(server, gguf, out / "local.log") as generate:
        ready = perf_counter()
        for i, (t, plans) in enumerate(data, 1):
            r = policy.decide(t, plans, generate)
            policy.choice(t, plans, r)
            append(f, r)
            if i % 10 == 0:
                print("voted", i)
    write(
        out / "controller.json", {"config": spec, "startup": ready - start, "total": perf_counter() - start}
    )


def search(t, plans, vote, submit):
    cache = {}
    scripts = {}

    def call(src):
        key = digest(src)
        if key not in cache:
            cache[key] = submit(src)
            scripts[key] = src
        return cache[key]

    shift = int(t["key"], 16) % len(policy.ALL)
    results = {}
    for m in policy.ALL[shift:] + policy.ALL[:shift]:
        results[m] = policy.run(t, plans, m, vote, call)
    return {"key": t["key"], "modes": results, "trials": cache}, scripts


def compile_panel(root):
    out = root / "join"
    records = packets(root)
    start = perf_counter()
    with Kernel() as k, (out / "traces.jsonl").open("xb") as f:
        for i, ((t, plans), vote) in enumerate(zip(records, lines(out / "votes.jsonl"), strict=True), 1):
            trial, _ = search(t, plans, vote, lambda src: attempt(k, src))
            append(f, trial)
            if i % 5 == 0:
                print("checked", i)
    write(out / "session.json", {"startup": k.startup, "total": perf_counter() - start})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("stage", choices=("freeze", "retrieve", "direct", "compile"))
    ap.add_argument("--server", type=Path)
    ap.add_argument("--gguf", type=Path)
    args = ap.parse_args()
    root = args.root
    if args.stage == "freeze":
        snapshot(root, 120, True)
        snapshot(root, 180)
        p = plan(root)
        write(root / "join" / "plan.json", p)
        print("frozen", digest(p))
    elif args.stage == "retrieve":
        asyncio.run(retrieve(root))
    elif args.stage == "direct":
        direct(root, args.server, args.gguf)
    else:
        compile_panel(root)


if __name__ == "__main__":
    main()

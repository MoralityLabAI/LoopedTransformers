"""Follow-up run with a global four-name ceiling. Also usable on one trusted statement."""

import argparse
import asyncio
import json
from pathlib import Path
from time import perf_counter

from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.lean_router.split import read

from .controller import load_task
from .kernel import Kernel, digest, encode, source, write
from .retrieval import registry
from .search import MODES
from .stream import BYTE_LIMIT, CAP, client, execute, select
from .trial import plan, same


async def run(root, out, custom=None, mode="shape"):
    if custom and mode == "donor":
        raise ValueError("Donor control is panel-only")
    if custom:
        inputs = [(load_task(custom), mode, None)]
    else:
        inputs = list(plan(root))
    out.mkdir(exist_ok=False, parents=True)
    allowed = registry(root / "printable.jsonl")
    started = perf_counter()
    with Kernel() as kernel, (out / "raw.jsonl").open("x", encoding="utf8", newline="\n") as f:
        async with client(root) as fetch:
            setup = perf_counter() - started
            print("startup", setup, flush=True)
            for t, m, d in inputs:
                row = await execute(t, m, d, kernel.attempt, fetch, allowed)
                print(encode(row), file=f, flush=True)
                if custom and row["winner"] is not None:
                    witness = kernel.attempt(t, row["winner"], False)
                    if witness["status"] != "solved":
                        raise ValueError("Proof certificate failed")
                    write(out / "certificate.json", witness)
                    (out / "proof.lean").write_bytes(source(t, row["winner"]).encode())
                if custom or m == "shape":
                    print(t["key"], m, row["winner"], flush=True)
    write(
        out / "run.json",
        {
            "raw": sha(out / "raw.jsonl"),
            "seconds": perf_counter() - started,
            "startup": setup,
            "lean": kernel.ready,
            "cases": len(inputs),
            "max_requests": CAP,
            "request_byte_cap": BYTE_LIMIT,
            "inspection": "custom" if custom else "post hoc",
        },
    )


async def score(root, out, check):
    summary = {}
    timing = read(out / "run.json")
    if timing["raw"] != sha(out / "raw.jsonl") or timing["lean"] != {"lean": "4.33.1"}:
        raise ValueError("Invalid run")
    data = [json.loads(s) for s in (out / "raw.jsonl").read_bytes().splitlines()]
    originals = [json.loads(s) for s in (root / "focus/raw.jsonl").read_bytes().splitlines()]
    if read(root / "focus/timing.json")["raw"] != sha(root / "focus/raw.jsonl"):
        raise ValueError("Changed trial")
    allowed = registry(root / "printable.jsonl")
    for row, prior, (task, m, d) in zip(data, originals, plan(root), strict=True):
        traces = iter(row["traces"])
        requests = iter(row["requests"])
        full = {digest(q["goal"]): q["reply"] for q in prior["queries"]}

        def attempt(t, path, traces=traces):
            return next(traces)

        async def fetch(goal, mode, i, requests=requests, full=full):
            stored = next(requests)
            expected = select(full[digest(goal)], i)
            if expected != stored["result"]:
                raise ValueError("Inconsistent ranking prefix")
            return expected

        replay = await execute(task, m, d, attempt, fetch, allowed)
        replay["seconds"] = row["seconds"]
        for a, b in zip(replay["requests"], row["requests"], strict=True):
            a["seconds"] = b["seconds"]
        if replay != row or len(row["requests"]) > CAP:
            raise ValueError("Altered incremental search")
        if row["winner"] is not None:
            src = source(task, row["winner"])
            if (
                digest(src) != prior["witness"]
                or (root / "focus/proofs" / (digest(src) + ".lean")).read_bytes() != src.encode()
            ):
                raise ValueError("Unverified program")
        for t, u in zip(row["traces"], prior["traces"][: len(row["traces"])], strict=True):
            if t["path"] != u["path"] or t["status"] != u["status"]:
                raise ValueError("Changed proof path")
    for m in MODES:
        a = [r for r in data if r["mode"] == m]
        q = [s for r in a for s in r["requests"]]
        summary[m] = {
            "solved": sum(r["winner"] is not None for r in a),
            "actions": sum(len(r["traces"]) - 1 for r in a),
            "calls": len(q),
            "bytes": sum(s["result"]["item"]["bytes"] for s in q),
            "seconds": sum(r["seconds"] for r in a),
            "mcp_s": sum(s["seconds"] for s in q),
        }
    same(out / "summary.json", summary, check)
    print(summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("phase", choices=("run", "score", "check"))
    ap.add_argument("--input", type=Path)
    ap.add_argument("--mode", choices=MODES, default="shape")
    a = ap.parse_args()
    if a.phase == "run":
        asyncio.run(run(a.root, a.out, a.input, a.mode))
    else:
        asyncio.run(score(a.root, a.out, a.phase == "check"))

"""Run a custom theorem through the mesh, optionally directing it with local controller guesses."""

import argparse
import asyncio
from pathlib import Path
from time import perf_counter

from lcgrt_v3.lean_mesh.director import local_model
from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.lean_router.split import read

from .controller import load_task, plan, validate
from .kernel import Kernel, digest, source, write
from .lanes import LOGIC, client, nominate
from .retrieval import Expert, registry
from .search import run
from .trial import verify_one


async def solve(root, output, inputs, ballots=None, server=None, gguf=None):
    if bool(server) != bool(gguf) or (server and ballots):
        raise ValueError("Choose saved ballots or supply both server and model")
    tasks = [load_task(p) for p in inputs]
    if len(tasks) != len({x["key"] for x in tasks}):
        raise ValueError("Repeated task")
    output.mkdir(exist_ok=False, parents=True)
    started = perf_counter()
    if server:
        with local_model(server, gguf, output / "runtime.log") as generate:
            records = [plan(t, generate) for t in tasks]
        proposals = {
            "config": {"model": gguf.name, "server": sha(server), "weights": sha(gguf)},
            "replies": records,
        }
    elif ballots:
        proposals = read(ballots)
    else:
        proposals = {"config": {}, "replies": [None] * len(tasks)}
    write(output / "controller.json", proposals)
    allowed = registry(root / "printable.jsonl").keys() | {LOGIC}
    proofs = output / "proofs"
    proofs.mkdir()
    results = []
    with Kernel() as kernel:
        async with client(root) as ask:
            setup = perf_counter() - started
            for t, ballot in zip(tasks, proposals["replies"], strict=True):
                modes = {"plain": []}
                if ballot:
                    modes["directed"] = validate(t, ballot)
                for name, lanes in modes.items():

                    async def fetch(goal, algorithm, lanes=lanes):
                        return await ask(goal, lanes)

                    rec = await run(t, "live", None, kernel.attempt, fetch, allowed)
                    final = None
                    if rec["witness"]:
                        path = rec["traces"][-1]["path"]
                        final = kernel.attempt(t, path, False)
                        if final["status"] != "solved" or final["source"] != rec["witness"]:
                            raise ValueError("Failed plain Lean check")
                        (proofs / (rec["witness"] + ".lean")).write_bytes(source(t, path).encode())
                    results.append({"task": t, "arm": name, "lanes": lanes, "run": rec, "check": final})
                    print(t["key"], name, lanes, len(rec["traces"]) - 1, final and final["path"], flush=True)
    write(output / "results.json", {"setup": setup, "seconds": perf_counter() - started, "cases": results})


async def verify(root, output, inputs):
    from .kernel import outcome

    tasks = [load_task(p) for p in inputs]
    allowed = registry(root / "printable.jsonl").keys() | {LOGIC}
    ballots = read(output / "controller.json")
    expected = []
    for t, ballot in zip(tasks, ballots["replies"], strict=True):
        expected.append((t, "plain", []))
        if ballot:
            expected.append((t, "directed", validate(t, ballot)))
    expert = Expert(root)
    files = {}
    for (task, name, lanes), row in zip(expected, read(output / "results.json")["cases"], strict=True):
        if (task, name, lanes) != (row["task"], row["arm"], row["lanes"]):
            raise ValueError("Wrong plan")
        rec = row["run"]
        for q in rec["queries"]:
            if nominate(expert, q["goal"], lanes) != q["reply"]:
                raise ValueError("Different expert result")
        src = await verify_one(task, "live", None, rec, allowed, None)
        check = row["check"]
        if src:
            if (
                not check
                or check["path"] != rec["traces"][-1]["path"]
                or check["source"] != digest(src)
                or check["status"] != "solved"
                or outcome(task, check["result"]) != "solved"
            ):
                raise ValueError("Invalid final check")
            files[digest(src)] = src.encode()
        elif check is not None:
            raise ValueError("Unexpected proof")
    if {p.stem: p.read_bytes() for p in (output / "proofs").glob("*.lean")} != files:
        raise ValueError("Incorrect proof files")
    print("verified", len(expected), "solver runs", len(files), "distinct proofs")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for n in ("root", "output", "--ballots", "--server", "--gguf"):
        ap.add_argument(n, type=Path)
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    if args.verify:
        asyncio.run(verify(args.root, args.output, args.inputs))
    else:
        asyncio.run(solve(args.root, args.output, args.inputs, args.ballots, args.server, args.gguf))

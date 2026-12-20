"""One local controller call proposes an ordered plan. The host intersects it with each live packet."""

import argparse
import asyncio
from pathlib import Path
from time import perf_counter

from lcgrt_v3.lean_mesh.director import local_model
from lcgrt_v3.lean_mesh.policy import SAFE
from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.lean_router.split import read

from .controller import load_task
from .kernel import Kernel, digest, encode, source, write
from .lanes import LOGIC, client
from .retrieval import check_reply, registry
from .search import run


def messages(t, root):
    return [
        {
            "role": "system",
            "content": "Plan a Lean 4 proof. Output only the exact Mathlib declaration names the solver should APPLY, one rule per line in order, up to five lines. Start with the best rule from the provided root choices. Predict follow-up rule names even if absent from the initial list, repeating a rule if needed. After each apply the solver automatically tries assumption or rfl on every new goal. If a conjunction or a definition that unfolds to a conjunction has to be built, use And.intro. No code, arguments, bullets, numbering, or commentary.",
        },
        {
            "role": "user",
            "content": encode(
                {"declaration": t["header"], "root_choices": [x["name"] for x in root["packet"]]}
            ),
        },
    ]


def parse(text):
    tokens = [s.strip().strip(chr(96)).removeprefix("apply ") for s in text.splitlines()]
    return [s for s in tokens if len(s) <= 200 and SAFE.fullmatch(s)][:5]


def promote(reply, order):
    # No suggested identifier can add to the available set or change the evidence size.
    ids = {n: i for i, n in reversed(list(enumerate(order)))}
    return {**reply, "packet": sorted(reply["packet"], key=lambda x: ids.get(x["name"], len(order)))}


def vote(t, reply, generate):
    start = perf_counter()
    prompt = messages(t, reply)
    r = generate(prompt)
    output = r["choices"][0]["message"].get("content") or ""
    return {
        "key": t["key"],
        "prompt": digest(prompt),
        "raw": output,
        "priority": parse(output),
        "usage": r["usage"],
        "seconds": perf_counter() - start,
    }


def approve(t, reply, v):
    if v["key"] != t["key"] or v["prompt"] != digest(messages(t, reply)) or parse(v["raw"]) != v["priority"]:
        raise ValueError("Wrong planning input")
    return v["priority"]


async def guided(t, ask, attempt, allowed, decide):
    receipts = []
    order = None
    ballot = None
    depth = 0

    def apply_step(task, path):
        nonlocal depth
        depth = len(path)
        return attempt(task, path)

    async def fetch(goal, mode):
        nonlocal order, ballot
        received = await ask(goal, [])
        check_reply(goal, mode, received, allowed)
        receipts.append(received)
        if order is None:
            ballot = decide(t, received)
            order = approve(t, received, ballot)
        return promote(received, order[depth : depth + 1])

    row = await run(t, "live", None, apply_step, fetch, allowed)
    return {"task": t, "decision": ballot, "received": receipts, "search": row}


async def solve(root, output, inputs, server, gguf):
    output.mkdir(exist_ok=False, parents=True)
    tasks = [load_task(p) for p in inputs]
    allowed = registry(root / "printable.jsonl").keys() | {LOGIC}
    cfg = {
        "weights": sha(gguf),
        "server": sha(server),
        "model": gguf.name,
        "gpu_layers": 99,
        "temperature": 0,
        "seed": 17,
        "limit": 112,
    }
    start = perf_counter()
    rows = []
    dest = output / "proofs"
    dest.mkdir()
    with Kernel() as kernel:
        async with client(root) as ask:
            ready = perf_counter() - start
            with local_model(server, gguf, output / "runtime.log") as generate:
                startup = perf_counter() - start - ready
                for t in tasks:
                    row = await guided(t, ask, kernel.attempt, allowed, lambda t, r: vote(t, r, generate))
                    rec = row["search"]
                    if rec["witness"]:
                        path = rec["traces"][-1]["path"]
                        check = kernel.attempt(t, path, False)
                        if check["status"] != "solved" or check["source"] != rec["witness"]:
                            raise ValueError("Bad certificate")
                        (dest / (rec["witness"] + ".lean")).write_bytes(source(t, path).encode())
                        row["check"] = check
                    rows.append(row)
                    print(
                        t["key"],
                        row["decision"] and row["decision"]["priority"],
                        len(rec["traces"]) - 1,
                        bool(rec["witness"]),
                        flush=True,
                    )
    write(
        output / "agenda.json",
        {
            "config": cfg,
            "base_setup": ready,
            "server_start": startup,
            "seconds": perf_counter() - start,
            "cases": rows,
        },
    )


async def verify(root, output, inputs):
    from .kernel import outcome
    from .lanes import nominate
    from .retrieval import Expert

    tasks = [load_task(p) for p in inputs]
    allowed = registry(root / "printable.jsonl").keys() | {LOGIC}
    engine = Expert(root)
    files = {}
    for t, row in zip(tasks, read(output / "agenda.json")["cases"], strict=True):
        actions = iter(row["search"]["traces"])

        async def ask(goal, lanes):
            return nominate(engine, goal, lanes)

        replay = await guided(
            t,
            ask,
            lambda task, path, actions=actions: next(actions),
            allowed,
            lambda task, r, row=row: row["decision"],
        )
        result = replay["search"]
        result["seconds"] = row["search"]["seconds"]
        for x, y in zip(result["queries"], row["search"]["queries"], strict=True):
            x["seconds"] = y["seconds"]
        if result["witness"]:
            tail = result["traces"][-1]["path"]
            plain = source(t, tail)
            cert = row["check"]
            if (
                cert["path"] != tail
                or cert["source"] != digest(plain)
                or cert["status"] != "solved"
                or outcome(t, cert["result"]) != "solved"
            ):
                raise ValueError("Changed certificate")
            replay["check"] = cert
            files[digest(plain)] = plain.encode()
        if replay != row:
            raise ValueError("Different decision or Lean trace")
    if files != {p.stem: p.read_bytes() for p in (output / "proofs").glob("*.lean")}:
        raise ValueError("Incorrect agenda sources")
    print("verified", len(tasks), "controller runs", len(files), "unique proofs")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for n in ("root", "output", "--server", "--gguf"):
        p.add_argument(n, type=Path)
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.verify:
        asyncio.run(verify(a.root, a.output, a.inputs))
    elif not a.server or not a.gguf:
        p.error("supply --server and --gguf")
    else:
        asyncio.run(solve(a.root, a.output, a.inputs, a.server, a.gguf))

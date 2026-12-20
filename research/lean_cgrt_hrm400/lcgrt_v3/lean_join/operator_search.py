"""Bounded solver using matching witness operations and implication projections."""

import argparse
import asyncio
from pathlib import Path

from lcgrt_v3.lean_focus.kernel import Kernel, digest, write
from lcgrt_v3.lean_router.split import read

from .binding import registry, term
from .policy import verdict
from .screen import attempt, check, source
from .solve import inputs
from .spine import client, rank, rules

PROBE = "refine ⟨?w, ?left, ?right⟩\nall_goals intros\nrecordTargets"


def render(t, pair, allowed):
    def build(n, d, quantified):
        if n not in allowed or d not in ("", "mp", "mpr"):
            raise ValueError("Unknown projection")
        if not quantified:
            return term(t, n, allowed) if not d else f"(_root_.{n}.{d} (by assumption))"
        name = "_root_." + n + ("." + d if d else "")
        return "(fun _ hx => " + name + " hx)"

    rest = t["header"].split("∃", 1)[1].split(",", 1)[1]
    fields = rest.split("∧", 1)
    terms = [build(n, d, f.lstrip(" (").startswith("∀")) for (n, d), f in zip(pair, fields, strict=True)]
    return "exact ⟨_, " + ", ".join(terms) + "⟩"


async def search(t, submit, fetch, allowed):
    traces = []

    def step(body):
        src = source(t, body)
        r = submit(src)
        traces.append({"source": digest(src), "body": body, "result": r})
        return r

    r = step(PROBE)
    row = {"task": t, "traces": traces, "packet": None, "program": None}
    if not check(r):
        return row
    goals = r["targets"][1:]
    packet = await fetch(goals)
    if packet["query"] != digest(goals) or len(packet["pairs"]) > 8:
        raise ValueError("Wrong response")
    row["packet"] = packet
    for pair in packet["pairs"]:
        text = render(t, pair, allowed)
        record = step(text)
        if verdict(t, record):
            row["program"] = text
            break
    return row


async def run(root, input, output, verify=False):
    tasks = inputs(input)
    allowed = registry(root)
    file = output / "operator.json"
    if verify:
        index = rules(root, allowed)
        results = read(file)
        for t, r in zip(tasks, results, strict=True):
            it = iter(r["traces"])

            def replay(src, records=it):
                rec = next(records)
                if rec["source"] != digest(src):
                    raise ValueError("Changed action")
                return rec["result"]

            async def ask(goals):
                return {"query": digest(goals), "pairs": rank(index, goals)}

            if await search(t, replay, ask, allowed) != r:
                raise ValueError("Replay changed")
    else:
        output.mkdir(parents=True)
        results = []
        with Kernel() as k:
            async with client(root) as ask:
                for t in tasks:
                    r = await search(t, lambda s: attempt(k, s), ask, allowed)
                    results.append(r)
                    print(t["key"], len(r["traces"]) - 1, r["program"])
        write(file, results)
    data = ["import Mathlib\n"]
    for r in results:
        if r["program"]:
            data.append(source(r["task"], r["program"]))
    src = "\n".join(data).encode()
    if not verify:
        with (output / "Operators.lean").open("xb") as f:
            f.write(src)
    if (output / "Operators.lean").read_bytes() != src:
        raise ValueError("Wrong export")
    print(len(data) - 1, "solved")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--verify", action="store_true")
    asyncio.run(run(**vars(ap.parse_args())))

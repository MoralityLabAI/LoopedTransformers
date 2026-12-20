"""Interactive paired proof search with a compiler-guided second retrieval pass."""

import argparse
import asyncio
from pathlib import Path
from time import perf_counter

from lcgrt_v3.lean_focus.kernel import Kernel, digest, write
from lcgrt_v3.lean_focus.retrieval import validate
from lcgrt_v3.lean_router.split import read

from . import binding
from .index import variables
from .policy import portfolio, proof, verdict
from .screen import attempt, check, source
from .service import check as check_packet
from .service import client, registry


def inputs(path):
    tasks = []
    for header in path.read_text(encoding="utf8").splitlines():
        h = header.strip()
        if not h:
            continue
        if len(h) > 1200 or "∃" not in h or "∧" not in h:
            raise ValueError("Expected an existential conjunction")
        tasks.append({"header": h, "key": digest(h)[:16]})
    if not tasks or len({t["key"] for t in tasks}) != len(tasks):
        raise ValueError("Duplicate or empty tasks")
    return tasks


def picks(plans, side):
    result = []
    for i in range(4):
        for k in ("mesh", "single", "joint", "loop", "linear"):
            for p in plans[k][i : i + 1]:
                if p[side] not in result:
                    result.append(p[side])
    return result


def fill(t, name, args):
    local = set(variables(t["header"].split("∃", 1)[0]))
    return "(_root_." + name + "".join(" " + (a if a in local else "_") for a in args) + ")"


def valid_open(r):
    return len(r["targets"]) == 1 and len(r["errors"]) == 1 and r["errors"][0].startswith("unsolved goals")


async def solve(t, ask, allowed, submit, *, improved=None):
    traces = []
    packets = []
    seen = {}

    def probe(body):
        src = source(t, body)
        if src in seen:
            return seen[src]
        r = submit(src)
        traces.append({"body": body, "source": digest(src), "result": r})
        seen[src] = r
        return r

    async def query(goals):
        p = await ask(goals)
        plans = check_packet(goals, p, allowed)
        packets.append({"goals": goals, "reply": p})
        return plans

    def finish(stage, body=None):
        return {"task": t, "stage": stage, "traces": traces, "packets": packets, "proof": body}

    start = probe("refine ⟨?w, ?left, ?right⟩\nrecordTargets")
    if not check(start):
        return finish("formation")
    witness, a, b = start["targets"]
    plans = await query([a, b])
    for pair in portfolio(plans)[:4]:
        body = proof(t, pair, "mesh") if improved is None else binding.prove(t, pair, improved)
        if verdict(t, probe(body)):
            return finish("paired", body)
    # A successful partial proof can instantiate the unknown before Lean sees the other field.
    # Retrieve again against that new target, with facts introduced from a universal conclusion.
    typed = [{**g, "target": g["target"] + "  (?w : " + witness["target"] + ")"} for g in (a, b)]
    contextual = await query(typed)
    prefixes = 0
    for side in (0, 1):
        for item in picks(contextual, side)[:4]:
            term = fill(t, *item) if improved is None else binding.term(t, item[0], improved)
            left, right = (term, "?_") if side == 0 else ("?_", term)
            prefix = f"refine ⟨_, {left}, {right}⟩\n"
            other = (a, b)[1 - side]
            if other["target"].startswith("∀"):
                prefix += "intros\n"
            r = probe(prefix + "recordTargets")
            if not valid_open(r):
                continue
            g = r["targets"][0]
            validate(g)
            if "?" in g["target"]:
                continue
            pair = list(typed)
            pair[1 - side] = g
            hints = await query(pair)
            prefixes += 1
            for name, args in picks(hints, 1 - side)[:4]:
                action = (
                    "first | exact "
                    + (fill(t, name, args) if improved is None else binding.term(t, name, improved))
                    + " | apply _root_."
                    + name
                    + ".mpr <;> assumption | solve_by_elim only [_root_."
                    + name
                    + "]"
                )
                body = prefix + action
                if verdict(t, probe(body)):
                    return finish("feedback", body)
            if prefixes >= 2:
                return finish("open")
    return finish("open")


async def run(root, input, output, verify=False):
    tasks = inputs(input)
    allowed = registry(root)
    if not verify:
        output.mkdir(parents=True, exist_ok=False)

    def complete(t, r):
        if r["proof"]:
            path = output / (t["key"] + ".lean")
            src = ("import Mathlib\n\n" + source(t, r["proof"])).encode()
            if not verify:
                with path.open("xb") as f:
                    f.write(src)
            if path.read_bytes() != src:
                raise ValueError("Wrong standalone proof")
        print(t["key"], r["stage"], len(r["traces"]), len(r["packets"]), flush=True)

    if verify:
        for t, r in zip(tasks, read(output / "record.json")["cases"], strict=True):
            it = iter(r["packets"])
            attempts = iter(r["traces"])

            async def replay(goals, seq=it):
                item = next(seq)
                if goals != item["goals"]:
                    raise ValueError("Wrong goal")
                return item["reply"]

            def call(src, seq=attempts):
                record = next(seq)
                if digest(src) != record["source"]:
                    raise ValueError("Wrong attempt")
                return record["result"]

            if await solve(t, replay, allowed, call) != r:
                raise ValueError("Changed replay")
            complete(t, r)
    else:
        records = []
        begin = perf_counter()
        with Kernel() as k:
            async with client(root) as ask:
                ready = perf_counter()
                for t in tasks:
                    r = await solve(t, ask, allowed, lambda src: attempt(k, src))
                    complete(t, r)
                    records.append(r)
        write(
            output / "record.json",
            {"ready": ready - begin, "total": perf_counter() - begin, "cases": records},
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--verify", action="store_true")
    asyncio.run(run(**vars(ap.parse_args())))

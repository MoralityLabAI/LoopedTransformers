"""Try the operator expert, then a least-subobject template, then the learned MCP solver."""

import argparse
import asyncio
import re
from contextlib import AsyncExitStack
from pathlib import Path
from time import perf_counter

from lcgrt_v3.lean_focus.kernel import Kernel, digest, write
from lcgrt_v3.lean_router.split import read

from . import binding, operator_search, service, solve, spine
from .policy import verdict
from .screen import attempt, source


def least(header, decls):
    """Candidate for least bundled subobjects whose infimum is a nested set intersection."""
    m = re.search(r"∃\s+\w+\s*:\s*([\w. ]+),\s*(\w+)\s*⊆\s*\(\w+\s*:\s*Set\s+(\w+)\)\s*∧\s*∀", header)
    if not m or not {"sInf_le", "Set.mem_iInter"} <= decls.keys():
        return None
    typ, s, carrier = m.groups()
    if not all(x.isidentifier() for x in [*typ.replace(".", " ").split(), s, carrier]):
        return None
    return (
        f"refine ⟨sInf {{K : {typ} | {s} ⊆ (K : Set {carrier})}}, ?_, ?_⟩\n"
        "· intro x hx\n"
        "  exact Set.mem_iInter.mpr (fun K => Set.mem_iInter.mpr (fun hK => hK hx))\n"
        "· intro K hK\n"
        "  exact sInf_le hK"
    )


async def dispatch(t, submit, operators, neural, allowed, decls):
    cache = {}

    def call(src):
        key = digest(src)
        if key not in cache:
            cache[key] = submit(src)
        return cache[key]

    stream = []

    async def ask(service, query):
        answer = await service(query)
        stream.append(
            {
                "query": digest(query),
                "expert": "operator" if service is operators else "mesh",
                "reply": answer,
            }
        )
        return answer

    result = await operator_search.search(t, call, lambda g: ask(operators, g), decls)
    stage = "operator"
    win = result["program"]
    if not win and result["packet"] is not None:
        action = least(t["header"], decls)
        if action and verdict(t, call(source(t, action))):
            win = action
            stage = "intersection"
    if not win:
        other = await solve.solve(t, lambda g: ask(neural, g), allowed, call, improved=decls)
        stage = other["stage"]
        win = other["proof"]
    return {"task": t, "stage": stage, "messages": stream, "proof": win, "compiler": cache}


async def run(root, input, output, verify=False):
    tasks = solve.inputs(input)
    decls = binding.registry(root)
    allowed = service.registry(root)
    dest = output / "dispatch.json"
    if verify:
        data = read(dest)
        for t, r in zip(tasks, data["cases"], strict=True):
            receipts = iter(r["messages"])

            def replay(src, calls=r["compiler"]):
                return calls[digest(src)]

            async def replay_query(q, which, seq=receipts):
                p = next(seq)
                if digest(q) != p["query"] or p["expert"] != which:
                    raise ValueError("Changed query")
                return p["reply"]

            if (
                await dispatch(
                    t,
                    replay,
                    lambda q: replay_query(q, "operator"),
                    lambda q: replay_query(q, "mesh"),
                    allowed,
                    decls,
                )
                != r
            ):
                raise ValueError("Wrong dispatch record")
    else:
        output.mkdir(parents=True)
        start = perf_counter()
        cases = []
        with Kernel() as kernel:
            async with AsyncExitStack() as stack:
                operators = await stack.enter_async_context(spine.client(root))
                fetch = None

                async def neural(q):
                    nonlocal fetch
                    if fetch is None:
                        fetch = await stack.enter_async_context(service.client(root))
                    return await fetch(q)

                for t in tasks:
                    r = await dispatch(t, lambda src: attempt(kernel, src), operators, neural, allowed, decls)
                    print(t["key"], r["stage"], len(r["compiler"]), len(r["messages"]), flush=True)
                    cases.append(r)
        data = {"cases": cases, "elapsed": perf_counter() - start}
        write(dest, data)
    result = ["import Mathlib\n"]
    for r in data["cases"]:
        if r["proof"]:
            result.append(source(r["task"], r["proof"]))
    path = output / "Witnesses.lean"
    program = "\n".join(result).encode()
    if not verify:
        with path.open("xb") as f:
            f.write(program)
    if path.read_bytes() != program:
        raise ValueError("Source changed")
    print(len(result) - 1, "checked from", len(tasks))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--verify", action="store_true")
    asyncio.run(run(**vars(ap.parse_args())))

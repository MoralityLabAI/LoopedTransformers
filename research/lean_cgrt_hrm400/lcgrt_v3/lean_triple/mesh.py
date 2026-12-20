"""Replay the frozen two-topology rankers on a larger witness graph over stdio MCP."""

import asyncio
import json
import os
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
from research_gym.core import CandidateState

from lcgrt_v3.lean_minimal.expert import bits, inputs, load, prune

from .features import BatchedInputs
from .order import WORDS, N, basis
from .plan import messages, parse
from .search import check, graph, saturate


def attrs(t):
    p, n = map(int.bit_count, t)
    a, b = basis(t)
    ws = [WORDS[i] for i in (*a, *b)]

    def count(x):
        return sum(w.count(x) for w in ws)

    return [
        p / N,
        n / N,
        (p + n) / N,
        abs(p - n) / N,
        len(a),
        len(b),
        len(ws),
        t[0] & 1,
        t[1] & 1,
        max(map(len, ws)) / 11,
        sum(map(len, ws)) / 19,
        (count("a") + count("b") / 2) / 6,
        (count("c") + count("b") / 2) / 6,
        (count("C") + count("B") / 2) / 6,
        (count("A") + count("B") / 2) / 6,
    ]


@torch.inference_mode()
def choose(top, edges, method, models, *, batched=False):
    if method not in ("loop", "linear", "degree"):
        raise ValueError("Unknown ranker")
    state = CandidateState({str(i): frozenset({"out", "take"}) for i in range(len(top))})
    x = list(map(attrs, top))
    fast = BatchedInputs(x, edges) if batched and method != "degree" else None
    selected = []
    sizes = []
    while True:
        mask = sum(1 << int(k) for k, d in state.domains.items() if "take" in d)
        if not mask:
            return selected, sizes
        sizes.append(mask.bit_count())
        if method == "degree":
            i = max(bits(mask), key=lambda k: (edges[k] & mask).bit_count())
        else:
            z = fast(mask) if fast else inputs(x, edges, mask)
            scores = (
                models[method](z).flatten()
                if method == "linear"
                else models[method](z, torch.ones(len(z), dtype=torch.bool))
            )
            i = list(bits(mask))[int(scores.argmax())]
        selected.append(i)
        state = prune(state, edges, selected)


def solve(plan, models):
    if not isinstance(plan, list) or len(plan) != 3 or any(a not in ("A", "B", "C", "ABC") for a in plan):
        raise ValueError("Invalid stages")
    start = perf_counter()
    top, _, rounds = saturate(plan)
    edges = graph(top)
    packet = {"waves": plan, "sizes": rounds, "formation": perf_counter() - start, "choices": {}}
    for mode in ("loop", "linear", "degree"):
        start = perf_counter()
        ids, widths = choose(top, edges, mode, models)
        check(top, ids)
        packet["choices"][mode] = {"ids": ids, "widths": widths, "seconds": perf_counter() - start}
    return packet


def server(root):
    from mcp.server.fastmcp import FastMCP

    model = load(root)
    app = FastMCP("Three-topology workers", log_level="WARNING")

    @app.tool()
    def witness_candidates(plan: list[str]) -> dict[str, Any]:
        """Transport and rank witnesses, returning only trace IDs, widths and timing."""
        return solve(plan, model)

    return app


async def run(root):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=sys.executable,
        args=["-B", "-m", __package__ + ".mesh", str(root.resolve()), "serve"],
        env={
            k: os.environ[k]
            for k in ("PYTHONPATH", "PYTHONUTF8", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
            if k in os.environ
        },
    )
    trial = json.loads((root / "plan.json").read_text())
    if trial["messages"] != messages() or parse(trial["content"]) != trial["schedule"]:
        raise ValueError("Invalid planner log")
    schedules = [list(s) for s in dict.fromkeys((trial["schedule"], "AAA")) if s] + [["ABC"] * 3]
    async with stdio_client(params) as pipe, ClientSession(*pipe) as session:
        await session.initialize()
        for i, plan in enumerate(schedules):
            t = perf_counter()
            result = await session.call_tool("witness_candidates", arguments={"plan": plan})
            if result.isError or not result.structuredContent:
                raise ValueError("Missing worker reply")
            packet = result.structuredContent
            packet["rpc"] = perf_counter() - t
            if packet["waves"] != plan:
                raise ValueError("Wrong schedule")
            top, _, rounds = saturate(plan)
            if rounds != packet["sizes"]:
                raise ValueError("Wrong vertex counts")
            for p in packet["choices"].values():
                check(top, p["ids"])
            with (root / f"attempt{i}.json").open("x", encoding="utf8") as f:
                json.dump(packet, f, indent=2)
            print(
                plan,
                rounds,
                packet["rpc"],
                {k: (len(p["ids"]), p["seconds"]) for k, p in packet["choices"].items()},
                flush=True,
            )


if __name__ == "__main__":
    if "serve" in sys.argv[2:]:
        server(Path(sys.argv[1])).run(transport="stdio")
    else:
        asyncio.run(run(Path(sys.argv[1])))

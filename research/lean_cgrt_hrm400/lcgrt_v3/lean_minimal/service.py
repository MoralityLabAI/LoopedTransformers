"""Local MCP boundary for the upper proof, expert context, and the witness search."""

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Any

from lcgrt_v3.lean_orbit.batch import collect
from lcgrt_v3.lean_orbit.rank import Ranker

from .expert import STRATEGIES, choose, load
from .regions import compatible, saturate

SCHEDULES = ("AA", "AB", "BA", "BB")


def describe(fitted):
    result = {}
    for t in "AB":
        top, proof, _ = saturate(t)
        edges = compatible(top)
        result[t] = {
            "regions": len(top),
            "derived_steps": sum(a is not None for a, _ in proof.values()),
            "incompatible_pairs": sum(x.bit_count() for x in edges) // 2,
            "greedy_points": len(choose(fitted, top, edges, "degree")),
            "loop_points": len(choose(fitted, top, edges, "loop")),
        }
    return result


def run(fitted, schedule, policy):
    if schedule not in SCHEDULES or policy not in STRATEGIES:
        raise ValueError("Unknown witness schedule")
    start = perf_counter()
    top, proof, rounds = saturate(schedule)
    edges = compatible(top)
    waves = perf_counter() - start
    selected = choose(fitted, top, edges, policy)
    elapsed = perf_counter() - start
    return {
        "schedule": schedule,
        "policy": policy,
        "selected": selected,
        "levels": rounds,
        "rules": len(proof),
        "wave_seconds": waves,
        "seconds": elapsed,
    }


def validate(schedule, policy, row):
    if (
        schedule not in SCHEDULES
        or policy not in STRATEGIES
        or schedule != row["schedule"]
        or policy != row["policy"]
        or not 0 <= row["wave_seconds"] <= row["seconds"] < 600
    ):
        raise ValueError("Mismatched proof request")
    top, proof, levels = saturate(schedule)
    ids = row["selected"]
    if (
        not isinstance(ids, list)
        or not ids
        or any(type(i) is not int or not 0 <= i < len(top) for i in ids)
        or len(set(ids)) != len(ids)
        or levels != row["levels"]
        or len(proof) != row["rules"]
    ):
        raise ValueError("Mismatched proof vertices")
    edges = compatible(top)
    if any(not ((edges[i] >> j) & 1) for i in ids for j in ids if i != j):
        raise ValueError("No disjointness proof")
    return [top[i] for i in ids], proof


def server(root):
    from mcp.server.fastmcp import FastMCP

    app = FastMCP("Closure witness search", log_level="WARNING")
    fitted = load(root)
    order = Ranker(root).models["loop"]

    @app.tool()
    def identities() -> dict[str, Any]:
        """Construct order-dual proof routes for the two-closure normal forms."""
        return collect(order, "dual")

    @app.tool()
    def context() -> dict[str, Any]:
        """Report one-step evidence for each topology without exploring multi-step schedules."""
        return describe(fitted)

    @app.tool()
    def witnesses(schedule: str, policy: str) -> dict[str, Any]:
        """Transport witnesses in two waves and find mutually disjoint regions."""
        return run(fitted, schedule, policy)

    return app


@asynccontextmanager
async def client(root):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=sys.executable,
        args=["-B", "-m", __name__, str(root.resolve())],
        env={
            k: os.environ[k]
            for k in ("PYTHONPATH", "PYTHONUTF8", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
            if k in os.environ
        },
    )
    async with stdio_client(params) as pipe, ClientSession(*pipe) as session:
        await session.initialize()

        async def ask(name, **args):
            result = await session.call_tool(name, arguments=args)
            if result.isError or not result.structuredContent:
                raise ValueError("Missing expert reply")
            return result.structuredContent

        yield ask


if __name__ == "__main__":
    server(Path(sys.argv[1])).run(transport="stdio")

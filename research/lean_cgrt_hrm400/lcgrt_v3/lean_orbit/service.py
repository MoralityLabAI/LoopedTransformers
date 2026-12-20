"""Local, typed MCP service. Only bounded words cross the planner boundary."""

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Any

from .graph import OPS, moves
from .rank import METHODS, Ranker


def reply(ranker, u, v):
    if not all(1 <= len(w) <= 8 and set(w) <= set(OPS) for w in (u, v)):
        raise ValueError("Bad input words")
    plans = {}
    for mode in METHODS:
        start = perf_counter()
        path = ranker.search(u, v, mode)
        plans[mode] = {"path": path, "seconds": perf_counter() - start}
    return {"start": u, "goal": v, "plans": plans}


def check(u, v, r):
    if (r["start"], r["goal"]) != (u, v) or set(r["plans"]) != set(METHODS):
        raise ValueError("Mismatched goals or workers")
    for data in r["plans"].values():
        p = data["path"]
        cap = max(len(u), len(v)) + 1
        if (
            not isinstance(p, list)
            or not 1 <= len(p) <= 9
            or p[0] != u
            or any(not isinstance(w, str) or len(w) > cap for w in p)
            or len(set(p)) != len(p)
            or v in p[:-1]
            or not 0 <= data["seconds"] < 600
        ):
            raise ValueError("Invalid history")
        for i, w in enumerate(p[1:]):
            legal = moves(p[i], cap)
            if w not in legal or (v in legal and w != v):
                raise ValueError("Invalid move")
        if p[-1] != v and len(p) < 9 and set(moves(p[-1], cap)) - set(p):
            raise ValueError("Incomplete trace")
    return r["plans"]


def app(root):
    from mcp.server.fastmcp import FastMCP

    worker = Ranker(root)
    server = FastMCP("Two-closure path experts", log_level="WARNING")

    @server.tool()
    def order_routes(start: str, goal: str) -> dict[str, Any]:
        """Propose a path of up to eight monotone edits in the four-operator order."""
        return reply(worker, start, goal)

    @server.tool()
    def reusable_routes(mode: str) -> dict[str, Any]:
        """Solve both directions of the 26 local identities in one call."""
        from .batch import collect

        return collect(worker.models["loop"], mode)

    return server


@asynccontextmanager
async def client(root, batch=False):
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

        async def ask(u, v):
            r = await session.call_tool("order_routes", arguments={"start": u, "goal": v})
            if r.isError or not r.structuredContent:
                raise ValueError("Missing order routes")
            return check(u, v, r.structuredContent)

        async def group(mode):
            r = await session.call_tool("reusable_routes", arguments={"mode": mode})
            if r.isError or not r.structuredContent:
                raise ValueError("Missing batch")
            return r.structuredContent

        yield group if batch else ask


if __name__ == "__main__":
    app(Path(sys.argv[1])).run(transport="stdio")

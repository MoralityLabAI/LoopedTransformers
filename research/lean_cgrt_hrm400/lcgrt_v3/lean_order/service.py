"""Serve bounded proof planning, proof generation and universal inclusion over stdio."""

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from .algebra import lean_query, query
from .decide import solve
from .emit import HEAD, TAIL, theorem
from .fit import KINDS, Models
from .graph import Task
from .search import Search


def dispatch(task, models, limit=256):
    """Two more expansions than the shortest variable path, then a certified fallback."""
    t = Task.read(task)
    if type(limit) is not int or not 0 <= limit <= 4096:
        raise ValueError("Invalid expansion limit")
    steps = {t.src: 0}
    queue = [t.src]
    for a in queue:
        for x, _, y, _ in t.facts:
            if x == a and y not in steps:
                steps[y] = steps[x] + 1
                queue.append(y)
    cost = 0
    if t.dst in steps:
        budget = min(steps[t.dst] + 2, limit)
        result = Search(t, models, kind="single").finish("alternate", budget)
        cost = len(result["steps"])
        if result["solved"]:
            path = result["path"]
            return {
                "status": "proved",
                "route": "single",
                "path": path,
                "expanded": cost,
                "lean": HEAD + theorem(t, path, 0) + TAIL,
            }
    ans = solve(list(t), limit - cost)
    ans["route"] = "saturation"
    ans["expanded"] += cost
    return ans


def server(root):
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("Order proof workers", log_level="WARNING")
    models = Models(root)

    @mcp.tool()
    def inclusion(n: int, left: list[int], right: list[int]) -> dict[str, Any]:
        """Check universal inclusion, including complement. Positive closure, negative interior, 0 complement."""
        if max(len(left), len(right)) > 96 or not 1 <= n <= 999999:
            raise ValueError("Too many levels or operators")
        return {**query(n, left, right), "lean": HEAD + lean_query(n, left, right) + TAIL}

    @mcp.tool()
    def fronts(task: list[Any]) -> dict[str, Any]:
        """Expand the source and dual goal once each. Task is [levels,source,word,target,word,facts]."""
        search = Search(Task.read(task), models).initial()
        return {
            "done": search.path is not None,
            "context": {} if search.path is not None else search.context(),
        }

    @mcp.tool()
    def prove(task: list[Any], budget: int, mode: str = "alternate", kind: str = "double") -> dict[str, Any]:
        """After one expansion each, continue alternate, forward, backward or narrow. A miss is inconclusive."""
        if (
            not 2 <= budget <= 48
            or mode not in ("forward", "backward", "alternate", "narrow")
            or kind not in (*KINDS, "first", "weak")
        ):
            raise ValueError("Unknown method or unsupported budget")
        t = Task.read(task)
        result = Search(t, models, kind).initial().finish(mode, budget)
        script = HEAD + theorem(t, result["path"], 0) + TAIL if result["solved"] else None
        return {
            "solved": result["solved"],
            "path": result["path"],
            "expanded": len(result["steps"]),
            "lean": script,
        }

    @mcp.tool()
    def saturate(task: list[Any], limit: int = 256) -> dict[str, Any]:
        """Certify or refute a conditional inequality in the abstract system, or return unknown."""
        return solve(list(Task.read(task)), limit)

    @mcp.tool()
    def resolve(task: list[Any], limit: int = 256) -> dict[str, Any]:
        """Alternate single-state workers, then try saturation. The shared expansion limit includes retries."""
        return dispatch(task, models, limit)

    return mcp


@asynccontextmanager
async def client(root):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=sys.executable,
        args=["-B", "-m", __package__ + ".service", str(root.resolve())],
        env={
            k: os.environ[k]
            for k in ("PYTHONPATH", "PYTHONUTF8", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
            if k in os.environ
        },
    )
    async with stdio_client(params) as pipes, ClientSession(*pipes) as session:
        await session.initialize()
        yield session


async def call(session, name, **kwargs):
    result = await session.call_tool(name, arguments=kwargs)
    if result.isError:
        raise ValueError(result.content)
    return result.structuredContent


if __name__ == "__main__":
    server(Path(sys.argv[1])).run(transport="stdio")

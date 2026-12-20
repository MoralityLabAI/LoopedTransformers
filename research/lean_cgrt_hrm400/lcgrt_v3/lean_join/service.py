"""One local MCP call sends two proposition goals and receives a bounded set of plans."""

import argparse
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from lcgrt_v3.lean_focus.kernel import digest, encode
from lcgrt_v3.lean_focus.retrieval import validate
from lcgrt_v3.lean_hybrid.retrieve import rows

from .index import variables
from .learn import LIMIT, METHODS, Controller
from .mine import split

BUDGET = 1100


def registry(root):
    return {n: variables((split(s) or ("",))[0]) for n, _, s in rows(root / "printable.jsonl")}


def compact(plans):
    result = []
    for p in plans[:LIMIT]:
        if len(encode([*result, p]).encode()) <= BUDGET and p not in result:
            result.append(p)
    return result


def reply(controller, goals):
    if len(goals) != 2:
        raise ValueError("Need two proposition goals")
    for g in goals:
        validate(g)
    return {"key": digest(goals), "plans": {k: compact(v) for k, v in controller.order(goals).items()}}


def check(goals, r, allowed):
    if r["key"] != digest(goals) or set(r["plans"]) != set(METHODS):
        raise ValueError("Wrong plan bindings")
    for plans in r["plans"].values():
        if compact(plans) != plans:
            raise ValueError("Duplicate or oversized choices")
        for p in plans:
            if len(p) != 2:
                raise ValueError("Expected pair")
            for name, args in p:
                if name not in allowed or allowed[name] != args:
                    raise ValueError("Unregistered application")
    return r["plans"]


def app(root):
    from mcp.server.fastmcp import FastMCP

    ranker = Controller(root)
    server = FastMCP("Shared witness ranking", log_level="WARNING")

    @server.tool()
    def join_plans(goals: list[dict[str, Any]]) -> dict[str, Any]:
        """Plan an existential conjunction. Return at most four paired applications per policy."""
        return reply(ranker, goals)

    return server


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

        async def ask(goals):
            r = await session.call_tool("join_plans", arguments={"goals": goals})
            if r.isError or not r.structuredContent:
                raise ValueError("MCP response missing")
            return r.structuredContent

        yield ask


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    app(ap.parse_args().root).run(transport="stdio")

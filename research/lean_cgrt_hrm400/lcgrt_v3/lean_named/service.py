"""MCP retrieval plus exhaustive checking. Only the returned Lean proof is authoritative."""

import asyncio
import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from lcgrt_v3.lean_order.graph import Task
from lcgrt_v3.lean_order.service import call

from .emit import packet
from .optimize import optimize
from .retrieve import Selector
from .solve import vocabulary


def answer(task, selector, mode="double"):
    t = Task.read(task)
    if len(vocabulary(t)) > 256:
        raise ValueError("Service limit is 256 distinct subterms")
    proposal = selector.propose(t, mode)
    result = packet(t, proposal)
    return {
        "proposal": proposal,
        "sufficient": result["status"] == "proved" and set(result["indices"]) <= set(proposal),
        **result,
    }


def server(root):
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("Certified premise retrieval", log_level="WARNING")
    selector = Selector(root)

    @mcp.tool()
    def curate_inclusion(task: list[Any], mode: str = "double", minimize: bool = False) -> dict[str, Any]:
        """Select facts for nested closure/interior goals [levels,x,word,y,word,facts]. The proposal is tried first. If insufficient, use all facts. Compile lean before trusting status or minimality. Only positive results have a proof core. Set minimize to try a global minimum on up to 40 facts."""
        base = answer(task, selector, mode)
        return optimize(task, base) if minimize else base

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


async def request(root, task, mode):
    async with client(root) as session:
        print(json.dumps(await call(session, "curate_inclusion", task=task, mode=mode)))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if len(sys.argv) == 2:
        server(root).run(transport="stdio")
    else:
        asyncio.run(request(root, json.loads(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "double"))

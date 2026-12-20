"""Read-only adaptive proof scheduling and premise retrieval over stdio MCP."""

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from .scheduler import Scheduler


def server(root):
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("Lean proof programs", log_level="WARNING")
    scheduler = Scheduler(root)

    @mcp.tool()
    def choose_program(origin: str, goal: list[Any], policy: str, history: list[list[Any]]) -> dict[str, Any]:
        """Select one untried Lean program with up to four premise names. Send only the root goal tree and prior failed programs with counts of open branches, checks and raw heartbeats. The caller must check any proof in Lean."""
        return scheduler.dispatch(origin, goal, policy, history)

    @mcp.tool()
    def loop_step(origin: str, goal: list[Any], used: list[list[str]]) -> dict[str, Any]:
        """Return the next loop proposals on the current subgoal. The host runs at most three batches of four and checks every proposal."""
        return scheduler.agent.respond(origin, goal, "loop", used)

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
    async with stdio_client(params) as io, ClientSession(*io) as session:
        await session.initialize()

        async def fetch(name, **kwargs):
            reply = await session.call_tool(name, arguments=kwargs)
            if reply.isError:
                raise RuntimeError(reply.content)
            return reply.structuredContent

        async def choose(origin, goal, policy, history):
            return await fetch("choose_program", origin=origin, goal=goal, policy=policy, history=history)

        async def loop(origin, goal, mode, used):
            if mode != "loop":
                raise ValueError("Only loop requests are supported")
            return await fetch("loop_step", origin=origin, goal=goal, used=used)

        yield choose, loop


if __name__ == "__main__":
    server(Path(sys.argv[1])).run(transport="stdio")

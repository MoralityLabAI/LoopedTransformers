"""Read-only stdio MCP interface. No client-provided Lean commands, paths or modules."""

import argparse
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from .retrieval import Expert


def app(root):
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("Lean goal retrieval", log_level="WARNING")
    engine = Expert(root)

    @server.tool()
    def focus_context(goal: dict[str, Any], mode: str = "hybrid") -> dict[str, Any]:
        """Rank up to 12 names from a compiler goal. Modes are hybrid, shape and loop."""
        return engine.context(goal, mode)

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

        async def call(goal, mode):
            result = await session.call_tool("focus_context", arguments={"goal": goal, "mode": mode})
            if result.isError or not result.structuredContent:
                raise ValueError("Missing retrieval response")
            return result.structuredContent

        yield call


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    app(parser.parse_args().root).run(transport="stdio")

"""Read-only MCP service over one host-selected local statement. Never accepts source or paths from clients."""

import argparse
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from .corpus import MODES, digest
from .logic import Unsupported, compile_prefix
from .search import replay, solve


def packet(prefix, mode, budget, model=None):
    if mode not in MODES or type(budget) is not int or not 0 <= budget <= 128:
        raise ValueError("Invalid request")
    result = {"source": digest(prefix), "mode": mode, "budget": budget, "steps": [], "status": "unsupported"}
    try:
        g = compile_prefix(prefix)
    except Unsupported:
        return result
    r = solve(g, mode, budget, model)
    result.update(steps=r["steps"], status="candidate" if r["proof"] else "abstain")
    return result


def reconstruct(prefix, mode, budget, data):
    if (
        data.get("source") != digest(prefix)
        or data.get("mode") != mode
        or data.get("budget") != budget
        or mode not in MODES
        or type(budget) is not int
        or not 0 <= budget <= 128
    ):
        raise ValueError("Context mismatch")
    try:
        g = compile_prefix(prefix)
    except Unsupported:
        if data.get("status") != "unsupported" or data.get("steps") != []:
            raise ValueError("Unsupported prefix")
        return [], []
    spine, proof = replay(g, data.get("steps"), budget)
    if data.get("status") != ("candidate" if proof else "abstain"):
        raise ValueError("Inconsistent reply")
    return spine, proof


def make_server(folder, custom):
    from mcp.server.fastmcp import FastMCP

    from lcgrt_v3.lean_mesh.service import custom_problem

    p = custom_problem(custom)
    app = FastMCP("Lean local derivation worker", log_level="WARNING")
    cache = {}

    @app.tool()
    def lean_derivation(mode: str = "plan", budget: int = 8) -> dict[str, Any]:
        """Find ground rule IDs in the bound prefix. Candidate only. Replay and check with Lean on the host."""
        if mode in {"loop", "mlp", "linear"} and mode not in cache:
            from .rank import load

            cache[mode] = load(folder, mode)
        return packet(p.prefix, mode, budget, cache.get(mode))

    return app


@asynccontextmanager
async def client(folder, custom):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    args = ["-B", "-m", __name__, str(folder.resolve()), str(custom.resolve())]
    env = {
        k: os.environ[k]
        for k in ("PYTHONPATH", "PYTHONUTF8", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        if k in os.environ
    }
    params = StdioServerParameters(command=sys.executable, args=args, env=env)
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        yield session


async def request(session, p, mode, budget):
    result = await session.call_tool("lean_derivation", arguments={"mode": mode, "budget": budget})
    data = result.structuredContent
    if result.isError or not isinstance(data, dict):
        raise RuntimeError("Derivation request failed")
    spine, proof = reconstruct(p.prefix, mode, budget, data)
    return {"packet": data, "spine": spine, "proof": proof}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("custom", type=Path)
    make_server(**vars(parser.parse_args())).run(transport="stdio")

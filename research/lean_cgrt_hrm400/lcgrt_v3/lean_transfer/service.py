"""Read-only MCP access to earlier local declarations for host-selected statements."""

import argparse
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from lcgrt_v3.lean_guidance.split import digest, problems
from lcgrt_v3.lean_hybrid.pack import pack
from lcgrt_v3.lean_mesh.service import custom_problem
from lcgrt_v3.lean_mesh.train import sha

from .data import query
from .model import MODES, Experts

BUDGET = 800
OPTIONS = (*MODES, "hybrid")
LIMIT = 3


def choose(row, order, budget=BUDGET, limit=LIMIT):
    if (
        type(limit) is not int
        or not 1 <= limit <= LIMIT
        or type(budget) is not int
        or not 2 <= budget <= BUDGET
    ):
        raise ValueError("Invalid local packet budget")
    by_name = {c["name"]: c for c in row["candidates"]}
    if len(set(order)) != len(order) or not set(order) <= by_name.keys():
        raise ValueError("Unexpected local name")
    records = [{"name": n, "source": "local", "signature": by_name[n]["signature"]} for n in order]
    return pack(records, budget, limit)


def shortlist(first, rerank):
    """Rerank the recurrent top three using signature messages, preserving membership."""
    if len(set(first)) != len(first) or len(set(rerank)) != len(rerank) or set(first) != set(rerank):
        raise ValueError("Mismatched nominations")
    selected = set(first[:LIMIT])
    return [name for name in rerank if name in selected] + first[LIMIT:]


def requested(row, orders, mode, additional_only):
    from .additional import projected

    def select(key):
        order = orders[key]
        return projected(row, order) if additional_only else order

    if mode == "hybrid":
        return shortlist(select("trm"), select("graph"))
    return select(mode)


def answer(model, query_row, mode, manifest, budget=BUDGET, limit=LIMIT, target="", additional_only=False):
    if mode not in OPTIONS or len(target) > 4096:
        raise ValueError("Invalid context request")
    row = query_row
    if target:
        row = {**row, "header": "theorem " + row["name"] + " : " + target + " := by"}
    orders = model.orders(row, only=mode)
    order = requested(row, orders, mode, additional_only)
    result = choose(row, order, budget, limit)
    return {"key": row["key"], "header_sha": digest(row["header"]), "model": manifest, "mode": mode, **result}


def registry(folder, custom):
    if custom:
        p = custom_problem(custom)
        return {p.key: query(p)}
    return {k: query(p) for k, p in problems(folder / "panel.json").items()}


def server(folder, custom=None):
    from mcp.server.fastmcp import FastMCP

    statements = registry(folder, custom)
    model = Experts(folder / "weights")
    manifest = sha(folder / "weights/manifest.json")
    app = FastMCP("Lean local premise curation", log_level="WARNING")

    @app.tool()
    def lean_statements() -> dict[str, Any]:
        """List the available theorem IDs and statements."""
        return {"statements": [{"task_id": key, "header": row["header"]} for key, row in statements.items()]}

    @app.tool()
    def local_context(
        task_id: str,
        mode: str = "graph",
        target: str = "",
        byte_limit: int = BUDGET,
        limit: int = LIMIT,
        additional_only: bool = False,
    ) -> dict[str, Any]:
        """Select earlier local declarations. Set additional_only to exclude names visible in the query."""
        if task_id not in statements:
            raise ValueError("Unknown statement")
        return answer(model, statements[task_id], mode, manifest, byte_limit, limit, target, additional_only)

    return app


@asynccontextmanager
async def client(folder, custom=None):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    args = ["-B", "-m", __name__, str(folder.resolve())]
    if custom:
        args += ["--custom", str(custom.resolve())]
    env = {
        k: os.environ[k]
        for k in ("PYTHONPATH", "PYTHONUTF8", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        if k in os.environ
    }
    params = StdioServerParameters(command=sys.executable, args=args, env=env)
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        yield session


async def fetch(session, model, folder, p, mode, additional_only=False):
    result = await session.call_tool(
        "local_context", arguments={"task_id": p.key, "mode": mode, "additional_only": additional_only}
    )
    expected = answer(
        model, query(p), mode, sha(folder / "weights/manifest.json"), additional_only=additional_only
    )
    if result.isError or result.structuredContent != expected:
        raise ValueError("Inconsistent local packet")
    return expected


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("folder", type=Path)
    a.add_argument("--custom", type=Path)
    server(**vars(a.parse_args())).run(transport="stdio")

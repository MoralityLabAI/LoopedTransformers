"""Read-only, host-registered local and imported context over MCP stdio."""

import argparse
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from lcgrt_v3.lean_guidance.split import problems
from lcgrt_v3.lean_mesh.service import custom_problem
from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.lean_transfer.model import Experts

from .policy import MODES, curate
from .project import minimize


def models(folder):
    imports = Experts(folder / "weights")
    if imports.meta["train"] != sha(folder / "fit.jsonl"):
        raise ValueError("Wrong fit file")
    return Experts(folder.parent / "transfer/weights"), imports


def registry(folder, custom=None):
    if custom:
        p = custom_problem(custom)
        return {p.key: p}
    return problems(folder / "panel.json")


def server(folder, custom=None):
    from mcp.server.fastmcp import FastMCP

    cases = registry(folder, custom)
    workers = models(folder)
    app = FastMCP("Lean premise pairs", log_level="WARNING")

    @app.tool()
    def statements() -> dict[str, Any]:
        """List registered statements."""
        return {k: p.header for k, p in cases.items()}

    @app.tool()
    def rule_context(task_id: str, mode: str = "mesh", compact: bool = False) -> dict[str, Any]:
        """Request up to two premises. Compact preserves the fixed host scripts only. Use all for comparisons."""
        if task_id not in cases or mode not in (*MODES, "all"):
            raise ValueError("Unknown task or mode")
        results = curate(cases[task_id], workers)
        if compact:
            results = {m: minimize(cases[task_id], r) for m, r in results.items()}
        return {"key": task_id, "mode": mode, "evidence": results if mode == "all" else results[mode]}

    @app.tool()
    def remaining_goal(task_id: str, target: str, used: list[str], budget: int) -> dict[str, Any]:
        """Return a fresh registered premise for the current goal, within the residual byte allowance."""
        from .feedback import next_hint

        if task_id not in cases:
            raise ValueError("Unknown task")
        return next_hint(cases[task_id], workers, target, used, budget)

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
    async with stdio_client(params) as (reader, writer), ClientSession(reader, writer) as session:
        await session.initialize()
        yield session


async def fetch(session, p, workers, mode, compact=False):
    result = await session.call_tool(
        "rule_context", arguments={"task_id": p.key, "mode": mode, "compact": compact}
    )
    replies = curate(p, workers)
    if compact:
        replies = {m: minimize(p, r) for m, r in replies.items()}
    expected = {"key": p.key, "mode": mode, "evidence": replies if mode == "all" else replies[mode]}
    if result.isError or result.structuredContent != expected:
        raise ValueError("Different MCP result")
    return expected


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--custom", type=Path)
    server(**vars(ap.parse_args())).run(transport="stdio")

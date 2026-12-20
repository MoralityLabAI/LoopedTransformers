"""Serve small parent/local premise packets over stdio. Compile only on the trusted host."""

import argparse
import asyncio
import os
import sys
from pathlib import Path
from typing import Any

from lcgrt_v3.lean_guidance.split import problems, save
from lcgrt_v3.lean_mesh.service import custom_problem
from lcgrt_v3.lean_transfer.data import dump
from lcgrt_v3.lean_transfer.model import Experts
from lcgrt_v3.lean_transfer.plan import bundle

from .parents import packet, propose
from .pointer import Ensemble


def load(folder, custom=None):
    model = Experts(folder.parent / "transfer/weights")
    if custom is not None:
        p = custom_problem(custom)
        return {p.key: p}, model
    return problems(folder / "panel.json"), model


def server(folder, custom=None):
    from mcp.server.fastmcp import FastMCP

    registry, model = load(folder, custom)
    app = FastMCP("Lean import and local context", log_level="WARNING")

    @app.tool()
    def statements() -> dict[str, Any]:
        """Return registered statement IDs and headers."""
        return {k: p.header for k, p in registry.items()}

    @app.tool()
    def context_pair(task_id: str, limit: int = 3) -> dict[str, Any]:
        """Rank parent and local declarations for a registered task. Return at most three hints."""
        if task_id not in registry:
            raise ValueError("Unknown statement")
        return {"key": task_id, **packet(registry[task_id], model, limit)}

    return app


async def prepare(folder, out, keys, custom=None, limit=3):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    registry, model = load(folder, custom)
    pointers = Ensemble(folder)
    if custom and not keys:
        keys = list(registry)
    if not keys or len(keys) != len(set(keys)) or set(keys) - registry.keys():
        raise ValueError("Expected distinct registered IDs")
    args = ["-B", "-m", __spec__.name, str(folder.resolve())]
    if custom:
        args += ["--custom", str(custom.resolve())]
    env = {
        k: os.environ[k]
        for k in ("PYTHONPATH", "PYTHONUTF8", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        if k in os.environ
    }
    params = StdioServerParameters(command=sys.executable, args=args, env=env)
    out.mkdir(exist_ok=False, parents=True)
    records = []
    with (out / "jobs.jsonl").open("x", encoding="utf8", newline="\n") as stream:
        async with stdio_client(params) as (reader, writer), ClientSession(reader, writer) as session:
            await session.initialize()
            for k in keys:
                result = await session.call_tool("context_pair", arguments={"task_id": k, "limit": limit})
                p = registry[k]
                reply = {"key": k, **packet(p, model, limit)}
                if result.isError or result.structuredContent != reply:
                    raise ValueError("Inconsistent MCP response")
                plans = propose(p, reply, pointers)
                job, schedule, _ = bundle(p, {"joined": plans})
                records.append({"packet": reply, "schedule": schedule})
                dump(stream, job)
                print(
                    p.name,
                    reply["evidence_bytes"],
                    [x["name"] for x in reply["packet"]],
                    len(plans),
                    flush=True,
                )
    save(out / "received.json", records)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--custom", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--limit", type=int, choices=(1, 2, 3), default=3)
    ap.add_argument("--keys", nargs="+")
    a = ap.parse_args()
    if a.out:
        asyncio.run(prepare(a.folder, a.out, a.keys, a.custom, a.limit))
    else:
        server(a.folder, a.custom).run(transport="stdio")

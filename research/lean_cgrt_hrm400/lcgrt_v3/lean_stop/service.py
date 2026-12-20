"""Local, read-only MCP. Rank candidate applications under a supplied predicate."""

import argparse
import os
import re
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lcgrt_v3.lean_focus.kernel import digest
from lcgrt_v3.lean_mesh.policy import SAFE
from lcgrt_v3.leandojo_gym.bridge import AntiCheatFilter

from .exact import adaptive
from .train import load, quantize
from .vector import score_grid


def allowed(name):
    return bool(
        isinstance(name, str)
        and len(name) <= 150
        and SAFE.fullmatch(name)
        and not AntiCheatFilter.violation(name)
    )


def terms_in(sig, predicate, locals_):
    """Mine applications of the form N.c f hf with all arguments in scope."""
    args = " ".join(locals_)
    pattern = (
        r"(?<![\w.'])("
        + re.escape(predicate)
        + r"\.[a-zA-Z_][a-zA-Z0-9_']*) "
        + re.escape(args)
        + r"(?=[),\s]|$)"
    )
    return sorted({n for n in re.findall(pattern, sig) if allowed(n)})


def packet(engine, goal, predicate, locals_):
    if not (
        isinstance(goal, str)
        and 0 < len(goal) <= 2048
        and allowed(predicate)
        and 1 <= len(locals_) <= 4
        and all(allowed(v) and "." not in v for v in locals_)
    ):
        raise ValueError("Invalid query")
    index, worker = engine
    ids, x = index.candidates("", goal)
    pos = [
        j for j, i in enumerate(ids) if index.names[i].startswith(predicate + ".") and allowed(index.names[i])
    ]
    if not pos:
        return {"query": digest([goal, predicate, locals_]), "items": [], "decision": None}
    with torch.inference_mode():
        rows = quantize(worker.inputs(torch.from_numpy(x[pos])))
    scores = score_grid(np.asarray(rows, dtype=np.int64))
    order = sorted(range(len(pos)), key=scores.__getitem__, reverse=True)
    trace = adaptive(rows)
    if trace["winner"] is not None and order[0] != trace["winner"]:
        raise ValueError("Rank mismatch")
    items = []
    for j in order[:12]:
        i = ids[pos[j]]
        items.append(
            {
                "name": index.names[i],
                "heads": terms_in(index.types[i], predicate, locals_),
                "source": index.sources[i],
                "signature": digest(index.types[i]),
                "slot": j,
            }
        )
    return {"query": digest([goal, predicate, locals_]), "items": items, "decision": trace, "anchors": rows}


def app(root):
    from mcp.server.fastmcp import FastMCP

    lib, _, models = load(root)
    engine = lib, models["bounded"]
    server = FastMCP("Lean witness search", log_level="WARNING")

    @server.tool()
    def witness_context(goal: str, predicate: str, locals_: list[str]) -> dict[str, Any]:
        """Rank premise names and in-scope witness heads for an existential or its fields."""
        return packet(engine, goal, predicate, locals_)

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

        async def call(**query):
            result = await session.call_tool("witness_context", arguments=query)
            if result.isError or not result.structuredContent:
                raise ValueError("MCP query failed")
            return result.structuredContent

        yield call


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    app(ap.parse_args().root).run(transport="stdio")

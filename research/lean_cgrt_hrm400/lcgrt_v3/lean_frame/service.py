"""Serve proof paths and topological countermodels over stdio."""

import asyncio
import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from lcgrt_v3.lean_order.emit import TAIL
from lcgrt_v3.lean_order.fit import Models
from lcgrt_v3.lean_order.graph import Task
from lcgrt_v3.lean_order.service import call

from .control import Controller
from .engine import IMPORT, run, script
from .finite import extract
from .matrices import matrix_script


def answer(task, workers, ctrl, budget=32, mode="linear"):
    if mode not in ("double", "linear", "single", "narrow", "area", "alternate", "forward", "backward"):
        raise ValueError("Unsupported controller")
    t = Task.read(task)
    result = run(t, workers, mode, budget, ctrl)
    proof = IMPORT + script(t, result, 0) + TAIL if result["status"] != "unknown" else None
    matrix = extract(t, result) if result["status"] == "refuted" else None
    witness = (
        IMPORT.replace("import Reply", "import SmallTable") + matrix_script(t, matrix, 0) + TAIL
        if matrix
        else None
    )
    return {"search": result, "matrix": matrix, "lean": proof, "matrix_lean": witness}


def server(root, weights):
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("Ordered topology proof and countermodel workers", log_level="WARNING")
    workers = Models(weights)
    ctrl = Controller(root, weights)

    @mcp.tool()
    def decide_inclusion(task: list[Any], budget: int = 32, mode: str = "linear") -> dict[str, Any]:
        """Conditional closure/interior inclusion over nested topologies. Task [levels,x,word,y,word,facts]. Compile returned Lean for proof. For refutations, matrix_lean checks the explicit model when available. A miss is unknown."""
        return answer(task, workers, ctrl, budget, mode)

    return mcp


@asynccontextmanager
async def client(root, weights):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=sys.executable,
        args=["-B", "-m", __package__ + ".service", str(root.resolve()), str(weights.resolve())],
        env={
            k: os.environ[k]
            for k in ("PYTHONPATH", "PYTHONUTF8", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
            if k in os.environ
        },
    )
    async with stdio_client(params) as pipes, ClientSession(*pipes) as session:
        await session.initialize()
        yield session


async def request(root, weights, task, budget):
    async with client(root, weights) as session:
        print(json.dumps(await call(session, "decide_inclusion", task=task, budget=budget)))


if __name__ == "__main__":
    root, weights = map(Path, sys.argv[1:3])
    if len(sys.argv) == 3:
        server(root, weights).run(transport="stdio")
    else:
        asyncio.run(
            request(root, weights, json.loads(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 32)
        )

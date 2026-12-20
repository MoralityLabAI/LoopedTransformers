"""One read-only stdio MCP service. Accepts type trees, never commands or proof text."""

import json
import os
import sys
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any

from .host import line
from .index import Index
from .portable import KINDS, Portable

MODES = ("shape", *KINDS, "mesh")
WIDTH = 4


def shortlist(order, mode, used):
    if mode not in MODES:
        raise ValueError("Invalid policy")
    legal = set(order["shape"]) - set(used)
    if mode != "mesh":
        return [a for a in order[mode] if a in legal][:WIDTH]
    # Union nominations, intersecting with in-scope, untried actions before each vote.
    chosen = []
    while len(chosen) < WIDTH and legal:
        start = len(chosen)
        for lane in ("router", "shape", "loop", "dual", "linear"):
            suggestion = next((a for a in order[lane] if a in legal), None)
            if suggestion is not None:
                chosen.append(suggestion)
                legal.remove(suggestion)
            if len(chosen) == WIDTH:
                break
        if start == len(chosen):
            break
    return chosen


class Adviser:
    def __init__(self, root, backend="torch"):
        self.index = Index(root)
        self.backend = backend
        if backend == "torch":
            from .models import Workers

            self.workers = Workers(root)
        else:
            self.workers = Portable(root, backend)

        self.order = lru_cache(maxsize=256)(self._order)

    def _order(self, origin, key):
        return self.workers.rank(self.index.candidates(json.loads(key), origin))

    def respond(self, origin, goal, mode, used):
        if origin not in self.index.scopes and origin != "custom":
            raise ValueError("Not a registered scope")
        if self.backend not in ("torch", "mesh", "router", "shape", *KINDS) or (
            self.backend not in ("torch", "mesh", "router") and mode not in ("shape", self.backend)
        ):
            raise ValueError("Worker not loaded")
        key = line(goal)
        if len(key.encode()) > 60000 or len(used) > 12:
            raise ValueError("Oversize goal or history")
        current = None if origin == "custom" else origin
        out = shortlist(self.order(current, key), mode, [tuple(a) for a in used])
        return {"actions": [list(a) for a in out]}


def server(root, backend="mesh"):
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("Lean import workers", log_level="WARNING")
    adviser = Adviser(root, backend)

    @mcp.tool()
    def premise_actions(origin: str, goal: list[Any], mode: str, used: list[list[str]]) -> dict[str, Any]:
        """Retrieve at most four in-scope apply or rewrite actions for the current goal tree and list of local hypothesis trees. Suggestions require independent Lean checks."""
        return adviser.respond(origin, goal, mode, used)

    return mcp


@asynccontextmanager
async def client(root, backend="torch"):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=sys.executable,
        args=["-B", "-m", __package__ + ".service", str(root.resolve()), backend],
        env={
            k: os.environ[k]
            for k in ("PYTHONPATH", "PYTHONUTF8", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
            if k in os.environ
        },
    )
    async with stdio_client(params) as pipes, ClientSession(*pipes) as session:
        await session.initialize()

        async def fetch(origin, goal, mode, used):
            result = await session.call_tool(
                "premise_actions", arguments={"origin": origin, "goal": goal, "mode": mode, "used": used}
            )
            if result.isError:
                raise RuntimeError(result.content)
            return result.structuredContent

        yield fetch


if __name__ == "__main__":
    server(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "mesh").run(transport="stdio")

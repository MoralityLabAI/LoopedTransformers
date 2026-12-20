"""Local MCP for soft shortlists and review of explicit signed requests."""

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from .diagnostic import prompts_for, resolve
from .fit import Rankers
from .routing import TITLES, cards, confirm, interpret, review


def server(root):
    from mcp.server.fastmcp import FastMCP

    app = FastMCP("Topology reader", log_level="WARNING")
    readers = Rankers(root)

    @app.tool()
    def shortlist(question: list[Any], kind: str = "double") -> dict[str, Any]:
        """Two soft suggestions per slot. Supply [n, [order, chunk, ...], [order, chunk, ...]]."""
        if kind not in ("nearest", "double"):
            raise ValueError("Unknown selector")
        pairs = cards(question, readers, kind)
        return {"pairs": pairs, "meanings": [[TITLES[a], TITLES[b]] for a, b in pairs]}

    @app.tool()
    def check_reading(question: list[Any], chosen: str, confirmed: list[Any]) -> dict[str, Any]:
        """Confirm double-reader choices against a separately supplied signed statement before proof generation."""
        return review(question, readers, chosen, confirmed)

    def choices(question, route):
        if route not in ("all", "nearest", "double", "single", "linear"):
            raise ValueError("Unsupported route")
        return cards(question, readers, "double" if route == "all" else route)

    @app.tool()
    def isolate(question: list[Any], route: str = "double") -> dict[str, Any]:
        """Return prompt pairs. Use time or math for explicit order. Routes are all, nearest, linear, single and double. Cache both answers by slot."""
        return {"prompts": prompts_for(question, choices(question, route), exhaustive=route == "all")}

    @app.tool()
    def reconcile(
        question: list[Any], responses: dict[str, list[str]], confirmed: list[Any], route: str = "double"
    ) -> dict[str, Any]:
        """Withhold proof on option disagreement or mismatch with the independent signed request."""
        labels, flags = resolve(question, choices(question, route), responses, exhaustive=route == "all")
        reading = interpret(question, labels)
        return {"flags": flags, **confirm(reading, None if flags else confirmed)}

    return app


@asynccontextmanager
async def client(root):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    args = ["-B", "-m", __package__ + ".service", str(root.resolve())]
    env = {
        k: os.environ[k]
        for k in ("PYTHONPATH", "PYTHONUTF8", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        if k in os.environ
    }
    params = StdioServerParameters(command=sys.executable, args=args, env=env)
    async with stdio_client(params) as pipe, ClientSession(*pipe) as session:
        await session.initialize()
        yield session


if __name__ == "__main__":
    server(Path(sys.argv[1])).run(transport="stdio")

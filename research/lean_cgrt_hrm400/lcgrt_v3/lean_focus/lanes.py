"""A controller can nominate parts of the type index for more focused inspection."""

import argparse
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from lcgrt_v3.lean_hybrid.pack import pack

from .controller import parse
from .kernel import digest
from .retrieval import BUDGET, LIMIT, Expert, head, rank_shape, validate

LOGIC = "And.intro"


def nominate(expert, goal, lanes):
    validate(goal)
    if (
        not isinstance(lanes, list)
        or not all(isinstance(x, str) for x in lanes)
        or parse("\n".join(lanes)) != lanes
    ):
        raise ValueError("Invalid namespaces")
    ordinary = expert.rank(goal, "hybrid")
    # Always leave a route for conjunctions, including transparent definitions.
    ranked = [expert.lib.names[i] for i in ordinary]
    ranked.insert(1, LOGIC)
    matches = []
    for i in expert.by_head.get(head(goal["shape"]), []):
        n = expert.lib.names[i]
        if i not in expert.eligible.slots:
            continue
        for rank, lane in enumerate(lanes):
            if n == lane or n.startswith(lane + "."):
                score = rank_shape(expert.rules[i], goal) - 0.12 * rank + float(n == lane)
                matches.append((-score, len(n), n))
                break
    promoted = [item[-1] for item in sorted(matches)[:3]]
    order = list(dict.fromkeys(promoted[:1] + ranked[:2] + promoted[1:] + ranked[2:]))
    result = pack([{"name": n, "source": "math"} for n in order], BUDGET, LIMIT, style="names")
    return {
        "query": digest(goal),
        "mode": "hybrid",
        "packet": result["packet"],
        "bytes": result["evidence_bytes"],
    }


def app(root):
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("Directed Lean retrieval", log_level="WARNING")
    expert = Expert(root)

    @server.tool()
    def scoped_context(goal: dict[str, Any], namespaces: list[str]) -> dict[str, Any]:
        """Nominate up to four library prefixes. Returns a bounded shortlist only."""
        return {"lanes": namespaces, "evidence": nominate(expert, goal, namespaces)}

    return server


@asynccontextmanager
async def client(root):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    server = StdioServerParameters(
        command=sys.executable,
        args=["-B", "-m", __name__, str(root.resolve())],
        env={
            k: os.environ[k]
            for k in ("PYTHONPATH", "PYTHONUTF8", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
            if k in os.environ
        },
    )
    async with stdio_client(server) as pipe, ClientSession(*pipe) as s:
        await s.initialize()

        async def ask(goal, lanes):
            r = await s.call_tool("scoped_context", arguments={"goal": goal, "namespaces": lanes})
            if r.isError or not r.structuredContent or r.structuredContent["lanes"] != lanes:
                raise ValueError("No directed MCP response")
            return r.structuredContent["evidence"]

        yield ask


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    app(ap.parse_args().root).run(transport="stdio")

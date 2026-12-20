"""Retrieve only the proof dependencies for one or two selected witnesses over MCP."""

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from .lower import Compiler, selected
from .order import WORDS, describe


def packet(chosen, proof, positions):
    if (
        not isinstance(positions, list)
        or not 1 <= len(positions) <= 2
        or any(type(i) is not int or not 0 <= i < len(chosen) for i in positions)
        or len(set(positions)) != len(positions)
    ):
        raise ValueError("Choose one or two different witness positions")
    compiler = Compiler(proof)
    ts = [chosen[i] for i in positions]
    names = [compiler.witness(t) for t in ts]
    apart = compiler.apart(*ts, *positions) if len(positions) == 2 else None
    steps = []
    for t, (name, _) in compiler.points.items():
        parent, (x, w) = proof[t]
        if parent is None:
            why = {"strict_subset": [WORDS[x], WORDS[w]]}
        else:
            why = {"from": compiler.points[parent][0], "op": x, "argument": WORDS[w]}
        steps.append({"local_name": name, "in_out": describe(t), "reason": why})
    return {
        "positions": positions,
        "local_names": names,
        "steps": steps,
        "order_lemmas": [f"le_{i}_{j}" for i, j in compiler.edges],
        "separation_term": apart,
    }


def server(root):
    from mcp.server.fastmcp import FastMCP

    app = FastMCP("Triple proof context", log_level="WARNING")
    chosen, proof = selected(json.loads((root / "attempt0.json").read_text(encoding="utf8")))

    @app.tool()
    def witness_context(positions: list[int]) -> dict[str, Any]:
        """Trace one or two witnesses (positions 0 to 34) back to strict gaps.
        The two in_out lists are required and excluded words. Empty word means the starting set.
        For a pair, include the relative Lean separation term and the names of its order dependencies."""
        return packet(chosen, proof, positions)

    return app


async def audit(root):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    record = json.loads((root / "attempt0.json").read_text(encoding="utf8"))
    chosen, proof = selected(record)
    params = StdioServerParameters(
        command=sys.executable,
        args=["-B", "-m", __package__ + ".context", str(root.resolve()), "serve"],
        env={
            k: os.environ[k]
            for k in ("PYTHONPATH", "PYTHONUTF8", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
            if k in os.environ
        },
    )
    records = []
    async with stdio_client(params) as pipe, ClientSession(*pipe) as session:
        await session.initialize()
        for indices in [[i] for i in range(len(chosen))] + [[0, 34], [7, 8], [19, 23]]:
            result = await session.call_tool("witness_context", arguments={"positions": indices})
            if result.isError or result.structuredContent != packet(chosen, proof, indices):
                raise ValueError("Wrong context response")
            records.append(result.structuredContent)
        denied = await session.call_tool("witness_context", arguments={"positions": [0, 0]})
        if not denied.isError:
            raise ValueError("Unvalidated request")
    out = {"responses": records, "duplicate_rejected": True}
    dest = root / "contexts.json"
    if dest.exists():
        if json.loads(dest.read_text(encoding="utf8")) != out:
            raise ValueError("Different context trace")
    else:
        with dest.open("x", encoding="utf8") as f:
            json.dump(out, f, indent=2)
    print("Verified queries", len(records), "maximum steps", max(len(r["steps"]) for r in records[:35]))


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    if "serve" in sys.argv[2:]:
        server(folder).run(transport="stdio")
    else:
        asyncio.run(audit(folder))

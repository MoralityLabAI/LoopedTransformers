"""Post hoc structural expert. Join candidate rules by the function under the shared metavariable."""

import argparse
import json
import os
import sys
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from lcgrt_v3.lean_focus.kernel import digest
from lcgrt_v3.lean_focus.retrieval import head, validate

from .binding import registry
from .index import normalize, positions


def match(p, r):
    a, b = head(p), head(r)
    if a == "*":
        return 0.0
    if a == "?":
        return 1.5 if isinstance(r, list) else -1.0
    if a == "%":
        return 1.0 if b.startswith("$") else -2.0
    if b.startswith("$") or b == "*":
        return -0.2
    if a != b:
        return -3.0
    if isinstance(p, str) or isinstance(r, str):
        return 1.0
    return 1.0 + 0.45 * sum(match(x, y) for x, y in zip(p[:0:-1], r[:0:-1]))


def directions(rule, args):
    yield rule, args, ""
    if head(rule) == "Iff" and len(rule) == 3:
        yield rule[1], [*args, rule[2]], "mpr"
        yield rule[2], [*args, rule[1]], "mp"


def rules(root, allowed):
    groups = defaultdict(list)
    with (root / "focus" / "shapes.jsonl").open(encoding="utf8") as f:
        for line in f:
            name, _, (concl, args) = json.loads(line)
            if name not in allowed:
                continue
            for node, obligations, d in directions(concl, args):
                groups[head(node)].append((name, node, obligations, d))
    return groups


def proposals(g, index):
    validate(g)
    facts = {head(f) for f in g["facts"]}
    found = defaultdict(list)
    for n, r, args, d in index.get(head(g["shape"]), ()):
        holes = list(positions(g["shape"], r))
        ops = {head(v) for v in holes if isinstance(v, list)}
        if len(ops) != 1:
            continue
        op = next(iter(ops))
        missing = sum(head(arg) not in facts for arg in args)
        bonus = sum(head(arg) in facts for arg in args)
        s = match(g["shape"], r) - 0.60 * missing + 0.42 * min(1, bonus) - 0.05 * len(args) - 0.006 * len(n)
        found[op].append((s, n, d, repr(normalize(holes[0]))))
    return {op: sorted(group, key=lambda x: (-x[0], x[1], x[2]))[:4] for op, group in found.items()}


def rank(index, goals):
    left, right = [proposals(g, index) for g in goals]
    choices = []
    for op in sorted(left.keys() & right.keys()):
        for x, a, d, u in left[op]:
            for y, b, e, v in right[op]:
                score = x + y + 0.3 * (u == v) - 1.25 * (a == b)
                choices.append((-score, [[a, d], [b, e]]))
    return [p for _, p in sorted(choices)[:8]]


def app(root):
    from mcp.server.fastmcp import FastMCP

    index = rules(root, registry(root))
    server = FastMCP("Witness operator matching", log_level="WARNING")

    @server.tool()
    def operator_pairs(goals: list[dict[str, Any]]) -> dict[str, Any]:
        """Suggest pairs with a common function head at the requested witness position."""
        return {"query": digest(goals), "pairs": rank(index, goals)}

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

        async def ask(goals):
            r = await session.call_tool("operator_pairs", arguments={"goals": goals})
            if r.isError or not r.structuredContent:
                raise ValueError("Missing paired response")
            return r.structuredContent

        yield ask


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    app(ap.parse_args().root).run(transport="stdio")

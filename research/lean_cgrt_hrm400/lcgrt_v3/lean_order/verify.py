"""Replay MCP delivery with no local 27B server required."""

import asyncio
import sys
from pathlib import Path

from .audit import same
from .emit import HEAD, TAIL, theorem
from .examples import verify
from .service import call, client
from .trial import interpret, prompts, read, targets


async def check(root):
    await verify(root)
    registered = read(root, "controller.jsonl")
    panel = targets(root)
    logs = read(root, "paths.jsonl")
    async with client(root) as session:
        for t, record, row in zip(panel, registered, logs, strict=True):
            stage = await call(session, "fronts", task=t)
            if stage["done"] or not same(prompts(t, stage["context"]), record["prompt"]):
                raise ValueError("MCP context mismatch")
            actual = await call(
                session, "prove", task=t, budget=t.dst + 2, mode=interpret(record["raw"]) or "alternate"
            )
            if actual != record["reply"]:
                raise ValueError("Different planning result")
            fast = await call(session, "resolve", task=t, limit=t.dst + 2)
            prior = row["runs"]["single"]
            path = prior["path"]
            if path is not None:
                source = HEAD + theorem(t, tuple((i, tuple(c)) for i, c in path), 0) + TAIL
                expected = {
                    "status": "proved",
                    "route": "single",
                    "expanded": len(prior["steps"]),
                    "path": path,
                    "lean": source,
                }
                if fast != expected:
                    raise ValueError("Different dispatch result")
            elif fast["status"] != "unknown":
                raise ValueError("Short search changed")
    print("Replayed planner contexts, controller proofs and single-state dispatch for", len(panel), "graphs")


if __name__ == "__main__":
    asyncio.run(check(Path(sys.argv[1])))

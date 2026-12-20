"""One MCP call per unique directed obligation. Keep every failed path."""

import asyncio
import json
import sys
from pathlib import Path
from time import perf_counter

from .graph import bfs, targets
from .service import client


async def collect(root):
    async with client(root) as ask:
        with (root / "routes.jsonl").open("x", encoding="utf8") as out:
            for (u, v), groups in targets().items():
                t = perf_counter()
                plans = await ask(u, v)
                elapsed = perf_counter() - t
                for mode, limit in (("bfs8", 8), ("bfs", None)):
                    start = perf_counter()
                    path, cost = bfs(u, v, limit)
                    plans[mode] = {"seconds": perf_counter() - start, "path": path, "nodes": cost}
                for p in plans.values():
                    p["ok"] = bool(p["path"]) and p["path"][-1] == v
                    p.setdefault("nodes", len(p["path"]) - 1)
                print(
                    json.dumps({"start": u, "goal": v, "views": groups, "plans": plans, "rpc": elapsed}),
                    file=out,
                )


if __name__ == "__main__":
    asyncio.run(collect(Path(sys.argv[1])))

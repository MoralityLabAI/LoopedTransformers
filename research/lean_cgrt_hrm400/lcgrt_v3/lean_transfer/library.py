"""Collect external packets once, using the frozen MCP service and byte cap."""

import argparse
import asyncio
import json
from pathlib import Path

from lcgrt_v3.lean_guidance.split import digest, problems
from lcgrt_v3.lean_hybrid import service
from lcgrt_v3.lean_router.collect import BYTE_LIMIT, LIMIT, load


async def collect(root, folder):
    tasks = problems(folder / "dev.json")
    async with service.client(root) as session:
        with (folder / "dev.mcp.jsonl").open("x", encoding="utf8", newline="\n") as out:
            for p in tasks.values():
                args = {
                    "title": p.name,
                    "target": p.header,
                    "variables": [],
                    "mode": "loop",
                    "limit": LIMIT,
                    "byte_limit": BYTE_LIMIT,
                }
                reply = await session.call_tool("typed_premises", arguments=args)
                if reply.isError or not isinstance(reply.structuredContent, dict):
                    raise ValueError("MCP retrieval failed")
                row = {"key": p.key, "source": digest(p.prefix), "info": reply.structuredContent}
                print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
    print("verified external packets", len(load(root, folder, "dev")))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("folder", type=Path)
    asyncio.run(collect(**vars(a.parse_args())))

"""Collect fixed, statement-only evidence through the existing local MCP mesh."""

import argparse
import asyncio
import json
from pathlib import Path

from lcgrt_v3.lean_guidance.split import digest, problems
from lcgrt_v3.lean_hybrid import service
from lcgrt_v3.lean_hybrid.retrieve import rows
from lcgrt_v3.lean_mesh.policy import size
from lcgrt_v3.lean_mesh.train import sha

LIMIT = 6
BYTE_LIMIT = 1600


def validate(entry, task, index, signature):
    if entry["source"] != digest(task.prefix) or entry["key"] != task.key:
        raise ValueError("Wrong declaration")
    info = entry["info"]
    if info["types_sha256"] != signature or info["policy"] != "loop":
        raise ValueError("Different retrieval worker")
    packet = info["packet"]
    if (
        len(packet) > LIMIT
        or size(packet) > BYTE_LIMIT
        or size(packet) != info["evidence_bytes"]
        or len({r["name"] for r in packet}) != len(packet)
    ):
        raise ValueError("Evidence budget")
    for r in packet:
        source, typ = index[r["name"]]
        if r["source"] != source or r.get("signature", typ) != typ:
            raise ValueError("Evidence mismatch")
    return packet


def load(root, folder, tag):
    tasks = problems(folder / (tag + ".json"))
    source = root / "printable.jsonl"
    signature = sha(source)
    index = {k: (s, t) for k, s, t in rows(source)}
    items = (folder / (tag + ".mcp.jsonl")).read_text(encoding="utf8").splitlines()
    return [
        (task, validate(json.loads(line), task, index, signature))
        for task, line in zip(tasks.values(), items, strict=True)
    ]


async def collect(root, folder):
    async with service.client(root) as cli:
        for tag in ("train", "dev"):
            tasks = problems(folder / (tag + ".json"))
            with (folder / (tag + ".mcp.jsonl")).open("x", encoding="utf8", newline="\n") as f:
                for i, p in enumerate(tasks.values()):
                    args = {
                        "title": p.name,
                        "target": p.header,
                        "variables": [],
                        "mode": "loop",
                        "limit": LIMIT,
                        "byte_limit": BYTE_LIMIT,
                    }
                    res = await cli.call_tool("typed_premises", arguments=args)
                    if res.isError or not isinstance(res.structuredContent, dict):
                        raise ValueError("MCP retrieval failed")
                    entry = {"key": p.key, "source": digest(p.prefix), "info": res.structuredContent}
                    print(json.dumps(entry, ensure_ascii=False), file=f, flush=True)
                    if (i + 1) % 50 == 0:
                        print(tag, i + 1, flush=True)
            print(tag, "collected", len(tasks), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("folder", type=Path)
    asyncio.run(collect(**vars(a.parse_args())))

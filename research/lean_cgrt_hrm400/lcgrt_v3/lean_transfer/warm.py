"""Measure a persistent local stdio session separately from cold startup and Lean."""

import argparse
import asyncio
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from lcgrt_v3.lean_guidance.split import problems, save
from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.lean_router.split import read

from .data import query
from .model import Experts
from .service import answer, client

POLICIES = ("lexical", "trm", "graph", "hybrid")


def sequence(tasks):
    for i, p in enumerate(tasks):
        k = i % len(POLICIES)
        for mode in POLICIES[k:] + POLICIES[:k]:
            yield p, mode


def summary(data):
    result = {}
    for m in POLICIES:
        times = sorted(row["ns"] for row in data if row["mode"] == m)
        result[m] = {"count": len(times), "median_ms": median(times) / 1e6, "max_ms": times[-1] / 1e6}
    return result


def audit(folder):
    data = read(folder / "warm.json")
    model = Experts(folder / "weights")
    tasks = problems(folder / "panel.json")
    checksum = sha(folder / "weights/manifest.json")
    for (p, mode), saved in zip(sequence(tasks.values()), data["requests"], strict=True):
        if (
            saved["key"] != p.key
            or saved["mode"] != mode
            or saved["ns"] <= 0
            or saved["reply"] != answer(model, query(p), mode, checksum, additional_only=True)
        ):
            raise ValueError("Unexpected warm reply")
    if data["stats"] != summary(data["requests"]) or data["startup_ns"] <= 0:
        raise ValueError("Inconsistent measurements")
    print(data["stats"])


async def run(folder):
    tasks = problems(folder / "panel.json")
    started = perf_counter_ns()
    data = []
    async with client(folder) as session:
        startup = perf_counter_ns() - started
        first = next(iter(tasks.values()))
        for mode in POLICIES:
            reply = await session.call_tool(
                "local_context", arguments={"task_id": first.key, "mode": mode, "additional_only": True}
            )
            if reply.isError:
                raise ValueError("Warmup failed")
        for p, mode in sequence(tasks.values()):
            t0 = perf_counter_ns()
            reply = await session.call_tool(
                "local_context", arguments={"task_id": p.key, "mode": mode, "additional_only": True}
            )
            elapsed = perf_counter_ns() - t0
            if reply.isError:
                raise ValueError("MCP failure")
            data.append({"key": p.key, "mode": mode, "ns": elapsed, "reply": reply.structuredContent})
    save(folder / "warm.json", {"startup_ns": startup, "requests": data, "stats": summary(data)})
    audit(folder)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("folder", type=Path)
    asyncio.run(run(a.parse_args().folder))

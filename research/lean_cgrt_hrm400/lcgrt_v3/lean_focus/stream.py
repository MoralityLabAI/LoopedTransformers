"""Pull one theorem name only when its Lean attempt reaches the front of the queue."""

import argparse
import os
import sys
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from typing import Any

from lcgrt_v3.lean_mesh.policy import size

from .kernel import digest, encode
from .retrieval import Expert, check_reply
from .search import check_record, method, view

CAP = 4
BYTE_LIMIT = 200


def select(reply, index):
    if type(index) != int or not 0 <= index < CAP:
        raise ValueError("Invalid index")
    packet = reply["packet"][:CAP]
    capacity = next((i for i, a in enumerate(packet) if size([a]) > BYTE_LIMIT), len(packet))
    item = packet[:capacity][index : index + 1]
    return {
        "i": index,
        "count": capacity,
        "item": {"query": reply["query"], "mode": reply["mode"], "packet": item, "bytes": size(item)},
    }


def app(root):
    import json

    from mcp.server.fastmcp import FastMCP

    server = FastMCP("Incremental Lean hints", log_level="WARNING")
    expert = Expert(root)

    @lru_cache(maxsize=64)
    def context(text, mode):
        return expert.context(json.loads(text), mode)

    @server.tool()
    def next_name(goal: dict[str, Any], mode: str, index: int) -> dict[str, Any]:
        """Return one name at rank index, the number of available slots up to four and the query digest."""
        return select(context(encode(goal), mode), index)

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

        async def call(goal, mode, i):
            result = await session.call_tool("next_name", arguments={"goal": goal, "mode": mode, "index": i})
            if result.isError or not result.structuredContent:
                raise ValueError("Missing MCP result")
            return result.structuredContent

        yield call


async def execute(task, mode, donor, attempt, fetch, allowed):
    started = perf_counter()
    traces = []
    requests = []
    active = []
    algorithm = method(mode)
    received = {}

    def step(path):
        r = attempt(task, path)
        check_record(task, r, path)
        traces.append(r)
        if r["status"] == "open":
            states = r["result"]["targets"]
            penalty = 3 * any("?" in x["target"] for x in states) + min(len(states) - 1, 3)
            active.append(
                {"path": path, "goal": states[0], "i": 0, "count": CAP, "cost": cost, "penalty": penalty}
            )
        return r

    cost = 0
    last = step(())
    while active and len(traces) <= CAP and len(requests) < CAP and last["status"] != "solved":
        b = min(active, key=lambda x: (x["cost"] + 2 * x["i"] + 1 + x["penalty"], -len(x["path"])))
        g = view(mode, b["path"], b["goal"], traces[0]["result"]["targets"][0], donor)
        i = b["i"]
        t = perf_counter()
        reply = await fetch(g, algorithm, i)
        requests.append({"path": list(b["path"]), "goal": g, "result": reply, "seconds": perf_counter() - t})
        n = reply["count"]
        if (
            reply["i"] != i
            or type(n) != int
            or not 0 <= n <= CAP
            or (i and n != b["count"])
            or reply["item"]["bytes"] > BYTE_LIMIT
        ):
            raise ValueError("Malformed cursor")
        names = check_reply(g, algorithm, reply["item"], allowed)
        if len(names) != int(i < n):
            raise ValueError("Missing or extra name")
        identity = (digest(g), i)
        if received.setdefault(identity, reply) != reply:
            raise ValueError("Inconsistent ranking")
        if i + 1 >= n:
            active.remove(b)
        b["i"] = i + 1
        b["count"] = n
        if names:
            path = (*b["path"], names[0])
            if any(list(path) == r["path"] for r in traces):
                raise ValueError("Repeated path")
            cost = b["cost"] + 2 * i + 1
            last = step(path)
    return {
        "key": task["key"],
        "mode": mode,
        "requests": requests,
        "traces": traces,
        "winner": last["path"] if last["status"] == "solved" else None,
        "seconds": perf_counter() - started,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    app(ap.parse_args().root).run(transport="stdio")

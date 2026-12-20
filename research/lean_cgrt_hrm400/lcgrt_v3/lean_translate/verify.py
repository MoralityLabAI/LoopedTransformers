"""Check both review paths over local stdio with saved 27B replies."""

import asyncio
import json
import sys
from pathlib import Path

from lcgrt_v3.lean_profile.service import reply

from .audit import check_data
from .replay import load
from .service import client


async def verify(root):
    records = {(r["id"], r["arm"]): r for r in load(root, "trial")}
    diagnostic = {(r["id"], r["arm"]): r for r in load(root, "diagnostic")}
    cases = {r["id"]: r for r in load(root, "retry_cases")}
    accepted = stable = 0
    async with client(root) as session:

        async def call(name, **args):
            r = await session.call_tool(name, arguments=args)
            if r.isError:
                raise ValueError(r.content)
            return r.structuredContent

        for t in check_data():
            q = t["input"]
            n = t["id"]
            for kind in ("nearest", "double"):
                res = await call("shortlist", question=q, kind=kind)
                if res["pairs"] != records[n, kind]["pairs"]:
                    raise ValueError("MCP shortlist changed")
            r = records[n, "double"]
            ans = await call("check_reading", question=q, chosen=r["raw"], confirmed=t["expected"])
            want = reply(t["expected"]) if ans["reading"] == t["expected"] else None
            if ans["answer"] != want:
                raise ValueError("Missing or misdirected answer")
            accepted += int(want is not None)
            prompts = (await call("isolate", question=q))["prompts"]
            responses = {}
            for item, pair in prompts.items():
                rows = [diagnostic[item, arm] for arm in ("forward", "backward")]
                if pair != [row["prompt"] for row in rows]:
                    raise ValueError("Isolated prompts changed")
                responses[item] = [row["raw"] for row in rows]
            res = await call("reconcile", question=q, responses=responses, confirmed=t["expected"])
            case = cases[n]
            reading = case["results"]["isolated"]["request"]
            if res["reading"] != reading or res["flags"] != case["flags"]:
                raise ValueError("Different reconstruction")
            want = reply(t["expected"]) if reading == t["expected"] and not case["flags"] else None
            if res["answer"] != want:
                raise ValueError("Improper release")
            stable += int(want is not None)
        explicit = {(r["slot"], r["index"]): r for r in load(root, "explicit")}
        released = 0
        for t in load(root, "explicit_cases"):
            q = t["input"]
            prompts = (await call("isolate", question=q))["prompts"]
            responses = {}
            for slot, pair in prompts.items():
                rows = [explicit[slot, j] for j in range(2)]
                if [r["prompt"] for r in rows] != pair or slot.startswith("order:"):
                    raise ValueError("Explicit order was not preserved")
                responses[slot] = [r["raw"] for r in rows]
            result = await call("reconcile", question=q, responses=responses, confirmed=t["expected"])
            wanted = t["runs"]["isolated"]["request"]
            ok = wanted == t["expected"] and not t["flags"]
            if result != {"flags": t["flags"], "reading": wanted, "answer": reply(wanted) if ok else None}:
                raise ValueError("Explicit confirmation mismatch")
            released += int(ok)
        print("Explicit-order answers confirmed:", released)
        explicit.update({(r["slot"], r["index"]): r for r in load(root, "extra")})
        costs = json.loads((root / "costs.json").read_text())
        for route in ("nearest", "linear", "single", "double", "all"):
            cached = set()
            accepted_route = 0
            for t, case in zip(load(root, "explicit_cases"), costs[route]["cases"], strict=True):
                args = {"question": t["input"], "route": route}
                pair_map = (await call("isolate", **args))["prompts"]
                responses = {}
                for s, msg in pair_map.items():
                    if msg != [explicit[s, i]["prompt"] for i in (0, 1)]:
                        raise ValueError("Route prompt changed")
                    cached.add(s)
                    responses[s] = [explicit[s, i]["raw"] for i in (0, 1)]
                result = await call("reconcile", **args, responses=responses, confirmed=t["expected"])
                wanted = case["request"]
                ok = wanted == t["expected"] and not case["flags"]
                if result != {
                    "flags": case["flags"],
                    "reading": wanted,
                    "answer": reply(wanted) if ok else None,
                }:
                    raise ValueError("Route decision changed")
                accepted_route += int(ok)
            if 2 * len(cached) != costs[route]["calls"]:
                raise ValueError("Call budget mismatch")
            print(route, 2 * len(cached), accepted_route)
        invalid = await session.call_tool(
            "shortlist", arguments={"question": [1, ["time", "close at level 2"], ["math", "keep"]]}
        )
        if not invalid.isError:
            raise ValueError("Missing range validation")
    print(
        len(cases),
        "questions verified,",
        accepted,
        "confirmed readings,",
        stable,
        "stable and confirmed readings",
    )


if __name__ == "__main__":
    asyncio.run(verify(Path(sys.argv[1])))

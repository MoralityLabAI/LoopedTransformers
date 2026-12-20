"""Run a short, adaptive sequence of attempts over actual or cached Lean responses."""

import asyncio
import json
import sys
from pathlib import Path

from ..lean_reprove.host import kernel, line, save
from ..lean_reprove.search import Ledger, require
from ..lean_reprove.solve import IDENTIFIER, read_cases, verify_proofs
from .programs import GUIDED, LANES, evidence, run_lane, telemetry
from .scheduler import observe
from .service import client


def decode(reply, history):
    lane = reply["route"]
    require(lane in LANES and lane not in {r[0] for r in history})
    hints = reply["context"]
    require(isinstance(hints, list) and (not hints or lane in GUIDED))
    require(
        len(hints) <= 4
        and all(
            isinstance(v, list)
            and len(v) == 2
            and v[0] == "hint"
            and isinstance(v[1], str)
            and 0 < len(v[1]) <= 150
            for v in hints
        )
    )
    require(len({v[1] for v in hints}) == len(hints))
    return lane, ((lane, "dispatch"), *(tuple(v) for v in hints))


async def play(ledger, policy, local=None, remote=None, budget=3):
    require(1 <= budget <= len(LANES))
    initial = ledger.get([()])[0]
    require(initial["status"] != "failed")
    result = {
        "winner": [] if initial["status"] == "solved" else None,
        "routes": [],
        "history": [],
        "reply_bytes": 0,
        **telemetry(ledger, [()]),
    }
    for _ in range(budget):
        if result["winner"] is not None:
            break
        args = (ledger.p["origin"], initial["goals"][0], policy, result["history"])
        pick = local.dispatch(*args) if local else None
        if remote:
            reply = await remote[0](*args)
            if pick:
                require(reply == pick)
            pick = reply
        require(pick is not None)
        result["reply_bytes"] += evidence(pick)
        lane, path = decode(pick, result["history"])
        result["routes"].append(lane)
        if lane == "loop":
            entry = await run_lane(
                ledger, lane, local.agent if local else None, None, remote[1] if remote else None
            )
            result["reply_bytes"] += entry["bytes"]
        else:
            r = ledger.get([path])[0]
            entry = {**telemetry(ledger, [path]), "winner": path if r["status"] == "solved" else None}
        for k in ("beats", "ns", "checks", "open"):
            result[k] += entry[k]
        result["winner"] = entry["winner"]
        if entry["winner"] is None:
            result["history"].append(observe(lane, entry))
    return result


def script(name, path):
    require(IDENTIFIER.fullmatch(name))
    data = line([{"method": m, "lemmaName": n} for m, n in path])
    literal = json.dumps(data, ensure_ascii=False)
    return (
        f"run_cmd confirm `{name} `proofOf{name} {literal}\n"
        f"example : {name} := proofOf{name}\n#print axioms proofOf{name}\n\n"
    )


async def solve(root, modules, goals, out, policy, budget=3):
    require(IDENTIFIER.fullmatch(goals.stem))
    out.mkdir(parents=True, exist_ok=True)
    body = [
        f"import {goals.stem}\nimport Confirm\nopen Dispatch\nset_option maxHeartbeats 1000000\nset_option Elab.async false\n\n"
    ]
    records = []
    async with client(root) as remote:
        with kernel(modules) as check:
            for p in read_cases(goals):
                ledger = Ledger(p, check)
                trial = await play(ledger, policy, remote=remote, budget=budget)
                if trial["winner"] is not None:
                    body.append(script(p["target"], trial["winner"]))
                print(p["target"], trial["routes"], line(trial["winner"]), flush=True)
                records.append(
                    {
                        "target": p["target"],
                        "policy": policy,
                        "search": trial,
                        "checked": list(ledger.data.items()),
                    }
                )
    save(out / "Solutions.lean", "".join(body))
    # Timing belongs to a run. Persist a stable replay log separately.
    for r in records:
        r["search"].pop("ns")
        for _, v in r["checked"]:
            v.pop("ns")
    save(out / "solutions.jsonl", "".join(line(r) + "\n" for r in records))


if __name__ == "__main__":
    if sys.argv[1] == "check":
        verify_proofs(Path(sys.argv[2]))
    else:
        asyncio.run(
            solve(
                *(Path(s) for s in sys.argv[1:5]), sys.argv[5], int(sys.argv[6]) if len(sys.argv) > 6 else 3
            )
        )

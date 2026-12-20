"""Recreate every search from the saved ledger and query the live controller."""

import asyncio
import sys
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

from ..lean_reprove.host import digest, line, save
from ..lean_reprove.search import Ledger, require
from .learn import verify_freeze
from .programs import CONTROLS, LANES, cases, evaluate, freeze, path_for, read
from .scheduler import Scheduler
from .service import client
from .solve import play

POLICIES = ("static", "single", "dual")
LIMITS = (500000, 2500000, 10000000)
AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def ledger_for(p, r):
    require(p["target"] == r["name"] and p["origin"] == r["origin"])
    saved = {freeze(path): out for path, out in r["checked"]}
    require(len(saved) == len(r["checked"]) and () in saved)
    for path, v in saved.items():
        require(all(type(v[k]) is int and v[k] >= 0 for k in ("beats", "ns")))
        if v["status"] == "solved":
            require(set(v["axioms"]) <= AXIOMS)
        if v["status"] == "blocked":
            require(not path and v["collision"] and not v["moduleLoaded"])
        if v.get("error"):
            require(v["status"] == "failed")

    def check(q, paths):
        require(q == p)
        return [saved[freeze(path)] for path in paths]

    return check


def summarize(rows):
    return {
        "solved": sum(a["solved"] for a in rows),
        "raw": sum(a["beats"] for a in rows),
        "ns": sum(a["ns"] for a in rows),
        "checks": sum(a["checks"] for a in rows),
        "by_slot": [sum(a["solved"] and len(a["routes"]) <= j for a in rows) for j in (1, 2, 3)],
        "within": {str(b): sum(a["solved"] and a["beats"] <= b for a in rows) for b in LIMITS},
        "replies": sum(a.get("reply_bytes", 0) for a in rows),
        "first": dict(Counter(a["routes"][0] for a in rows if a["routes"])),
        "last_win": dict(Counter(a["routes"][-1] for a in rows if a["routes"] and a["solved"])),
    }


def compare(rows, c, b):
    wins, losses = [], []
    pairs = Counter()
    for r in rows:
        diff = int(r[c]["solved"]) - int(r[b]["solved"])
        pairs[r["origin"]] += diff
        if diff == 1:
            wins.append(r["name"])
        elif diff == -1:
            losses.append(r["name"])
    return {"up": wins, "down": losses, "module_delta": {m: v for m, v in pairs.items() if v}}


def solo(lane, entry, initial):
    out = {k: initial[k] + entry.get(k, 0) for k in ("beats", "ns")}
    return {
        **out,
        "checks": entry.get("checks", 0) + 1,
        "solved": initial["status"] == "solved" or entry.get("winner") is not None,
        "routes": [lane] if entry else [],
    }


async def score_split(root, split, local, remote):
    panel = cases(root, split)
    manifest = read(root / (split + ".json"))
    require([p["target"] for p in panel] == manifest["targets"])
    if split == "eval":
        require(manifest["pins"]["freeze.json"] == verify_freeze(root))
    names = LANES + (CONTROLS if split == "eval" else ())
    controls = ["program_" + k for k in names]
    stats = []
    decisions = []
    hashes = []
    for i, p in enumerate(panel):
        src = path_for(root, split, i)
        r = read(src)
        hashes.append(digest(src))
        check = ledger_for(p, r)
        fresh = await evaluate(p, check, local.agent, split == "eval")
        require(line(fresh) == line(r))
        initial = check(p, [()])[0]
        example = {"name": p["target"], "origin": p["origin"], "status": initial["status"]}
        for j, k in enumerate(names):
            example[controls[j]] = solo(k, r["programs"].get(k, {}), initial)
        for k in POLICIES:
            if initial["status"] == "blocked":
                example[k] = solo(k, {}, initial)
                continue
            trial = await play(Ledger(p, check), k, local, remote if k == "dual" else None)
            trial["solved"] = trial["winner"] is not None
            example[k] = trial
            if trial["solved"]:
                require(check(p, [trial["winner"]])[0]["status"] == "solved")
        stats.append(example)
        decisions.append(line(example))
        if (i + 1) % 32 == 0:
            print(split, i + 1, flush=True)
    save(root / (split + "-hashes.json"), line(hashes) + "\n")
    save(root / (split + "-decisions.jsonl"), "\n".join(decisions) + "\n")
    if split == "eval":
        paired = [
            {
                "case_id": r["name"],
                "cluster_id": r["origin"],
                "candidate": int(r["dual"]["solved"]),
                "baseline": int(r["static"]["solved"]),
            }
            for r in stats
        ]
        save(root / "paired.jsonl", "".join(line(a) + "\n" for a in paired))
    totals = {k: summarize([r[k] for r in stats]) for k in controls + list(POLICIES)}
    result = {
        "n": len(panel),
        "clusters": len({r["origin"] for r in stats}),
        "blocked": [r["name"] for r in stats if r["status"] == "blocked"],
        "immediate": [r["name"] for r in stats if r["status"] == "solved"],
        "union": sum(any(r["program_" + k]["solved"] for k in LANES) for r in stats),
        "all_controls": sum(any(r[k]["solved"] for k in controls) for r in stats),
        "totals": totals,
        "vs_static": compare(stats, "dual", "static"),
        "vs_loop": compare(stats, "dual", "program_loop"),
    }
    save(root / (split + "-report.json"), line(result) + "\n")
    print(split, len(panel), result["union"], [(k, totals[k]["solved"]) for k in totals])


async def audit(root, live):
    local = Scheduler(root)
    verify_freeze(root)
    await score_split(root, "train", local, None)
    async with client(root) if live else nullcontext() as remote:
        await score_split(root, "eval", local, remote)
    if live:
        save(
            root / "mcp.json",
            line(
                {
                    "policy": "dual",
                    "decisions_sha256": digest(root / "eval-decisions.jsonl"),
                    "freeze_sha256": digest(root / "freeze.json"),
                }
            )
            + "\n",
        )


if __name__ == "__main__":
    asyncio.run(audit(Path(sys.argv[1]), "live" in sys.argv[2:]))

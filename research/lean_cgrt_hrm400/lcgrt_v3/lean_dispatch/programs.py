"""Bounded proof programs with a shared ledger. No target name goes to the retriever."""

import asyncio
import json
import sys
from collections import defaultdict
from pathlib import Path

from ..lean_reprove.host import digest, kernel, line, rows, save
from ..lean_reprove.search import Ledger, key, panel, require, search
from ..lean_reprove.service import Adviser, shortlist

PLAIN = ("clean", "ext", "split", "logic", "auto")
GUIDED = ("guide", "point", "derive", "bridge")
LANES = PLAIN + GUIDED + ("loop",)
CONTROLS = ("dual", "mesh")


def cases(root, split):
    dev = panel(root)
    if split == "train":
        return dev
    require(split == "eval")
    excluded = {r["origin"] for r in dev} | {
        "Mathlib.Data.Set.Subset",
        "Mathlib.Topology.Compactness.Compact",
    }
    groups = defaultdict(list)
    for p in rows(root / "types.jsonl"):
        if p["origin"] not in excluded:
            groups[p["origin"]].append(p)
    chosen = [
        p for m in sorted(groups) for p in sorted(groups[m], key=lambda p: key("dispatch/" + p["target"]))[:8]
    ]
    require(len(groups) == 51 and len(chosen) == len({p["target"] for p in chosen}) == 208)
    return chosen


def context(order, lane):
    if lane in PLAIN:
        return []
    require(lane in GUIDED)
    # Intersect with the requested action type before taking each worker's vote.
    apps = lane in ("derive", "bridge")
    choices = {}
    for mode, pairs in order.items():
        seen = set()
        choices[mode] = []
        for op, n in pairs:
            if (not apps or op == "apply") and n not in seen:
                choices[mode].append(("hint", n))
                seen.add(n)
    return shortlist(choices, "mesh", [])


def program(order, lane):
    return ((lane, "dispatch"), *context(order, lane))


def freeze(path):
    return tuple(tuple(a) for a in path)


def evidence(reply):
    return len(line(reply).encode())


def telemetry(ledger, paths):
    results = [ledger.data[freeze(p)] for p in paths]
    return {k: sum(r[k] for r in results) for k in ("ns", "beats")} | {
        "open": sum(r["status"] == "open" for r in results),
        "checks": len(results),
    }


async def run_lane(ledger, lane, adviser, order, remote=None):
    if lane in PLAIN + GUIDED:
        path = program(order, lane)
        r = ledger.get([path])[0]
        return {
            **telemetry(ledger, [path]),
            "bytes": evidence({"route": lane, "context": path[1:]}),
            "winner": path if r["status"] == "solved" else None,
        }
    require(lane in ("loop", *CONTROLS))
    attempt = await search(ledger, lane, adviser, remote)
    paths = [(*freeze(r["at"]), tuple(a)) for r in attempt["rounds"] for a in r["actions"]]
    return {**telemetry(ledger, paths), "bytes": sum(r["bytes"] for r in attempt["rounds"]), **attempt}


async def evaluate(p, check, adviser, controls):
    ledger = Ledger(p, check)
    initial = check(p, [()])[0]
    require(initial["status"] in ("open", "solved", "blocked"))
    ledger.data[()] = initial
    if initial["status"] == "blocked":
        require(initial["collision"] and not initial["moduleLoaded"] and p["target"].endswith(".congr_simp"))
    record = {"name": p["target"], "origin": p["origin"], "programs": {}}
    if initial["status"] == "open":
        order = adviser.order(p["origin"], line(initial["goals"][0]))
        record["context"] = {k: context(order, k) for k in GUIDED}
        for lane in LANES + (CONTROLS if controls else ()):
            record["programs"][lane] = await run_lane(ledger, lane, adviser, order)
    return {**record, "checked": list(ledger.data.items())}


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def path_for(root, split, i):
    return root / split / f"{i:03d}.json"


def strip_times(record):
    for r in record["programs"].values():
        r.pop("ns")
    for _, r in record["checked"]:
        r.pop("ns")
    return record


async def collect(root, modules, split, recheck=False):
    plan = cases(root, split)
    (root / split).mkdir(exist_ok=True)
    hashes = {k: digest(root / k) for k in ("portable.json", "types.jsonl")}
    hashes.update(
        {
            f.name: digest(f)
            for f in [
                Path(__file__),
                modules / "Server.lean",
                modules / "Dispatch.lean",
                modules / "Engine.lean",
            ]
        }
    )
    if split == "eval":
        from .learn import verify_freeze

        hashes["freeze.json"] = verify_freeze(root)
    save(root / (split + ".json"), line({"pins": hashes, "targets": [p["target"] for p in plan]}) + "\n")
    agent = Adviser(root, "mesh")
    with kernel(modules) as check:
        for i, p in enumerate(plan):
            dest = path_for(root, split, i)
            if not recheck and dest.exists():
                require(read(dest)["name"] == p["target"])
                continue
            rec = await evaluate(p, check, agent, split == "eval")
            if dest.exists():
                require(strip_times(read(dest)) == strip_times(rec))
            else:
                save(dest, line(rec) + "\n")
            if (i + 1) % 8 == 0:
                print(i + 1, flush=True)


if __name__ == "__main__":
    asyncio.run(collect(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], "recheck" in sys.argv[4:]))

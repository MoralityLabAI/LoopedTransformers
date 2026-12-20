"""Search with a shared kernel cache and private per-policy frontiers."""

import asyncio
import sys
from collections import defaultdict
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path

from .host import digest, kernel, line, rows, save
from .service import MODES, Adviser, client


def require(ok):
    if not ok:
        raise ValueError("Trial validation failed")


def key(text):
    return sha256(text.encode()).hexdigest()


def panel(root):
    grouped = defaultdict(list)
    for p in rows(root / "types.jsonl"):
        if p["origin"] not in {"Mathlib.Data.Set.Subset", "Mathlib.Topology.Compactness.Compact"}:
            grouped[p["origin"]].append(p)
    mods = sorted((m for m, g in grouped.items() if len(g) >= 8), key=lambda m: key("module9/" + m))
    chosen = [p for m in mods[:32] for p in sorted(grouped[m], key=lambda p: key("goal9/" + p["target"]))[:6]]
    require(len(chosen) == len({p["target"] for p in chosen}) == 192)
    return chosen


class Ledger:
    def __init__(self, p, check):
        self.p = p
        self.check = check
        self.data = {}

    def get(self, paths):
        missing = [p for p in paths if p not in self.data]
        if missing:
            found = self.check(self.p, missing)
            for path, r in zip(missing, found, strict=True):
                require(r["status"] in ("solved", "open", "failed"))
                if r["status"] == "solved":
                    require(set(r["axioms"]) <= {"propext", "Classical.choice", "Quot.sound"})
                self.data[path] = r
        return [self.data[p] for p in paths]


async def search(ledger, mode, adviser, remote=None):
    initial = ledger.get([()])[0]
    require(initial["status"] != "failed")
    result = {"rounds": [], "winner": [] if initial["status"] == "solved" else None}
    if result["winner"] is not None:
        return result
    # Stack entries keep the original parent available for backtracking.
    stack = [((), initial["goals"], frozenset())]
    tried = defaultdict(list)
    while stack and len(result["rounds"]) < 3:
        path, goals, ancestors = stack.pop()
        origin = ledger.p["origin"]
        seen = tried[path]
        local = adviser.respond(origin, goals[0], mode, seen) if adviser is not None else None
        if remote is not None:
            reply = await remote(origin, goals[0], mode, seen)
            if local is not None:
                require(line(reply) == line(local))
        else:
            reply = local
        require(isinstance(reply, dict) and isinstance(reply.get("actions"), list))
        actions = [tuple(a) for a in reply["actions"]]
        require(
            all(
                len(a) == 2
                and a[0] in ("apply", "simp", "back")
                and isinstance(a[1], str)
                and 0 < len(a[1]) <= 150
                for a in actions
            )
        )
        if not actions:
            continue
        require(not set(seen) & set(actions) and len(actions) == len(set(actions)) <= 4)
        seen.extend(actions)
        branches = [path + (a,) for a in actions]
        got = ledger.get(branches)
        result["rounds"].append({"at": path, "actions": actions, "bytes": len(line(reply).encode())})
        if len(actions) == 4:
            stack.append((path, goals, ancestors))
        children = []
        history = ancestors | {line(goals)}
        for rank, (branch, r) in enumerate(zip(branches, got, strict=True)):
            if r["status"] == "solved":
                result["winner"] = branch
                return result
            if r["status"] != "open" or line(r["goals"]) in history:
                continue
            weight = sum(len(line(g[0])) + 60 for g in r["goals"])
            children.append((weight, rank, branch, r["goals"]))
        for _, _, branch, child in sorted(children, reverse=True):
            stack.append((branch, child, history))
    return result


async def trial(root, modules, live=False, rerun=False):
    manifest = {
        k: digest(root / k) for k in ("types.jsonl", "workers.json", "scopes.jsonl", "signatures.jsonl")
    }
    manifest.update({k: digest(Path(__file__).with_name(k)) for k in ("PLAN.md", "registration.json")})
    require(manifest["PLAN.md"] == "cb30a97c766577664fe5a133cdb15a4b4278783dfb841a2ba6aced81d5214636")
    cases = panel(root)
    save(root / "manifest.json", line({**manifest, "names": [p["target"] for p in cases]}) + "\n")
    trials = root / "cases"
    trials.mkdir(exist_ok=True)
    adviser = Adviser(root)
    async with client(root) if live else nullcontext() as remote:
        with kernel(modules) as check:
            for i, p in enumerate(cases):
                dest = trials / f"{i:03d}.json"
                if dest.exists() and not rerun:
                    continue
                ledger = Ledger(p, check)
                outcomes = {}
                for k in MODES:
                    outcomes[k] = await search(ledger, k, adviser, remote if k == "mesh" else None)
                data = {
                    "name": p["target"],
                    "origin": p["origin"],
                    "checked": list(ledger.data.items()),
                    "policies": outcomes,
                }
                save(dest, line(data) + "\n")
                if (i + 1) % 12 == 0:
                    print(i + 1, flush=True)


if __name__ == "__main__":
    asyncio.run(trial(Path(sys.argv[1]), Path(sys.argv[2]), "live" in sys.argv[3:], "rerun" in sys.argv[3:]))

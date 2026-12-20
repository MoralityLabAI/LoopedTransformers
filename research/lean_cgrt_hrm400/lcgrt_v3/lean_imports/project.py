"""Minimize the typed context for the fixed host policy, preserving each script exactly."""

import argparse
import asyncio
from itertools import product
from pathlib import Path

from lcgrt_v3.lean_guidance.split import problems
from lcgrt_v3.lean_mesh.policy import size
from lcgrt_v3.lean_transfer.assess import document
from lcgrt_v3.lean_transfer.data import read_lines
from lcgrt_v3.lean_transfer.plan import bundle

from .policy import MODES, strategy


def minimize(p, reply):
    reference = strategy(p, reply)
    packet = reply["packet"]
    available = [(False, True) if "signature" in x else (False,) for x in packet]
    feasible = []
    for flags in product(*available):
        sub = [
            x if keep else {k: v for k, v in x.items() if k != "signature"}
            for x, keep in zip(packet, flags, strict=True)
        ]
        option = {"packet": sub, "evidence_bytes": size(sub)}
        if strategy(p, option) == reference:
            feasible.append(option)
    return min(feasible, key=lambda o: o["evidence_bytes"])


def compare(p, original, reduced):
    def plan(rec):
        if rec["key"] != p.key or rec["mode"] != "all" or set(rec["evidence"]) != set(MODES):
            raise ValueError("Unpaired packets")
        return bundle(p, {m: strategy(p, rec["evidence"][m]) for m in MODES})

    if plan(original) != plan(reduced):
        raise ValueError("Changed Lean program, attempts or schedule")
    for mode in MODES:
        if minimize(p, original["evidence"][mode]) != reduced["evidence"][mode]:
            raise ValueError("Wrong compact response")
    return {m: [r["evidence"][m]["evidence_bytes"] for r in (original, reduced)] for m in MODES}


async def run(folder, check=False):
    from .service import client, fetch, models

    panel = list(problems(folder / "panel.json").values())
    originals = read_lines(folder / "packets.jsonl")
    if check:
        from lcgrt_v3.lean_router.split import read

        reduced = read(folder / "compact.json")
    else:
        workers = models(folder)
        async with client(folder) as session:
            reduced = [await fetch(session, p, workers, "all", compact=True) for p in panel]
        document(folder / "compact.json", reduced, False)
    sizes = [compare(p, a, b) for p, a, b in zip(panel, originals, reduced, strict=True)]
    summary = {k: [sum(s[k][i] for s in sizes) for i in (0, 1)] for k in MODES}
    document(folder / "sizes.json", {"by_case": sizes, "total": summary}, check)
    print(summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--check", action="store_true")
    asyncio.run(run(**vars(ap.parse_args())))

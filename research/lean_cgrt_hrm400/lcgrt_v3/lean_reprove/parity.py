"""Replay only from stored Lean responses and the NumPy weights. No training runtime."""

import asyncio
import json
import sys
from pathlib import Path

from .host import line, save
from .search import Ledger, panel, require, search
from .service import MODES, Adviser


async def parity(root, backend):
    modes = MODES if backend == "mesh" else (backend,)
    adviser = Adviser(root, backend)
    counts = {k: {"queries": 0, "actions": 0, "wins": 0} for k in modes}
    for i, p in enumerate(panel(root)):
        record = json.loads((root / "cases" / f"{i:03d}.json").read_text(encoding="utf8"))
        require(record["name"] == p["target"])
        ledger_data = {line(path): ans for path, ans in record["checked"]}

        def replay(_, paths, lookup=ledger_data):
            return [lookup[line(path)] for path in paths]

        ledger = Ledger(p, replay)
        for mode in modes:
            run = await search(ledger, mode, adviser)
            require(line(run) == line(record["policies"][mode]))
            counts[mode]["queries"] += len(run["rounds"])
            counts[mode]["actions"] += sum(len(r["actions"]) for r in run["rounds"])
            counts[mode]["wins"] += int(run["winner"] is not None)
    require("torch" not in sys.modules)
    sizes = {k: sum(a.size for a in v.values()) for k, v in adviser.workers.weights.items()}
    report = {"weights": sizes, "parameters": sum(sizes.values()), "matched": counts}
    print(line(report), flush=True)
    save(root / f"parity-{backend}.json", line(report) + "\n")


if __name__ == "__main__":
    asyncio.run(parity(Path(sys.argv[1]), sys.argv[2]))

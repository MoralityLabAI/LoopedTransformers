"""Separate post-readout minimization on the ten unresolved size bounds."""

import asyncio
import json
import sys
from contextlib import nullcontext
from pathlib import Path

from lcgrt_v3.lean_order.emit import TAIL, dump, save
from lcgrt_v3.lean_order.service import call

from .data import require, verify
from .emit import IMPORT
from .optimize import optimize
from .service import Selector, answer, client


async def run(root, live=False, check=False):
    worker = Selector(root)
    trials = [json.loads(row) for row in (root / "trials.jsonl").read_text().splitlines()]
    records, proofs, names = [], [], []
    async with client(root) if live else nullcontext() as session:
        for row in trials:
            if row["minimum"]:
                continue
            t = row["task"]
            start = answer(t, worker)
            require(start["indices"] == row["core"])
            out = optimize(t, start)
            if live:
                remote = await call(session, "curate_inclusion", task=t, mode="double", minimize=True)
                require(json.dumps(remote, sort_keys=True) == json.dumps(out, sort_keys=True))
            require(out["minimum_certified"] and len(out["indices"]) == out["lower_bound"])
            prefix = f"T{row['seed']}"
            parts = ["core0", *(f"drop0_{i}" for i in out["indices"]), "lower0"]
            if "blocks" in out:
                parts.append("price0")
            names.extend(f"{prefix}.{p}" for p in parts)
            head = IMPORT.replace(
                "import BitModel", "import ColorBound" if "blocks" in out else "import PremiseBound"
            )
            require(out["lean"].startswith(head) and out["lean"].endswith(TAIL))
            proofs.append(
                f"namespace {prefix}\n"
                + out["lean"].removeprefix(head).removesuffix(TAIL)
                + f"end {prefix}\n"
            )
            records.append(
                {
                    "seed": row["seed"],
                    "before": row["core"],
                    "after": out["indices"],
                    "blocks": out.get("blocks", []),
                }
            )
    require(len(records) == 10)
    save(root / "optima.jsonl", dump(records))
    save(
        root / "NamedOptima.lean",
        IMPORT.replace("import BitModel", "import ColorBound") + "".join(proofs) + TAIL,
    )
    if check:
        verify(root, "NamedOptima", names)
    print(
        len(names),
        len(records),
        sum(len(r["after"]) < len(r["before"]) for r in records),
        sum(len(r["before"]) for r in records),
        sum(len(r["after"]) for r in records),
    )


if __name__ == "__main__":
    asyncio.run(run(Path(sys.argv[1]), "live" in sys.argv[2:], "check" in sys.argv[2:]))

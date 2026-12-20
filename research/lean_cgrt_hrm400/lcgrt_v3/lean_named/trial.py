"""Frozen descriptive evaluation. Replay every distinct context, including misses."""

import asyncio
import json
import sys
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

from lcgrt_v3.lean_order.emit import TAIL, digest, dump, save
from lcgrt_v3.lean_order.service import call

from .data import require, sample, verify
from .emit import IMPORT, rating, render
from .retrieve import MODES
from .service import Selector, answer, client
from .solve import restrict, solve

HEADER = IMPORT.replace("import BitModel", "import PremiseBound")


def stats(r):
    return {
        "proved": r.proved,
        "terms": len(r.terms),
        "popped": r.popped,
        "pairs": len(r.why),
        "dag": len(r.trace()) if r.proved else None,
    }


async def experiment(root, live=False, check=False):
    selector = Selector(root)
    rows = []
    proofs = {k: [] for k in ("NamedFull", "NamedChoices", "NamedCores")}
    names = {k: [] for k in proofs}
    async with client(root) if live else nullcontext() as session:
        for seed, t in sample(False):
            full = solve(t)
            d = rating(t)[t.dst]
            require(d == t.n + 1 and full.proved)
            name = f"full{seed}"
            names["NamedFull"].append(name)
            proofs["NamedFull"].append(render(full, name))
            proposals = {}
            distinct = {}
            for mode in MODES:
                ids = tuple(selector.propose(t, mode))
                require(len(ids) == d)
                if ids not in distinct:
                    partial = solve(restrict(t, ids))
                    j = len(names["NamedChoices"])
                    name = f"proposal{j}"
                    names["NamedChoices"].append(name)
                    proofs["NamedChoices"].append(render(partial, name))
                    distinct[ids] = {"indices": ids, "theorem": name, **stats(partial)}
                proposals[mode] = distinct[ids]
            out = answer(t, selector)
            if live:
                remote = await call(session, "curate_inclusion", task=t, mode="double")
                require(json.dumps(remote, sort_keys=True) == json.dumps(out, sort_keys=True))
            primary = proposals["double"]
            require(out["status"] == "proved" and tuple(out["proposal"]) == primary["indices"])
            require(out["sufficient"] == primary["proved"] and out["deletions"] == len(out["indices"]))
            require(out["lower_bound"] == d and len(out["indices"]) >= d)
            require(out["task"] == restrict(t, out["indices"]))
            require(out["lean"].startswith(HEADER) and out["lean"].endswith(TAIL))
            body = out["lean"].removeprefix(HEADER).removesuffix(TAIL)
            scope = f"T{seed}"
            proofs["NamedCores"].append(f"namespace {scope}\n{body}end {scope}\n")
            names["NamedCores"].extend(
                f"{scope}.{suffix}" for suffix in ["core0", *(f"drop0_{i}" for i in out["indices"]), "lower0"]
            )
            rows.append(
                {
                    "seed": seed,
                    "task": t,
                    "budget": d,
                    "full": stats(full),
                    "proposals": proposals,
                    "core": out["indices"],
                    "minimum": out["minimum_certified"],
                }
            )
    require(len(rows) == 128)
    save(root / "trials.jsonl", dump(rows))
    for k, bodies in proofs.items():
        save(root / (k + ".lean"), HEADER + "".join(bodies) + TAIL)
        if check:
            verify(root, k, names[k])
    print({k: len(v) for k, v in names.items()})
    if check:
        score(root, rows)


def score(root, rows):
    report = {
        "outcomes": digest(root / "trials.jsonl"),
        "models": digest(root / "models.json"),
        "screened": [
            max(r["seed"] for r in rows if r["task"].n == n) - start + 1
            for n, start in ((4, 181000), (5, 191000))
        ],
        "available": sum(len(r["task"].facts) for r in rows),
        "budget": sum(r["budget"] for r in rows),
        "final": sum(len(r["core"]) for r in rows),
        "minimum": sum(r["minimum"] for r in rows),
        "methods": {},
    }
    for k in (*MODES, "full"):
        sub = [r["full"] if k == "full" else r["proposals"][k] for r in rows]
        report["methods"][k] = {
            "proved": sum(x["proved"] for x in sub),
            "blocks": [sum(x["proved"] for x in sub[i : i + 64]) for i in (0, 64)],
            "popped": sum(x["popped"] for x in sub),
            "pairs": sum(x["pairs"] for x in sub),
            "nodes_on_success": sum(x["dag"] or 0 for x in sub),
        }
    paired = [
        {
            "case_id": str(r["seed"]),
            "root_id": "conditional-order",
            "candidate_correct": int(r["proposals"]["double"]["proved"]),
            "control_correct": int(r["proposals"]["links"]["proved"]),
        }
        for r in rows
    ]
    report["pairs"] = dict(Counter(str(p["candidate_correct"]) + str(p["control_correct"]) for p in paired))
    save(root / "report.json", json.dumps(report, indent=2) + "\n")
    save(root / "paired.jsonl", dump(paired))
    print(report)


if __name__ == "__main__":
    asyncio.run(experiment(Path(sys.argv[1]), "live" in sys.argv[2:], "check" in sys.argv[2:]))

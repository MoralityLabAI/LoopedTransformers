"""Direct replay of all policies and MCP replay of the proposed controller."""

import asyncio
import json
import sys
from pathlib import Path

from lcgrt_v3.lean_order.emit import TAIL, dump, save
from lcgrt_v3.lean_order.fit import Models
from lcgrt_v3.lean_order.service import call

from .control import Controller
from .engine import IMPORT, run, script, teach
from .finite import extract
from .problems import dataset
from .service import answer, client
from .traces import require

ARMS = ("forward", "backward", "alternate", "narrow", "area", "linear", "single", "double", "raw", "analytic")


async def emit(root, weights, session):
    models = Models(weights)
    ctrl = Controller(root, weights)
    rows = []
    proofs = []
    certificates = []
    for seed, t in dataset(False):
        budget = t.n + 2
        ids = {}
        outcomes = set()

        def record(result, ids=ids, t=t, outcomes=outcomes, seed=seed):
            if result is None or result["status"] == "unknown":
                return None
            outcomes.add(result["status"])
            certificate = {k: v for k, v in result.items() if k in ("path", "basis", "side", "status")}
            key = json.dumps(certificate, sort_keys=True)
            if key not in ids:
                ids[key] = len(proofs)
                proofs.append(script(t, certificate, len(proofs)))
                matrix = extract(t, certificate) if certificate["status"] == "refuted" else None
                certificates.append({"seed": seed, "answer": certificate, "matrix": matrix})
            return ids[key]

        ref, _, terminal = teach(t, models, budget)
        oracle = record(ref)
        runs = {}
        for k in ARMS:
            mode = {"raw": "double", "analytic": "narrow"}.get(k, k)
            result = run(
                t, models, mode, budget, ctrl, prune=k != "raw", rank="weak" if k == "analytic" else "single"
            )
            if k == "double" and session is not None:
                live = await call(session, "decide_inclusion", task=t, budget=budget, mode=k)
                want = answer(t, models, ctrl, budget, k)
                require(live == json.loads(json.dumps(want)) and want["search"] == result)
            idx = record(result)
            if idx is not None and k not in ("analytic", "raw"):
                require(oracle is not None and sum(terminal) <= result["expanded"])
            runs[k] = {key: result[key] for key in ("status", "expanded", "candidates", "retained", "dirs")}
            runs[k]["certificate"] = idx
        require(len(outcomes) <= 1)
        rows.append(
            {"seed": seed, "task": t, "budget": budget, "oracle": oracle, "terminal": terminal, "runs": runs}
        )
    require(len(rows) == 128 and len({json.dumps(r["task"]) for r in rows}) == 128)
    save(root / "trials.jsonl", dump(rows))
    save(root / "certificates.jsonl", dump(certificates))
    save(root / "Verdicts.lean", IMPORT + "\n".join(proofs) + TAIL)
    print(len(rows), "cases", len(proofs), "distinct verdicts to check")


async def live(root, weights):
    async with client(root, weights) as session:
        await emit(root, weights, session)


if __name__ == "__main__":
    root, weights = map(Path, sys.argv[1:3])
    if sys.argv[3:] == ["live"]:
        asyncio.run(live(root, weights))
    elif sys.argv[3:] == ["replay"]:
        asyncio.run(emit(root, weights, None))
    else:
        raise SystemExit("Specify live or replay")

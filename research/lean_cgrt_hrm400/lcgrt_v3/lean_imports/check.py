"""Recompute the evidence from archived packets, models, selected scripts and Lean receipts."""

import argparse
import asyncio
from pathlib import Path
from types import SimpleNamespace

from lcgrt_v3.lean_guidance.split import digest
from lcgrt_v3.lean_mesh.search import accept, source_for
from lcgrt_v3.lean_mesh.service import custom_problem
from lcgrt_v3.lean_router.split import read

from . import gate, measure, plan, project, qualify, scope, slices
from .feedback import next_hint
from .policy import BUDGET, curate, support_suffix
from .project import minimize
from .service import models


def live(folder, custom, out):
    """Compare fixed and goal-conditioned versions of the same custom proof."""
    p = custom_problem(custom)
    rec = read(out / "result.json")
    completed = read(folder / "feedback/result.json")
    if not (
        rec["mode"] == "mesh"
        and rec["compact"]
        and rec["key"] == p.key
        and rec["name"] == p.name
        and rec["prefix"] == digest(p.prefix)
        and not rec["accepted"]
        and rec["controller"] is None
    ):
        raise ValueError("Different live input or worker")
    workers = models(folder)
    reply = minimize(p, curate(p, workers)["mesh"])
    schedule = qualify.runtime(p, reply)
    trials = rec["trials"]
    if len(trials) != len(schedule) or any(t["accepted"] for t in trials):
        raise ValueError("Broken stopping rule")
    expected = None if len(trials) == 1 else {"key": p.key, "mode": "mesh", "evidence": reply}
    if rec["receipt"] != expected:
        raise ValueError("Changed live evidence")
    for trial, entry in zip(trials, schedule[: len(trials)], strict=True):
        if entry.worker != trial["worker"] or entry.proof != (trial["tactic"],):
            raise ValueError("Wrong live tactic")
    if (
        completed["key"] != p.key
        or completed["name"] != p.name
        or completed["prefix"] != rec["prefix"]
        or completed["receipt"] != expected
        or not completed["accepted"]
    ):
        raise ValueError("Feedback run does not match the original")
    trials = completed["trials"]
    used = [x["name"] for x in reply["packet"]]
    hint = next_hint(p, workers, completed["remaining"], used, BUDGET - reply["evidence_bytes"])
    if hint != completed["hint"] or completed["bytes"] != reply["evidence_bytes"] + hint["evidence_bytes"]:
        raise ValueError("Changed follow-up")
    actions = [
        schedule[1].proof[0] + " | skip",
        "all_goals solve_by_elim"
        + support_suffix(
            [qualify.resolve(p, x["name"]) if x["source"] == "parent" else x["name"] for x in hint["packet"]]
        ),
    ]
    if (
        [t["status"] for t in trials] != ["err", "ok", "solved"]
        or [t["tactic"] for t in trials] != [schedule[0].proof[0], *actions]
        or trials[0]["state"] != trials[1]["state"]
        or trials[1]["next"] != trials[2]["state"]
        or [t["prefix"] for t in trials] != [[], [], actions[:1]]
        or not trials[2]["accepted"]
    ):
        raise ValueError("Changed goal transition")
    cert = SimpleNamespace(**trials[-1]["certificate"])
    src = source_for(p, actions)
    if (
        trials[-1]["status"] != "solved"
        or not accept(cert, src)
        or (folder / "feedback/proof.lean").read_bytes() != src.encode()
    ):
        raise ValueError("Mismatched live witness")
    print("Live demonstration", p.name, cert.source_sha256)


def verify(folder, rank=False, fsi=False):
    if rank:
        plan.rank_all(folder, True)
    measure.measure(folder, verify=True, rerun=True)
    asyncio.run(project.run(folder, True))
    slices.measure(folder, True)
    scope.score(folder, True)
    qualify.score(folder, True)
    if fsi:
        gate.run(folder, check=True)
    print("Verified compiler and context records")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--rank", action="store_true")
    ap.add_argument("--fsi", action="store_true")
    ap.add_argument("--live", nargs=2, type=Path, metavar=("INPUT", "RUN"))
    args = ap.parse_args()
    if args.live:
        live(args.folder, *args.live)
    else:
        verify(args.folder, args.rank, args.fsi)

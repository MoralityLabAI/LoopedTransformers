"""Offer up to three short programs to the local Lean verifier."""

import argparse
import asyncio
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from lcgrt_v3.lean_guidance.mine import config
from lcgrt_v3.lean_guidance.split import digest, save
from lcgrt_v3.lean_mesh.service import custom_problem
from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.lean_router.actions import scripts
from lcgrt_v3.lean_router.model import inputs
from lcgrt_v3.lean_router.policy import BUDGET, Controller
from lcgrt_v3.lean_router.solve import certify, retrieve
from lcgrt_v3.leandojo_gym import LeanDojoPantographGym

from .rules import Plan, propose


def combine(plans, menu, order):
    if len(set(order)) != len(order) or set(order) - menu.keys():
        raise ValueError("Bad fallback menu")
    candidates = [*plans, *(Plan(key, (menu[key],)) for key in order)]
    chosen = []
    for item in candidates:
        if not any(prev.proof == item.proof for prev in chosen):
            chosen.append(item)
            if len(chosen) == BUDGET:
                break
    return chosen


def attempt(gym, p, schedule, rec):
    if not 1 <= len(schedule) <= BUDGET:
        raise ValueError("Invalid budget")
    for plan in schedule:
        source = certify(gym, p, list(plan.proof), plan.worker, rec)
        if source is not None:
            return source
    return None


async def run(root, weights, custom, out):
    t = perf_counter()
    p = custom_problem(custom)
    out.mkdir(parents=True, exist_ok=False)
    packet = await retrieve(root, p, custom)
    menu = scripts(p, packet)
    order = Controller(weights).predict(*inputs(p, packet))["mesh"]
    planned = combine(propose(p, packet), menu, order)
    rec = {
        "name": p.name,
        "prefix": digest(p.prefix),
        "packet": packet,
        "router": sha(weights / "models.json"),
        "fallback": order,
        "scheduled": [asdict(x) for x in planned],
        "trials": [],
    }
    with LeanDojoPantographGym(config()) as gym:
        rec["versions"] = {k: v for k, v in gym.ping().items() if k.endswith("version")}
        source = attempt(gym, p, planned, rec)
    if source:
        (out / "proof.lean").write_bytes(source.encode())
    rec.update(accepted=bool(source), elapsed_s=perf_counter() - t)
    save(out / "result.json", rec)
    print(p.name, rec["accepted"], [r["worker"] for r in rec["trials"]])


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    for name in ("root", "weights", "custom", "out"):
        a.add_argument(name, type=Path)
    asyncio.run(run(**vars(a.parse_args())))

"""Use typed Mathlib retrieval plus a selectable local context worker on one trusted input."""

import argparse
import asyncio
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from lcgrt_v3.lean_compose.solve import attempt
from lcgrt_v3.lean_guidance.mine import config
from lcgrt_v3.lean_guidance.split import digest, save
from lcgrt_v3.lean_mesh.service import custom_problem
from lcgrt_v3.lean_router.model import inputs
from lcgrt_v3.lean_router.policy import Controller
from lcgrt_v3.lean_router.solve import retrieve
from lcgrt_v3.leandojo_gym import LeanDojoPantographGym

from .model import Experts
from .plan import portfolio
from .service import OPTIONS, client, fetch
from .specialize import propose


async def dispatch(gym, p, first, rec, fallback):
    # Fetch external evidence only if needed. Both stages share one attempt budget.
    if len(first) > 2:
        raise ValueError("Too many early attempts")
    rec["schedule"] = [asdict(plan) for plan in first]
    if first:
        result = attempt(gym, p, first, rec)
        if result is not None:
            return result
    used = {plan.proof for plan in first}
    later = []
    for plan in await fallback():
        if plan.proof not in used:
            used.add(plan.proof)
            later.append(plan)
        if len(first) + len(later) == 3:
            break
    rec["schedule"].extend(asdict(plan) for plan in later)
    return attempt(gym, p, later, rec) if later else None


async def solve(
    root, folder, custom, out, mode="graph", additional_only=False, specialize=False, local_first=False
):
    t = perf_counter()
    p = custom_problem(custom)
    out.mkdir(exist_ok=False, parents=True)
    specialize = specialize or local_first
    external = None if local_first else await retrieve(root, p, custom)
    t1 = perf_counter()
    async with client(folder, custom) as session:
        reply = await fetch(session, Experts(folder / "weights"), folder, p, mode, additional_only)
    t2 = perf_counter()
    first = propose(p, reply["packet"]) if specialize else []

    async def fallback():
        if rec["external"] is None:
            start = perf_counter()
            rec["external"] = await retrieve(root, p, custom)
            rec["mathlib_s"] = perf_counter() - start
        orders = Controller(root / "route/weights").predict(*inputs(p, rec["external"]))
        return portfolio(p, rec["external"], orders, {mode: reply})["local_" + mode]

    rec = {
        "specialize": specialize,
        "name": p.name,
        "source": digest(p.prefix),
        "external": external,
        "local": reply,
        "mode": mode,
        "additional_only": additional_only,
        "local_first": local_first,
        "mathlib_s": 0.0 if local_first else t1 - t,
        "local_s": t2 - t1,
        "schedule": [],
        "trials": [],
    }
    with LeanDojoPantographGym(config()) as gym:
        rec["versions"] = {k: v for k, v in gym.ping().items() if k.endswith("version")}
        source = await dispatch(gym, p, first, rec, fallback)
    if source:
        (out / "proof.lean").write_bytes(source.encode())
    rec.update(accepted=bool(source), elapsed_s=perf_counter() - t)
    save(out / "result.json", rec)
    print(p.name, rec["accepted"], [trial["worker"] for trial in rec["trials"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("root", "folder", "custom", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--mode", choices=OPTIONS, default="graph")
    parser.add_argument("--additional-only", action="store_true")
    parser.add_argument("--specialize", action="store_true")
    parser.add_argument("--local-first", action="store_true")
    asyncio.run(solve(**vars(parser.parse_args())))

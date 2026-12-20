"""Lazy MCP and optional 27B escalation with a shared interactive Lean root."""

import argparse
import asyncio
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from lcgrt_v3.lean_compose.rules import Plan
from lcgrt_v3.lean_guidance.mine import config
from lcgrt_v3.lean_guidance.split import digest, save
from lcgrt_v3.lean_guidance.trial import root_state
from lcgrt_v3.lean_mesh.context import rs
from lcgrt_v3.lean_mesh.director import local_model
from lcgrt_v3.lean_mesh.search import accept, source_for
from lcgrt_v3.lean_mesh.service import custom_problem
from lcgrt_v3.leandojo_gym import LeanDojoPantographGym

from .director import vote
from .policy import MODES
from .qualify import runtime
from .service import client, fetch, models


def try_plan(gym, p, state, plan, report):
    if len(plan.proof) != 1 or len(report["trials"]) >= 3:
        raise ValueError("Invalid plan or exhausted budget")
    tactic = plan.proof[0]
    opens, scoped = rs._extract_open_namespaces(p.prefix, p.namespace)
    before = perf_counter()
    outcome = gym.step(state.state_id, rs._wrap_tactic_with_opens(tactic, opens, scoped))
    entry = {
        "worker": plan.worker,
        "tactic": tactic,
        "status": outcome.status,
        "seconds": perf_counter() - before,
        "accepted": False,
    }
    report["trials"].append(entry)
    if outcome.status != "solved":
        return None
    source = source_for(p, plan.proof)
    cert = gym.certify_proof("", [tactic], prefix_code=p.prefix, theorem_name=p.name, imports=p.imports)
    entry["certificate"] = asdict(cert)
    entry["accepted"] = accept(cert, source)
    return source if entry["accepted"] else None


async def dispatch(gym, p, state, report, retrieve, generate=None):
    first = Plan("basic", ("first | rfl | assumption",))
    proof = try_plan(gym, p, state, first, report)
    if proof:
        return proof
    rec = await retrieve()
    if rec["key"] != p.key or rec["mode"] != report["mode"]:
        raise ValueError("Wrong MCP request")
    report["receipt"] = rec
    basic, second, third = runtime(p, rec["evidence"])
    if first != basic:
        raise ValueError("Inconsistent basic fallback")
    proof = try_plan(gym, p, state, second, report)
    if proof:
        return proof
    if generate is not None:
        try:
            ballot = vote(generate, p, rec["evidence"]["packet"])
        except (OSError, RuntimeError, KeyError, IndexError, ValueError, TypeError) as exc:
            # The optional worker cannot consume the last opportunity on a service failure.
            ballot = {"choices": [], "error": type(exc).__name__}
        report["controller"] = ballot
        for s in ballot["choices"]:
            if s not in (basic.proof[0], second.proof[0]):
                third = Plan("director", (s,))
                break
    return try_plan(gym, p, state, third, report)


async def solve(folder, custom, out, mode="mesh", server=None, gguf=None, gpu_layers=99):
    if bool(server) != bool(gguf) or (server and mode != "mesh"):
        raise ValueError("Use mesh with both server and gguf, or omit both")
    t = perf_counter()
    p = custom_problem(custom)
    out.mkdir(exist_ok=False, parents=True)
    report = {
        "mode": mode,
        "compact": server is None,
        "key": p.key,
        "name": p.name,
        "prefix": digest(p.prefix),
        "trials": [],
        "receipt": None,
        "controller": None,
        "mcp_s": 0.0,
        "controller_s": 0.0,
    }

    async def retrieve():
        before = perf_counter()
        async with client(folder, custom) as session:
            record = await fetch(session, p, models(folder), mode, compact=server is None)
        report["mcp_s"] = perf_counter() - before
        return record

    def call(messages):
        begin = perf_counter()
        with local_model(server, gguf, out / "runtime.log", gpu_layers=gpu_layers) as generate:
            result = generate(messages)
        report["controller_s"] = perf_counter() - begin
        return result

    with LeanDojoPantographGym(config()) as gym:
        report["versions"] = {k: v for k, v in gym.ping().items() if k.endswith("version")}
        state = root_state(gym, p)
        report["root"] = state.state_hash
        report["setup_s"] = perf_counter() - t
        answer = await dispatch(gym, p, state, report, retrieve, call if server else None)
    report.update(accepted=bool(answer), elapsed_s=perf_counter() - t)
    if answer:
        (out / "proof.lean").write_bytes(answer.encode())
    save(out / "result.json", report)
    print(p.name, report["accepted"], [e["worker"] for e in report["trials"]], round(report["elapsed_s"], 2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("folder", "custom", "out", "--server", "--gguf"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--mode", choices=MODES, default="mesh")
    ap.add_argument("--gpu-layers", type=int, default=99)
    asyncio.run(solve(**vars(ap.parse_args())))

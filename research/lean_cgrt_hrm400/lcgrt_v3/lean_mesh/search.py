"""Best-first proof search with a common cap on attempted Lean transitions."""

import argparse
import asyncio
import hashlib
import heapq
import json
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from lcgrt_v3.leandojo_gym import LeanDojoPantographGym, PantographConfig
from lcgrt_v3.leandojo_gym.bridge import DEFAULT_ALLOWED_AXIOMS, AntiCheatFilter

from .context import SLICE, rs
from .director import CASCADES, DIRECTORS, direct, local_model
from .models import POLICIES
from .policy import SAFE
from .service import client, query, registry
from .train import sha


def source_for(p, proof):
    block = "\n".join("  " + t for tactic in proof for t in tactic.splitlines())
    return p.prefix.rstrip() + "\n" + block + f"\n\n#print axioms {p.name}\n"


def accept(cert, source):
    return bool(
        cert.passed
        and set(cert.axioms) <= set(DEFAULT_ALLOWED_AXIOMS)
        and hashlib.sha256(source.encode()).hexdigest() == cert.source_sha256
    )


def selection(tasks, per_module):
    # Source order within each module. No sorting by tactic count or reference success.
    seen = Counter()
    for p in sorted(tasks, key=lambda p: (p.line, p.module)):
        if seen[p.module] < per_module:
            yield p
            seen[p.module] += 1


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")


async def solve(gym, session, p, root, mode, *, budget, beam, max_depth, byte_limit, generate=None):
    start = perf_counter()
    opens, scoped = rs._extract_open_namespaces(p.prefix, p.namespace)
    agenda = []
    visited = {root.state_hash}
    attempted = set()
    packets = {}
    escalated = False
    steps = []
    queries = []
    certs = []
    solved = []
    seq = 0

    async def expand(state, history, *, escalate=False):
        nonlocal seq
        goal = state.goals[0]
        t = perf_counter()
        args = {
            "task_id": p.key,
            "target": goal.target,
            "variables": [list(v) for v in goal.variables],
            "history": history,
            "byte_limit": byte_limit,
            "beam": beam,
        }
        if escalate:
            response = await direct(generate, session, mode, args, cached=packets[state.state_hash])
        elif mode in CASCADES:
            response = await query(session, mode=CASCADES[mode], **args)
            packets[state.state_hash] = response
        elif mode in DIRECTORS:
            response = await direct(generate, session, mode, args)
        else:
            response = await query(session, mode=mode, **args)
        queries.append(
            {
                "state": state.state_hash,
                "history": history,
                "target": goal.target,
                "elapsed_s": perf_counter() - t,
                **response,
            }
        )
        proposals = response["proposals"]
        if mode in CASCADES and not escalate:
            for name, ty in goal.variables:
                if ty == goal.target:
                    close = "assumption"
                    if (
                        mode == "cascade_route"
                        and SAFE.fullmatch(name)
                        and not AntiCheatFilter.violation(name)
                    ):
                        close = f"exact {name}"
                    proposals = [{"tactic": close, "cost": 0}, *proposals][:beam]
                    break
        for rank, candidate in enumerate(proposals):
            tac = candidate["tactic"]
            if AntiCheatFilter.violation(tac):
                continue
            seq += 1
            # Revisit a promising child before exhausting every sibling.
            priority = 0.42 * len(history) + 0.18 * rank + 0.08 * state.n_goals + 0.20 * candidate["cost"]
            if escalate:
                priority = -1 + 0.1 * rank
            elif mode in CASCADES and rank == 0:
                priority = -2
            heapq.heappush(agenda, (priority, seq, state, history, tac))

    await expand(root, [])
    while agenda and len(steps) < budget and not solved:
        _, _, state, path, tac = heapq.heappop(agenda)
        key = (state.state_hash, tac)
        if key in attempted:
            continue
        attempted.add(key)
        wrapped = rs._wrap_tactic_with_opens(tac, opens, scoped)
        t = perf_counter()
        outcome = gym.step(state.state_id, wrapped)
        record = {
            "state": state.state_hash,
            "tactic": tac,
            "path": path,
            "status": outcome.status,
            "elapsed_s": perf_counter() - t,
            "next": outcome.next_state_hash,
        }
        steps.append(record)
        trace = path + [tac]
        if outcome.status == "solved":
            cert = gym.certify_proof("", trace, prefix_code=p.prefix, theorem_name=p.name, imports=p.imports)
            src = source_for(p, trace)
            certs.append({"trace": trace, "matched": accept(cert, src), **asdict(cert)})
            if certs[-1]["matched"]:
                solved = trace
        elif outcome.status == "ok" and len(trace) < max_depth and len(steps) < budget:
            child = outcome.next_raw_state
            if child.goals and child.state_hash not in visited:
                visited.add(child.state_hash)
                await expand(child, trace)
                continue
        # Escalate just once on a stalled search path, with the already charged packet.
        if mode in CASCADES and not escalated and not solved and len(steps) < budget:
            escalated = True
            await expand(state, path, escalate=True)
    return {
        "accepted": bool(solved),
        "proof": solved,
        "kernel_calls": len(steps),
        "mcp_calls": sum(len(q["worker_replies"]) if "worker_replies" in q else 1 for q in queries),
        "model_calls": sum("usage" in q for q in queries),
        "model_tokens": sum(q.get("usage", {}).get("total_tokens", 0) for q in queries),
        "evidence_bytes": sum(q["evidence_bytes"] for q in queries),
        "elapsed_s": perf_counter() - start,
        "steps": steps,
        "queries": queries,
        "certificates": certs,
    }


async def run(out, weights, modes, per_module, custom, server=None, gguf=None, **limits):
    large = any(m in DIRECTORS for m in modes)
    if large and not (server and gguf):
        raise ValueError("Director modes need --server and --gguf")
    if not 2 <= limits["byte_limit"] <= 16384 or not 1 <= limits["beam"] <= 48:
        raise ValueError("Unsupported packet budget or beam")
    if min(per_module, *limits.values()) < 1 or len(set(modes)) != len(modes):
        raise ValueError("Positive budgets and distinct policies required")
    tasks = list(selection(registry(custom).values(), per_module))
    meta = json.loads(weights.with_name("training.json").read_text(encoding="utf8"))
    if sha(weights) != meta["weights_sha256"] or sha(SLICE) != meta["dataset_sha256"]:
        raise ValueError("Checkpoint or corpus mismatch")
    if {p.module for p in tasks} & set(meta["worker_modules"] + meta["controller_modules"]):
        raise ValueError("Overlapping development modules")
    out.mkdir(parents=True, exist_ok=False)
    plan = {
        "tasks": [
            {
                "key": p.key,
                "name": p.name,
                "module": p.module,
                "line": p.line,
                "prefix_sha256": hashlib.sha256(p.prefix.encode()).hexdigest(),
            }
            for p in tasks
        ],
        "modes": modes,
        "limits": limits,
        "training": meta,
        "purpose": "development only",
    }
    if large:
        plan["director"] = {
            "model": gguf.name,
            "model_bytes": gguf.stat().st_size,
            "runtime_sha256": sha(server),
            "temperature": 0,
            "output_limit": 112,
        }
    save(out / "plan.json", plan)
    cfg = PantographConfig(
        imports=("Mathlib",),
        project_path="~/lcgrt-leandojo-gym/Resolution",
        core_options=("autoImplicit=false", "maxSynthPendingDepth=3"),
        timeout_s=150,
    )
    results = []
    async with client(weights, custom) as session:
        supervisor = local_model(server, gguf, out / "runtime.log") if large else nullcontext()
        with LeanDojoPantographGym(cfg) as gym, supervisor as generate:
            ping = gym.ping()
            save(out / "versions.json", {k: v for k, v in ping.items() if k.endswith("version")})
            for i, p in enumerate(tasks):
                gym.drop_states()
                t = perf_counter()
                try:
                    units = gym.load_sorry(p.prefix + "  sorry\n", file_path=p.path)
                    if len(units) != 1 or not units[0].goals:
                        raise ValueError("Expected exactly one open theorem")
                    root = units[0]
                    failure = None
                except (RuntimeError, ValueError) as err:
                    failure = type(err).__name__
                load_time = perf_counter() - t
                shift = i % len(modes)
                for mode in modes[shift:] + modes[:shift]:
                    if failure:
                        rec = {
                            "accepted": False,
                            "load_failure": failure,
                            "kernel_calls": 0,
                            "elapsed_s": 0.0,
                        }
                    else:
                        rec = await solve(gym, session, p, root, mode, generate=generate, **limits)
                    rec.update(task=p.key, module=p.module, name=p.name, mode=mode, load_s=load_time)
                    save(out / f"{p.key}-{mode}.json", rec)
                    if rec["accepted"]:
                        (out / f"{p.key}-{mode}.lean").write_bytes(source_for(p, rec["proof"]).encode())
                    row = {k: v for k, v in rec.items() if k not in ("queries", "steps", "certificates")}
                    results.append(row)
                    print(json.dumps(row, ensure_ascii=False), flush=True)
    save(out / "summary.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument(
        "--modes", nargs="+", choices=POLICIES + DIRECTORS, default=["mesh_ldt", "trm", "dense"]
    )
    parser.add_argument("--per-module", type=int, default=2)
    parser.add_argument("--custom", type=Path)
    parser.add_argument("--server", type=Path)
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--budget", type=int, default=24)
    parser.add_argument("--beam", type=int, default=10)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--byte-limit", type=int, default=1200)
    asyncio.run(run(**vars(parser.parse_args())))

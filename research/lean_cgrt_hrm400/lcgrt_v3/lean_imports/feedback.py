"""Spend the third kernel step on a new hint for the actual remaining Lean goal."""

import argparse
import asyncio
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from lcgrt_v3.lean_guidance.mine import config
from lcgrt_v3.lean_guidance.split import digest, save
from lcgrt_v3.lean_guidance.trial import root_state
from lcgrt_v3.lean_mesh.context import rs
from lcgrt_v3.lean_mesh.policy import size
from lcgrt_v3.lean_mesh.search import accept, source_for
from lcgrt_v3.lean_mesh.service import custom_problem
from lcgrt_v3.lean_transfer.data import query
from lcgrt_v3.lean_transfer.service import requested
from lcgrt_v3.leandojo_gym import LeanDojoPantographGym

from .policy import BUDGET, parent_query, support_suffix
from .qualify import resolve, runtime


def next_hint(p, workers, target, used, budget):
    if (
        not target.strip()
        or len(target) > 4096
        or len(used) > 2
        or len(set(used)) != len(used)
        or type(budget) is not int
        or not 2 <= budget <= BUDGET
    ):
        raise ValueError("Invalid residual request")
    for role, row, model in (("local", query(p), workers[0]), ("parent", parent_query(p), workers[1])):
        if not row["candidates"]:
            continue
        row = {**row, "header": f"theorem {p.name} : {target} := by"}
        legal = {x["name"] for x in row["candidates"] if x["kind"] in ("lemma", "theorem")} - set(used)
        for n in requested(row, model.orders(row, only="hybrid"), "hybrid", True):
            packet = [{"name": n, "source": role}]
            if n in legal and size(packet) <= budget:
                return {"target": digest(target), "packet": packet, "evidence_bytes": size(packet)}
    return {"target": digest(target), "packet": [], "evidence_bytes": size([])}


def step(gym, p, state, history, tactic, record):
    opens, scoped = rs._extract_open_namespaces(p.prefix, p.namespace)
    started = perf_counter()
    result = gym.step(state.state_id, rs._wrap_tactic_with_opens(tactic, opens, scoped))
    entry = {
        "state": state.state_hash,
        "prefix": list(history),
        "tactic": tactic,
        "status": result.status,
        "next": result.next_state_hash,
        "step_s": perf_counter() - started,
        "accepted": False,
    }
    record["trials"].append(entry)
    if result.status == "solved":
        actions = [*history, tactic]
        source = source_for(p, actions)
        cert = gym.certify_proof("", actions, prefix_code=p.prefix, theorem_name=p.name, imports=p.imports)
        entry.update(certificate=asdict(cert), accepted=accept(cert, source))
        if entry["accepted"]:
            return source, None
    return None, result.next_raw_state if result.status == "ok" else None


async def solve(folder, custom, out):
    from .service import client, fetch, models

    t = perf_counter()
    p = custom_problem(custom)
    out.mkdir(exist_ok=False, parents=True)
    report = {
        "key": p.key,
        "name": p.name,
        "prefix": digest(p.prefix),
        "trials": [],
        "receipt": None,
        "remaining": None,
        "hint": None,
        "bytes": 0,
    }
    with LeanDojoPantographGym(config()) as gym:
        root = root_state(gym, p)
        report["setup_s"] = perf_counter() - t
        proof, _ = step(gym, p, root, [], "first | rfl | assumption", report)
        if not proof:
            async with client(folder, custom) as session:
                workers = models(folder)
                receipt = await fetch(session, p, workers, "mesh", compact=True)
                report["receipt"] = receipt
                reply = receipt["evidence"]
                report["bytes"] = reply["evidence_bytes"]
                _, apply, fallback = runtime(p, reply)
                tactic = apply.proof[0] + " | skip" if apply.premises else apply.proof[0]
                proof, child = step(gym, p, root, [], tactic, report)
                if not proof:
                    history = []
                    base = root
                    final = fallback.proof[0]
                    if (
                        child
                        and child.goals
                        and child.state_hash != root.state_hash
                        and 0 < len(child.primary_target) <= 4096
                        and BUDGET - report["bytes"] >= 2
                    ):
                        target = child.primary_target
                        used = [x["name"] for x in reply["packet"]]
                        args = {
                            "task_id": p.key,
                            "target": target,
                            "used": used,
                            "budget": BUDGET - report["bytes"],
                        }
                        result = await session.call_tool("remaining_goal", arguments=args)
                        expected = next_hint(p, workers, target, used, args["budget"])
                        if result.isError or result.structuredContent != expected:
                            raise ValueError("Unexpected remaining goal receipt")
                        report.update(
                            remaining=target,
                            hint=expected,
                            bytes=report["bytes"] + expected["evidence_bytes"],
                        )
                        if expected["packet"]:
                            base = child
                            history = [tactic]
                            names = [
                                resolve(p, x["name"]) if x["source"] == "parent" else x["name"]
                                for x in expected["packet"]
                            ]
                            final = "all_goals solve_by_elim" + support_suffix(names)
                    proof, _ = step(gym, p, base, history, final, report)
    if proof:
        (out / "proof.lean").write_bytes(proof.encode())
    report.update(accepted=bool(proof), elapsed_s=perf_counter() - t)
    save(out / "result.json", report)
    print(p.name, report["accepted"], [x["status"] for x in report["trials"]], report["bytes"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("folder", "custom", "out"):
        ap.add_argument(k, type=Path)
    asyncio.run(solve(**vars(ap.parse_args())))

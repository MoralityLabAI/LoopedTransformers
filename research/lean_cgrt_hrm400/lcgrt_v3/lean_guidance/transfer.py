"""Check retrieved proof analogies first. Optionally escalate a trusted custom task to the local planner."""

import argparse
import asyncio
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from lcgrt_v3.lean_mesh.director import local_model
from lcgrt_v3.lean_mesh.search import accept, source_for
from lcgrt_v3.lean_mesh.service import custom_problem
from lcgrt_v3.leandojo_gym import LeanDojoPantographGym

from . import analogy, curate, planner
from .mine import config
from .split import digest, save
from .trial import root_state


async def proposals(session, p):
    result = await session.call_tool("lean_analogies", arguments={"task_id": p.key})
    if result.isError or not isinstance(result.structuredContent, dict):
        raise RuntimeError("MCP retrieval failed")
    candidate = result.structuredContent["sketches"]
    if candidate != analogy.propose(p):
        raise ValueError("Local source and MCP transformations disagree")
    return candidate


def verify(gym, p, candidate):
    tactics = candidate["tactics"]
    if not 1 <= len(tactics) <= 6 or not all(analogy.allowed(t) for t in tactics):
        raise ValueError("Unverified tactic language")
    source = source_for(p, tactics)
    result = gym.certify_proof("", tactics, prefix_code=p.prefix, theorem_name=p.name, imports=p.imports)
    return {"candidate": candidate, "matched": accept(result, source), **asdict(result)}


def close_equality(result):
    """Offer a single reflexivity check after an otherwise accepted rewrite leaves an equality."""
    prev = result["candidate"]
    tactics = prev["tactics"]
    if (
        result["passed"]
        or len(tactics) >= 6
        or not tactics[-1].startswith("rw [")
        or "unsolved goals" not in result["reason"]
        or "⊢" not in result["reason"]
        or " = " not in result["reason"].split("⊢", 1)[1]
    ):
        return None
    return {**prev, "completion": "rfl", "tactics": [*tactics, "rfl"]}


def attempt(gym, p, candidates, repair):
    certificates = []
    for candidate in candidates:
        result = verify(gym, p, candidate)
        certificates.append(result)
        completion = close_equality(result) if repair else None
        if completion:
            result = verify(gym, p, completion)
            certificates.append(result)
        if result["matched"]:
            return result["candidate"]["tactics"], certificates
    return [], certificates


async def run(folder, out, custom=None, server=None, gguf=None, repair=False):
    if bool(server) != bool(gguf) or server and not custom:
        raise ValueError("Use both server and model for a custom goal")
    tasks, hashes = curate.manifest(folder)
    if custom:
        task = custom_problem(custom)
        tasks = {task.key: task}
    out.mkdir(parents=True, exist_ok=False)
    save(
        out / "plan.json",
        {
            "prefixes": {p.key: digest(p.prefix) for p in tasks.values()},
            "artifacts": hashes,
            "purpose": "exploratory sibling transfer",
            "fallback": bool(server),
            "repair": repair,
        },
    )
    rows = []
    async with curate.client(folder, custom, lazy=True) as session:
        with ExitStack() as stack:
            gym = None
            for p in tasks.values():
                start = perf_counter()
                candidates = await proposals(session, p)
                fallback = None
                if (candidates or server) and gym is None:
                    gym = stack.enter_context(LeanDojoPantographGym(config()))
                    save(
                        out / "versions.json", {k: v for k, v in gym.ping().items() if k.endswith("version")}
                    )
                proof, certificates = attempt(gym, p, candidates, repair)
                if not proof and server:
                    root = root_state(gym, p)
                    with local_model(server, gguf, out / "runtime.log") as generate:
                        # Broad library search repeatedly hit the worker timeout during calibration.
                        fallback = await planner.solve(
                            gym, session, p, root, "hybrid", generate, allow_global_search=False
                        )
                    proof = fallback["proof"]
                if proof:
                    (out / (p.key + ".lean")).write_bytes(source_for(p, proof).encode())
                row = {
                    "task": p.key,
                    "name": p.name,
                    "accepted": bool(proof),
                    "proof": proof,
                    "certificates": certificates,
                    "fallback": fallback,
                    "elapsed_s": perf_counter() - start,
                }
                rows.append(row)
                save(out / (p.key + ".json"), row)
                if candidates or fallback:
                    print(
                        p.key,
                        p.name.split(".")[-1],
                        bool(proof),
                        [c["reason"][:100] for c in certificates],
                        flush=True,
                    )
    save(out / "summary.json", rows)
    print(
        "Eligible",
        len(rows),
        "proposed",
        sum(bool(r["certificates"]) for r in rows),
        "solved",
        sum(r["accepted"] for r in rows),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("folder", "out", "--custom", "--server", "--gguf"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--repair", action="store_true")
    asyncio.run(run(**vars(parser.parse_args())))

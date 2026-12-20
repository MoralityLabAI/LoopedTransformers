"""Selective local orchestration for a trusted Lean statement."""

import argparse
import asyncio
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

from lcgrt_v3.lean_guidance import planner, transfer
from lcgrt_v3.lean_guidance.mine import config
from lcgrt_v3.lean_guidance.split import digest, save
from lcgrt_v3.lean_guidance.trial import root_state
from lcgrt_v3.lean_mesh.director import local_model
from lcgrt_v3.lean_mesh.policy import size
from lcgrt_v3.lean_mesh.search import accept, source_for
from lcgrt_v3.lean_mesh.service import custom_problem
from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.leandojo_gym import LeanDojoPantographGym

from . import alignment, service
from .retrieve import rows
from .trial import LIMITS


def check_steps(p, types, response):
    if sha(types) != response["types_sha256"]:
        raise ValueError("Inconsistent Mathlib snapshot")
    ranking = response["ranking"]
    chosen = set(ranking)
    if len(ranking) > 32 or len(ranking) != len(chosen):
        raise ValueError("Invalid shortlist")
    expected = {
        name: {"name": name, "source": src, "signature": sig}
        for name, src, sig in rows(types)
        if name in chosen
    }
    if chosen != expected.keys():
        raise ValueError("Unknown library item")
    items = [expected[k] for k in ranking]
    proposals = alignment.propose(p.header, items)
    if proposals != response["proposals"]:
        raise ValueError("Unverified instance transformation")
    return proposals


async def instance_steps(folder, session, p):
    result = await session.call_tool("lean_instance_steps", arguments={"task_id": p.key})
    if result.isError or not isinstance(result.structuredContent, dict):
        raise RuntimeError("Instance retrieval failed")
    info = result.structuredContent
    candidates = check_steps(p, folder / "printable.jsonl", info)
    return candidates, info


async def solve(folder, custom, out, server=None, gguf=None):
    if bool(server) != bool(gguf):
        raise ValueError("Specify both server and gguf")
    p = custom_problem(custom)
    out.mkdir(parents=True, exist_ok=False)
    plan = {
        "name": p.name,
        "prefix": digest(p.prefix),
        "artifacts": service.artifacts(folder),
        "allow_model": bool(server),
        "limits": LIMITS,
    }
    save(out / "plan.json", plan)
    record = {"name": p.name, "history": [], "model_calls": 0, "model_tokens": 0, "proposal_bytes": 0}
    proof = []
    async with service.client(folder, custom) as session:
        with ExitStack() as stack:
            gym = stack.enter_context(LeanDojoPantographGym(config()))
            record["versions"] = {k: v for k, v in gym.ping().items() if k.endswith("version")}
            sketches = await transfer.proposals(session, p)
            proof, certs = transfer.attempt(gym, p, sketches, True)
            record["proposal_bytes"] += size(sketches)
            record["history"].append({"worker": "earlier", "options": sketches, "certificates": certs})
            if not proof:
                options, info = await instance_steps(folder, session, p)
                record["proposal_bytes"] += size(info)
                certs = []
                for item in options:
                    trace = [item["tactic"]]
                    source = source_for(p, trace)
                    cert = gym.certify_proof(
                        "", trace, prefix_code=p.prefix, theorem_name=p.name, imports=p.imports
                    )
                    valid = accept(cert, source)
                    certs.append({"proposal": item, "matched": valid, **asdict(cert)})
                    if valid:
                        proof = trace
                        break
                record["history"].append({"worker": "instance", "options": info, "certificates": certs})
            if not proof:
                root = root_state(gym, p)

                def generate(messages):
                    # Enter the model runtime only after the specialized proposals and cheap root actions.
                    call = stack.enter_context(local_model(server, gguf, out / "runtime.log"))
                    return call(messages)

                run = await planner.solve(
                    gym,
                    session,
                    p,
                    root,
                    "loop",
                    generate,
                    **LIMITS,
                    model_limit=int(bool(server)),
                    allow_global_search=False,
                )
                record["history"].append({"worker": "search", "search": run})
                record.update(model_calls=run["model_calls"], model_tokens=run["model_tokens"])
                proof = run["proof"]
    if proof:
        (out / "proof.lean").write_bytes(source_for(p, proof).encode())
    record.update(proof=proof, accepted=bool(proof))
    save(out / "result.json", record)
    print(p.name, record["history"][-1]["worker"], bool(proof), "model calls", record["model_calls"], proof)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("folder", "custom", "out", "--server", "--gguf"):
        parser.add_argument(name, type=Path)
    asyncio.run(solve(**vars(parser.parse_args())))

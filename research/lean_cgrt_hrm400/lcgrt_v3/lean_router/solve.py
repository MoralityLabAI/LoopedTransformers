"""Apply the local relation planner, learned portfolio and optional bounded controller in order."""

import argparse
import asyncio
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from lcgrt_v3.lean_chain.service import packet as chain_packet
from lcgrt_v3.lean_chain.service import reconstruct
from lcgrt_v3.lean_guidance.mine import config
from lcgrt_v3.lean_guidance.split import digest, save
from lcgrt_v3.lean_hybrid import service
from lcgrt_v3.lean_hybrid.retrieve import rows
from lcgrt_v3.lean_mesh.director import local_model
from lcgrt_v3.lean_mesh.search import accept, source_for
from lcgrt_v3.lean_mesh.service import custom_problem
from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.leandojo_gym import LeanDojoPantographGym

from .actions import scripts
from .ballot import combine, plan
from .collect import BYTE_LIMIT, LIMIT, validate
from .model import inputs
from .policy import POLICIES, Controller


async def retrieve(root, p, custom):
    async with service.client(root, custom) as session:
        args = {
            "title": p.name,
            "target": p.header,
            "variables": [],
            "mode": "loop",
            "limit": LIMIT,
            "byte_limit": BYTE_LIMIT,
        }
        answer = await session.call_tool("typed_premises", arguments=args)
        if answer.isError or not isinstance(answer.structuredContent, dict):
            raise ValueError("MCP worker failed")
        data = {"key": p.key, "source": digest(p.prefix), "info": answer.structuredContent}
    path = root / "printable.jsonl"
    selected = {row["name"] for row in data["info"]["packet"]}
    index = {k: (s, t) for k, s, t in rows(path) if k in selected}
    return validate(data, p, index, sha(path))


def certify(gym, p, tactics, label, rec):
    source = source_for(p, tactics)
    cert = gym.certify_proof("", tactics, prefix_code=p.prefix, theorem_name=p.name, imports=p.imports)
    valid = accept(cert, source)
    rec["trials"].append({"worker": label, "proof": tactics, "accepted": valid, "certificate": asdict(cert)})
    return source if valid else None


def execute(gym, p, packet, menu, orders, mode, rec, controller=None):
    order = orders[mode]
    for i in range(len(order)):
        if i == 2 and controller is not None:
            if mode != "loop":
                raise ValueError("The optional controller requires the loop policy")
            vote = plan(controller, p, menu, packet)
            rec["controller"] = vote
            order = combine(menu, order, vote["choices"])["cascade"]
        label = order[i]
        source = certify(gym, p, [menu[label]], label, rec)
        if source is not None:
            return source
    return None


async def run(root, weights, custom, out, mode="loop", server=None, gguf=None):
    if bool(server) != bool(gguf) or (server and mode != "loop"):
        raise ValueError("Choose loop with both server and gguf for the optional cascade")
    t = perf_counter()
    p = custom_problem(custom)
    out.mkdir(parents=True, exist_ok=False)
    rec = {"name": p.name, "prefix": digest(p.prefix), "mode": mode, "trials": [], "controller": None}
    with LeanDojoPantographGym(config()) as gym:
        rec["versions"] = {k: v for k, v in gym.ping().items() if k.endswith("version")}
        data = chain_packet(p.prefix, "plan", 8)
        rec["chain"] = data
        _, proof = reconstruct(p.prefix, "plan", 8, data)
        source = certify(gym, p, proof, "chain", rec) if proof else None
        if source is None:
            packet = await retrieve(root, p, custom)
            menu = scripts(p, packet)
            orders = Controller(weights).predict(*inputs(p, packet))
            rec.update(packet=packet, menu=menu, orders=orders, model_sha=sha(weights / "models.json"))

            def call(messages):
                with local_model(server, gguf, out / "runtime.log") as model:
                    return model(messages)

            source = execute(gym, p, packet, menu, orders, mode, rec, call if server else None)
    if source:
        (out / "proof.lean").write_bytes(source.encode())
    rec.update(accepted=bool(source), elapsed_s=perf_counter() - t)
    save(out / "result.json", rec)
    print(
        p.name,
        rec["accepted"],
        [t["worker"] for t in rec["trials"]],
        "controller calls",
        int(bool(rec["controller"])),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    for name in ("root", "weights", "custom", "out", "--server", "--gguf"):
        a.add_argument(name, type=Path)
    a.add_argument("--mode", choices=POLICIES, default="loop")
    asyncio.run(run(**vars(a.parse_args())))

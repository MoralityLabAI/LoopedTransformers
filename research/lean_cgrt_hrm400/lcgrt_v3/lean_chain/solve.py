"""Run the local relation expert before optionally entering the existing hybrid mesh."""

import argparse
import asyncio
from dataclasses import asdict
from pathlib import Path

from lcgrt_v3.lean_guidance.mine import config
from lcgrt_v3.lean_mesh.search import accept, source_for
from lcgrt_v3.lean_mesh.service import custom_problem
from lcgrt_v3.leandojo_gym import LeanDojoPantographGym

from .corpus import MODES, save
from .service import client, request


async def route(folder, custom, out, mode="plan", budget=8, fallback=None, server=None, gguf=None):
    if (bool(server) != bool(gguf)) or (server and not fallback):
        raise ValueError("A controller needs --fallback, --server and --gguf together")
    p = custom_problem(custom)
    out.mkdir(parents=True, exist_ok=False)
    async with client(folder, custom) as session:
        record = await request(session, p, mode, budget)
    proof = record["proof"]
    ok = False
    if proof:
        source = source_for(p, proof)
        with LeanDojoPantographGym(config()) as gym:
            record["versions"] = {k: v for k, v in gym.ping().items() if k.endswith("version")}
            cert = gym.certify_proof("", proof, prefix_code=p.prefix, theorem_name=p.name, imports=p.imports)
            ok = accept(cert, source)
            record["cert"] = asdict(cert)
        if ok:
            (out / "proof.lean").write_bytes(source.encode())
    record.update(accepted=ok, name=p.name, model_calls=0)
    save(out / "chain.json", record)
    print(p.name, mode, record["packet"]["status"], "accepted", ok)
    if not ok and fallback:
        from lcgrt_v3.lean_hybrid.solve import solve

        await solve(fallback, custom, out / "fallback", server, gguf)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("folder", "custom", "out", "--fallback", "--server", "--gguf"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--mode", choices=MODES, default="plan")
    parser.add_argument("--budget", type=int, default=8)
    asyncio.run(route(**vars(parser.parse_args())))

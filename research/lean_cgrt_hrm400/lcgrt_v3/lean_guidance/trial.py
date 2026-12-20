"""Paired development trial. Run plans are frozen before the first statement is loaded."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from time import perf_counter

from lcgrt_v3.lean_mesh.director import local_model
from lcgrt_v3.lean_mesh.search import source_for
from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.leandojo_gym import LeanDojoPantographGym

from .curate import client, manifest
from .mine import config
from .planner import solve
from .split import digest, save

MODES = ("hybrid", "lexical")
LIMITS = {"budget": 20, "max_depth": 6, "byte_limit": 1500, "wall_s": 75, "model_limit": 1}
SCOPE = {
    "schema_version": 1,
    "experiment_id": "lean-guidance-modules-v1",
    "target_population": "One 2 to 6 block development statement per fresh Resolutions module with earlier declarations",
    "evaluation_mode": "sampled",
    "alpha": "0.05",
    "minimum_effect": "0.05",
    "planned_comparisons": 1,
    "hypothesis_preregistered": False,
    "sealed_readout": False,
    "clusters_independent": False,
    "exchangeable_pair_labels": False,
}


def fingerprint(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**22), b""):
            h.update(block)
    return h.hexdigest()


def plan(folder, tasks, hashes, server, gguf):
    return {
        "modes": list(MODES),
        "limits": LIMITS,
        "artifacts": hashes,
        "tasks": [
            {"key": p.key, "name": p.name, "module": p.module, "prefix_sha256": digest(p.prefix)}
            for p in tasks.values()
        ],
        "controller": {
            "gguf": gguf.name,
            "gguf_sha256": fingerprint(gguf),
            "llama_server_sha256": sha(server),
            "temperature": 0,
            "completion_limit": 112,
            "seed": 17,
        },
        "purpose": "development only",
        "order": "rotate by task",
        "endpoint": "standalone accepted proof",
    }


def freeze(path, obj):
    if path.exists():
        if json.loads(path.read_bytes()) != obj:
            raise ValueError(f"Plan mismatch at {path.name}")
    else:
        save(path, obj)


def summary(record):
    return {k: v for k, v in record.items() if k not in ("steps", "queries", "certificates")}


def root_state(gym, p):
    gym.drop_states()
    roots = gym.load_sorry(p.prefix + "  sorry\n", file_path=p.path)
    if len(roots) != 1 or not roots[0].goals:
        raise ValueError("No unique root")
    return roots[0]


async def run(folder, out, server, gguf):
    tasks, hashes = manifest(folder)
    out.mkdir(exist_ok=True, parents=True)
    freeze(out / "plan.json", plan(folder, tasks, hashes, server, gguf))
    freeze(out / "scope.json", SCOPE)
    print("Frozen", len(tasks), "queries", sha(out / "plan.json"), flush=True)
    rows = []
    async with client(folder) as session:
        log = out / f"runtime-{len(list(out.glob('runtime-*.log')))}.log"
        with LeanDojoPantographGym(config()) as gym, local_model(server, gguf, log) as generate:
            freeze(out / "versions.json", {k: v for k, v in gym.ping().items() if k.endswith("version")})
            for idx, p in enumerate(tasks.values()):
                root = None
                for mode in MODES[idx % 2 :] + MODES[: idx % 2]:
                    path = out / f"{p.key}-{mode}.json"
                    if path.exists():
                        rows.append(summary(json.loads(path.read_bytes())))
                        continue
                    start = perf_counter()
                    if root is None:
                        try:
                            root = root_state(gym, p)
                        except (RuntimeError, ValueError, TimeoutError) as err:
                            record = {
                                "accepted": False,
                                "kernel_calls": 0,
                                "elapsed_s": 0.0,
                                "load_failure": type(err).__name__,
                            }
                    load_time = perf_counter() - start
                    if root is not None:
                        record = await solve(gym, session, p, root, mode, generate, **LIMITS)
                        record["root"] = root.state_hash
                        if record["stop"] == "timeout":
                            root = None
                    record.update(task=p.key, name=p.name, module=p.module, mode=mode, load_s=load_time)
                    if record["accepted"]:
                        path.with_suffix(".lean").write_bytes(source_for(p, record["proof"]).encode())
                    save(path, record)
                    rows.append(summary(record))
                    print(
                        idx + 1,
                        mode,
                        p.name.split(".")[-1],
                        record.get("stop", "load_failure"),
                        record["kernel_calls"],
                        record.get("model_tokens", 0),
                        round(record["elapsed_s"], 1),
                        record.get("proof", []),
                        flush=True,
                    )
    freeze(out / "summary.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("folder", "out", "server", "gguf"):
        parser.add_argument(name, type=Path)
    asyncio.run(run(**vars(parser.parse_args())))

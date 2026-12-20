"""Run equal-budget proof searches with two MCP premise policies."""

import argparse
import asyncio
import json
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

from lcgrt_v3.lean_guidance.mine import config
from lcgrt_v3.lean_guidance.planner import solve
from lcgrt_v3.lean_guidance.split import digest, save
from lcgrt_v3.lean_guidance.trial import SCOPE, fingerprint, freeze, root_state, summary
from lcgrt_v3.lean_mesh.director import local_model
from lcgrt_v3.lean_mesh.search import source_for
from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.leandojo_gym import LeanDojoPantographGym

from .service import artifacts, client, registry

MODES = ("loop", "name")
SCOPE_NEW = {
    **SCOPE,
    "experiment_id": "lean-type-retrieval-v1",
    "target_population": "24 unsealed Desingularization statements from distinct single-parent modules, 1 to 8 source blocks",
}
LIMITS = {"budget": 20, "byte_limit": 1500, "max_depth": 6, "wall_s": 90}


def inputs(folder, custom=None):
    tasks = registry(folder, custom)
    return tasks, {
        "artifacts": artifacts(folder),
        "tasks": [
            {"key": p.key, "name": p.name, "module": p.module, "prefix": digest(p.prefix)}
            for p in tasks.values()
        ],
    }


async def run(folder, out, server=None, gguf=None, custom=None):
    if bool(gguf) != bool(server):
        raise ValueError("Specify both server and gguf")
    tasks, manifest = inputs(folder, custom)
    limits = dict(LIMITS, model_limit=int(bool(server)))
    modes = ("loop",) if custom else MODES
    controller = None
    if server:
        controller = {
            "model": gguf.name,
            "gguf": fingerprint(gguf),
            "server": sha(server),
            "seed": 17,
            "temperature": 0,
            "max_tokens": 112,
        }
    out.mkdir(exist_ok=True, parents=True)
    plan = dict(
        **manifest,
        modes=list(modes),
        controller=controller,
        limits=limits,
        global_search=False,
        custom=bool(custom),
    )
    freeze(out / "plan.json", plan)
    if not custom:
        freeze(out / "scope.json", SCOPE_NEW)
    print("Frozen", len(tasks), "queries", sha(out / "plan.json"), flush=True)
    rows = []
    async with client(folder, custom) as session:
        log = out / f"runtime-{len(list(out.glob('runtime-*.log')))}.log"
        llm = local_model(server, gguf, log) if server else nullcontext(None)
        with LeanDojoPantographGym(config()) as gym, llm as generate:
            freeze(out / "versions.json", {k: v for k, v in gym.ping().items() if k.endswith("version")})
            print("Runtime ready", flush=True)
            for index, p in enumerate(tasks.values()):
                root = None
                order = modes[index % len(modes) :] + modes[: index % len(modes)]
                for mode in order:
                    path = out / f"{p.key}-{mode}.json"
                    if path.exists():
                        rows.append(summary(json.loads(path.read_bytes())))
                        continue
                    start = perf_counter()
                    if root is None:
                        try:
                            root = root_state(gym, p)
                        except (RuntimeError, TimeoutError, ValueError) as exc:
                            record = {
                                "accepted": False,
                                "kernel_calls": 0,
                                "elapsed_s": 0.0,
                                "load_failure": type(exc).__name__,
                            }
                    load_s = perf_counter() - start
                    if root:
                        record = await solve(
                            gym, session, p, root, mode, generate, allow_global_search=False, **limits
                        )
                        record["root"] = root.state_hash
                        if record["stop"] == "timeout":
                            root = None
                    record.update(task=p.key, name=p.name, module=p.module, mode=mode, load_s=load_s)
                    if record["accepted"]:
                        path.with_suffix(".lean").write_bytes(source_for(p, record["proof"]).encode())
                    save(path, record)
                    rows.append(summary(record))
                    print(
                        index + 1,
                        mode,
                        p.key,
                        record.get("stop", "load"),
                        record["kernel_calls"],
                        record.get("model_tokens", 0),
                        record.get("proof", []),
                        flush=True,
                    )
    freeze(out / "summary.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("folder", "out", "--server", "--gguf", "--custom"):
        parser.add_argument(field, type=Path)
    asyncio.run(run(**vars(parser.parse_args())))

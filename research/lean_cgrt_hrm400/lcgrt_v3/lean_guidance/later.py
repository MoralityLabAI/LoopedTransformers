"""Apply the fixed transfer rules to all later tactic statements in the same development files."""

import argparse
import json
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

from lcgrt_v3.lean_mesh.context import Problem, rs
from lcgrt_v3.leandojo_gym import LeanDojoPantographGym

from . import analogy, transfer
from .mine import config
from .split import digest, problems, save


def later_tasks(queries, sources):
    for p in queries.values():
        src = sources[p.path]
        if not src.startswith(p.prefix):
            raise ValueError("Changed source file")
        for t in rs.extract_tactic_theorems_from_source(p.path, src, split="dev_val"):
            if t.line > p.line:
                yield Problem.from_task(t)


def run(folder, sources, out):
    original = problems(folder / "fresh/queries.json")
    later = list(later_tasks(original, json.loads(sources.read_bytes())))
    out.mkdir(exist_ok=False, parents=True)
    save(out / "inputs.json", [asdict(p) for p in later])
    plan = {
        p.key: {
            "module": p.module,
            "line": p.line,
            "prefix_sha256": digest(p.prefix),
            "proposals": analogy.propose(p),
        }
        for p in later
    }
    save(out / "plan.json", plan)
    print(
        "Later statements",
        len(later),
        "modules",
        len({p.module for p in later}),
        "with proposals",
        sum(bool(r["proposals"]) for r in plan.values()),
        flush=True,
    )
    results = []
    with ExitStack() as stack:
        gym = None
        for p in later:
            queue = list(plan[p.key]["proposals"])
            if queue and gym is None:
                gym = stack.enter_context(LeanDojoPantographGym(config()))
                save(out / "versions.json", {k: v for k, v in gym.ping().items() if k.endswith("version")})
            accepted, certs = transfer.attempt(gym, p, queue, True)
            if accepted:
                (out / (p.key + ".lean")).write_bytes(transfer.source_for(p, accepted).encode())
            record = {
                "task": p.key,
                "name": p.name,
                "proof": accepted,
                "accepted": bool(accepted),
                "certificates": certs,
                "fallback": None,
            }
            results.append(record)
            if certs:
                print(p.key, p.name.split(".")[-1], len(certs), bool(accepted), flush=True)
    save(out / "summary.json", results)
    print("Accepted", sum(r["accepted"] for r in results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("folder", "sources", "out"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))

"""Preflight evaluation statements without running proof search."""

import argparse
from pathlib import Path
from time import perf_counter

from lcgrt_v3.lean_guidance.mine import config
from lcgrt_v3.lean_guidance.split import digest, save
from lcgrt_v3.lean_guidance.trial import root_state
from lcgrt_v3.leandojo_gym import LeanDojoPantographGym

from .corpus import load


def run(panel, out):
    tasks = load(panel)
    results = []
    with LeanDojoPantographGym(config()) as gym:
        print("Ready", gym.ping()["lean_version"], flush=True)
        for p in tasks.values():
            row = {"key": p.key, "prefix": digest(p.prefix)}
            start = perf_counter()
            try:
                root = root_state(gym, p)
                goal = root.goals[0]
                row.update(
                    root=root.state_hash, target=goal.target, variables=goal.variables, n_goals=root.n_goals
                )
            except (RuntimeError, ValueError, TimeoutError) as error:
                row.update(error=str(error)[:350])
            results.append(row)
            print(
                len(results),
                p.key,
                "loaded" if "root" in row else row["error"][:111],
                round(perf_counter() - start, 2),
                flush=True,
            )
    save(out, results)
    print("Loaded", sum("root" in r for r in results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", type=Path)
    parser.add_argument("out", type=Path)
    run(**vars(parser.parse_args()))

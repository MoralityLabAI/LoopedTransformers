"""Reproduce the frozen comparison using the local global-benchmark archive."""
import argparse
from pathlib import Path
import subprocess
import sys

from cohort import HERE, freeze
from search import search
from verify import score, check

sys.path.insert(0, str(HERE.parents[1]))
from benchmark import lean_env


def run(base, out, lean, packages):
    env = lean_env(packages, lean)
    out.mkdir(parents=True, exist_ok=False)
    cmd = [lean, "--run", "../Extract.lean"]
    subprocess.run([*cmd, HERE/"modules.txt", out/"pool.jsonl", "--fresh", packages/"mathlib"],
                   cwd=HERE.parent, env=env, check=True)
    freeze(base, out)
    search(base, out)
    subprocess.run([*cmd, out/"required.txt", out/"replay.jsonl", "--global", out/"plan.jsonl",
                    packages/"mathlib"], cwd=HERE.parent, env=env, check=True)
    score(check(base, out), out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--lean", type=Path, required=True)
    parser.add_argument("--packages", type=Path, required=True)
    p = parser.parse_args()
    run(p.base.resolve(), p.out.resolve(), p.lean.resolve(), p.packages.resolve())

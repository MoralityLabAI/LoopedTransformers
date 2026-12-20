"""CPU-only benchmark. Uses installed Lean and cached Mathlib, never runs Lake."""
import argparse
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from benchmark import lean_env


def run(root, lean, packages):
    env = lean_env(packages, lean)
    lib = packages/"mathlib"
    root.mkdir(parents=True, exist_ok=False)

    def call(*args):
        subprocess.run(args, env=env, cwd=HERE, check=True)

    call(sys.executable, "catalog.py", lean, lib, root/"catalog")
    call(lean, "--run", "../Extract.lean", "../modules.txt", root/"sites.jsonl", "--sites")
    call(sys.executable, "index.py", root)
    call(sys.executable, "rank.py", root)
    call(lean, "--run", "../Extract.lean", root/"required.txt", root/"replay.jsonl",
         "--global", root/"plan.jsonl", lib)
    call(sys.executable, "audit.py", root)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--lean", type=Path, required=True)
    p.add_argument("--packages", type=Path, required=True)
    args = p.parse_args()
    run(args.root.resolve(), args.lean.resolve(), args.packages.resolve())

"""Recompile one emitted witness per solved evaluation target in a fresh Lean process.

Run from the trusted Lake project using lake env python3. No ML dependencies.
"""

import argparse
import json
import re
import subprocess
from hashlib import sha256
from pathlib import Path


def verify(path):
    source = path.read_bytes()
    text = source.decode()
    if not text.startswith("import Mathlib\n") or text.count("#print axioms ") != 1:
        raise ValueError("Unexpected source")
    name = text.strip().split("#print axioms ")[-1].removeprefix("_root_.")
    p = subprocess.run(
        ["lean", str(path.resolve())], check=False, capture_output=True, encoding="utf8", timeout=300
    )
    output = " ".join(p.stdout.split())
    match = re.search(
        r"'([^ ]+)' (?:does not depend on any axioms|depends on axioms: \[([^]]+)\])\s*$", output
    )
    if (
        p.returncode
        or p.stderr
        or not match
        or not (match[1] == name or match[1].endswith("." + name))
        or (match[2] and set(match[2].split(", ")) - {"propext", "Classical.choice", "Quot.sound"})
        or source != path.read_bytes()
    ):
        raise ValueError(f"{path.name} {p.returncode} {p.stderr[:200]} {output[-500:]}")
    return {"file": path.name, "sha256": sha256(source).hexdigest(), "report": match[0]}


def representatives(folder):
    runs = json.loads((folder / "scores" / "rollouts.json").read_bytes())
    for key, data in runs.items():
        options = sorted((folder / "scores" / "proofs").glob(key + "-*.lean"))
        if not options:
            continue
        worker = next(
            (
                data[m]["winner"]
                for m in ("loop", "mesh", "controller", "single", "prior", "fixed")
                if data[m]["winner"]
            ),
            None,
        )
        yield options[0].with_name(f"{key}-{worker}.lean") if worker else options[0]
    yield from sorted((folder / "reduction").glob("*.lean"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    a = parser.parse_args()
    with a.dest.open("x", encoding="utf8") as stream:
        for path in representatives(a.folder):
            result = verify(path)
            print(json.dumps(result), file=stream, flush=True)
            print(path.name, flush=True)

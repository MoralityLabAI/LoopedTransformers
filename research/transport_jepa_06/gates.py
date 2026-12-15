"""EvalMath strict gates. A blocked verdict is expected and preserved."""

import argparse
import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

from analyse import write


def gate(evalmath, folder):
    preflight = evalmath / "skills/evalmath-mechinterp-power/scripts/preflight.py"
    bridge = Path("../../research_gym/scripts/evalmath_fsi_gate.py")
    env = {**os.environ, "PYTHONPATH": str(evalmath.resolve() / "src")}

    def run(cmd):
        return subprocess.run([sys.executable, *cmd], env=env, check=False).returncode

    p = run(
        [
            preflight,
            "--pilot",
            folder / "preflight.json",
            "--out",
            folder / "gate.json",
            "--strict",
            "--report",
        ]
    )
    cases = folder / "cases.jsonl"
    f = run(
        [
            bridge,
            "--cases",
            cases,
            "--registration",
            "fsi.json",
            "--report",
            folder / "fsi_result.json",
            "--require-confirmed",
        ]
    )
    assert p == f == 2
    a, b = [
        json.loads((folder / k).read_text()) for k in ("gate.json", "fsi_result.json")
    ]
    assert a["statistical_gate"] == "BLOCKED" and not a["confirmation_authorized"]
    assert (
        b["n_cases"] == 30720 and b["n_clusters"] == 60 and b["verdict"] != "confirmed"
    )
    write(folder / "gate.json", a)
    write(folder / "fsi_result.json", b)
    write(folder / "exit.json", {"preflight": p, "fsi": f})
    (folder / "cases.jsonl.gz").write_bytes(gzip.compress(cases.read_bytes(), mtime=0))
    print(a["verdict"], a["reasons"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("evalmath", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    gate(args.evalmath, args.folder)

"""Reproducible master runner for BASIL-GAUNTLET-01 (Stages A through G, resumable)."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser(description="Run BASIL-GAUNTLET-01 stages A..G with atomic resume.")
    ap.add_argument(
        "--stages",
        nargs="+",
        default=["AB", "C", "D", "E", "E2", "F", "G"],
        choices=["AB", "C", "D", "E", "E2", "F", "G"],
    )
    args = ap.parse_args()
    script_map = {
        "AB": "run_stage_a_b.py",
        "C": "run_stage_c.py",
        "D": "run_stage_d.py",
        "E": "run_stage_e.py",
        "E2": "run_stage_e2_qualified.py",
        "F": "run_stage_f.py",
        "G": "run_stage_g.py",
    }
    for stage in args.stages:
        cmd = [sys.executable, str(ROOT / script_map[stage])]
        print(f"\n>>> Running Stage {stage}: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

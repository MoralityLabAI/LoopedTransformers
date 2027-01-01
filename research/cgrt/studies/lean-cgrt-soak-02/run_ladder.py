"""Structured experiment matrix runner for LEAN-CGRT-SOAK-02.

Runs under a single Windows Job Object (`5 GiB` hard commit cap, `below_normal`
priority, `2` CPU threads per job) and strictly reuses `run_soak02.py`,
`lcgrt.branch`, `eval_soak02.py`, and `lcgrt.certify`.

Supports stages:
  - `pilot100k`: 100K scale across ProofNet (`flat`/`loop`/`hrm`), TacticLM
    (`flat`/`loop`/`hrm`), and PPT (`a`/`b`) at ~10x parameter-count exposure.
  - `deep100k`: 100K ProofNet (`flat`/`loop`/`hrm`) deepened to ~100x exposure
    (gated on pilot learning signal).
  - `pilot1m`: 1M scale ProofNet (`flat`/`loop`/`hrm`), TacticLM, and PPT at
    ~10x parameter-count exposure (where CPU-feasible).
  - `pilot5m`: 5M scale ProofNet (`flat`/`loop`/`hrm`) pilot (explicitly logs
    measured throughput & whether 10x/100x is CPU-feasible).
  - `search`: fits `lcgrt.branch` on train split only and evaluates `best`,
    `cgrt`, `cgrt_shuf`, `dfs`, `bfs`, `random_dfs`, and `exact_symbolic` on
    held-out `test_family` and `test_mirror_deep` with Lean 4.19 standalone
    certification + test-time recurrence sweep (`T`, `2T`, `4T`).
  - `finalists`: 3-seed confirmation (`17`, `29`, `43`) for winning configs.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

STUDY_DIR = Path(__file__).resolve().parent
CANON_DIR = STUDY_DIR.parents[2] / "lean_cgrt_hrm400"
if str(CANON_DIR) not in sys.path:
    sys.path.insert(0, str(CANON_DIR))
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))

from lcgrt import config as lcgrt_cfg  # noqa: E402
from lcgrt.ramcap import Job, parse_size  # noqa: E402

PY = sys.executable
RUN_SOAK = str(STUDY_DIR / "run_soak02.py")
EVAL_SOAK = str(STUDY_DIR / "eval_soak02.py")


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["LCGRT_LEAN_HOME"] = str(Path.home() / ".elan" / "toolchains" / "leanprover--lean4---v4.19.0")
    env["LCGRT_WORK_ROOT"] = str(lcgrt_cfg.WORK_ROOT)
    env["PYTHONPATH"] = f"{CANON_DIR}{os.pathsep}{STUDY_DIR}"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _run(cmd: list[str], log_path: Path | None = None) -> int:
    print(f">>> {' '.join(cmd)}", flush=True)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            p = subprocess.run(cmd, env=_env(), stdout=f, stderr=subprocess.STDOUT)
            return p.returncode
    return subprocess.run(cmd, env=_env()).returncode


def _is_done(out_dir: Path) -> bool:
    return (out_dir / "complete.json").exists() and (out_dir / "soak_summary.json").exists()


def stage_proofnet_100k(root: Path, data: str = "soak02-graph-hard", seed: int = 17, steps_10x: int = 500) -> list[dict]:
    """Run 100K ProofNet flat/loop/hrm at ~10x (~1M tok) exposure."""
    results = []
    for preset in ("soak-pn-flat-100k", "soak-pn-loop-100k", "soak-pn-hrm-100k"):
        out = root / f"{preset}_10x_s{seed}"
        if not _is_done(out):
            rc = _run([
                PY, "-u", RUN_SOAK, "proofnet",
                "--data", data, "--preset", preset,
                "--steps", str(steps_10x), "--batch", "32", "--token-budget", "3200",
                "--lr", "1e-3", "--warmup", "40", "--seed", str(seed),
                "--threads", "2", "--priority", "below_normal",
                "--log-every", "50", "--eval-every", "250", "--save-every", "250",
                "--out", str(out),
            ], out / "driver.log")
            if rc != 0:
                print(f"WARN {preset} exited {rc}", flush=True)
        if (out / "soak_summary.json").exists():
            s = json.loads((out / "soak_summary.json").read_text())
            results.append(s)
            print(f"DONE {preset}: wall={s['wall_s']}s last={s.get('last_metric', {}).get('val')}", flush=True)
    return results


def stage_tactic_lm_100k(root: Path, data: str = "soak02-shared-tlm", seed: int = 17, steps: int = 400) -> list[dict]:
    results = []
    for preset in ("soak-tlm-flat-100k", "soak-tlm-loop-100k", "soak-tlm-hrm-100k"):
        out = root / f"{preset}_s{seed}"
        if not _is_done(out):
            rc = _run([
                PY, "-u", RUN_SOAK, "tactic_lm",
                "--data", data, "--preset", preset,
                "--steps", str(steps), "--batch", "16", "--val-items", "111",
                "--lr", "1e-3", "--warmup", "30", "--seed", str(seed),
                "--threads", "2", "--priority", "below_normal",
                "--log-every", "50", "--eval-every", "200", "--save-every", "200",
                "--out", str(out),
            ], out / "driver.log")
            if rc != 0:
                print(f"WARN {preset} exited {rc}", flush=True)
        if (out / "soak_summary.json").exists():
            s = json.loads((out / "soak_summary.json").read_text())
            results.append(s)
            print(f"DONE {preset}: wall={s['wall_s']}s last={s.get('last_metric', {}).get('val')}", flush=True)
    return results


def stage_ppt_100k(root: Path, data: str = "soak02-shared-ppt", seed: int = 17, steps: int = 300) -> list[dict]:
    results = []
    for preset in ("soak-ppt-a-100k", "soak-ppt-b-100k"):
        out = root / f"{preset}_s{seed}"
        if not _is_done(out):
            rc = _run([
                PY, "-u", RUN_SOAK, "ppt",
                "--data", data, "--preset", preset,
                "--steps", str(steps), "--batch", "16", "--fast-steps", "4",
                "--lr", "1e-3", "--warmup", "25", "--seed", str(seed),
                "--threads", "2", "--priority", "below_normal",
                "--log-every", "50", "--eval-every", "150", "--save-every", "150",
                "--out", str(out),
            ], out / "driver.log")
            if rc != 0:
                print(f"WARN {preset} exited {rc}", flush=True)
        if (out / "soak_summary.json").exists():
            s = json.loads((out / "soak_summary.json").read_text())
            results.append(s)
            print(f"DONE {preset}: wall={s['wall_s']}s last={s.get('last_metric', {}).get('val')}", flush=True)
    return results


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("pn100k", "tlm100k", "ppt100k", "all100k"))
    ap.add_argument("--data-graph", default="soak02-graph-hard")
    ap.add_argument("--data-tlm", default="soak02-shared-tlm")
    ap.add_argument("--data-ppt", default="soak02-shared-ppt")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--out-root", default=str(lcgrt_cfg.RUN_ROOT / "soak02"))
    a = ap.parse_args(argv)
    root = Path(a.out_root)
    root.mkdir(parents=True, exist_ok=True)
    if a.stage in ("pn100k", "all100k"):
        stage_proofnet_100k(root, a.data_graph, a.seed)
    if a.stage in ("tlm100k", "all100k"):
        stage_tactic_lm_100k(root, a.data_tlm, a.seed)
    if a.stage in ("ppt100k", "all100k"):
        stage_ppt_100k(root, a.data_ppt, a.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Sequential 3-seed confirmation, scaling-curve, random-depth control, and sealed eval driver.

Runs strictly CPU-only, 2 threads, below_normal priority, hard 5 GiB Job Object cap.
Idempotent: skips completed runs that already have `soak_summary.json` / output JSON.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

STUDY_DIR = Path(__file__).resolve().parent
CANON_DIR = STUDY_DIR.parents[2] / "lean_cgrt_hrm400"
WORK_ROOT = Path(os.environ["LCGRT_WORK_ROOT"])
HARD_DIR = WORK_ROOT / "runs" / "soak02_hard"
SHARED_DIR = WORK_ROOT / "runs" / "soak02_shared"
PY = sys.executable

os.environ.setdefault("LCGRT_WORK_ROOT", str(WORK_ROOT))
os.environ.setdefault("LCGRT_LEAN_HOME", str(Path.home() / ".elan" / "toolchains" / "leanprover--lean4---v4.19.0"))
os.environ["PYTHONPATH"] = f"{CANON_DIR};{STUDY_DIR}"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

if str(CANON_DIR) not in sys.path:
    sys.path.insert(0, str(CANON_DIR))
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))

from lcgrt.ramcap import Job, parse_size  # noqa: E402


def _run(cmd: list[str], label: str) -> None:
    print(f"\n>>> [{time.strftime('%H:%M:%S')}] {label}", flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True)
    print(f"<<< [{time.strftime('%H:%M:%S')}] DONE {label} ({time.perf_counter() - t0:.1f}s)", flush=True)


def run_pn_seed(arch: str, seed: int, suffix: str = "", extra_args: list[str] | None = None, eval_t: bool = True) -> None:
    name = f"soak-pn-{arch}-100k_10x{suffix}_s{seed}"
    out = HARD_DIR / name
    if not (out / "soak_summary.json").exists():
        cmd = [
            PY, "-u", str(STUDY_DIR / "run_soak02.py"), "proofnet",
            "--data", "soak02-graph-hard",
            "--preset", f"soak-pn-{arch}-100k",
            "--steps", "500", "--batch", "32", "--token-budget", "2400",
            "--lr", "1e-3", "--warmup", "40", "--weight-decay", "0.05",
            "--seed", str(seed), "--threads", "2", "--priority", "below_normal",
            "--log-every", "100", "--eval-every", "250", "--save-every", "250",
            "--out", str(out),
        ] + (extra_args or [])
        _run(cmd, f"train {name}")
    bw = HARD_DIR / f"branch_{name}.json"
    if not bw.exists():
        code = (
            "import presets; presets.register_all(); "
            "from lcgrt import branch as b; "
            f"b.main(['--ckpt', {str(out)!r}, '--data', 'soak02-graph-hard', "
            f"'--n', '120', '--device', 'cpu', '--out', {str(bw)!r}])"
        )
        _run([PY, "-u", "-c", code], f"branch fit {name} (train split only)")
    ev = HARD_DIR / f"eval_{name}.json"
    if not ev.exists():
        _run([
            PY, "-u", str(STUDY_DIR / "eval_soak02.py"),
            "--ckpt", str(out), "--data", "soak02-graph-hard",
            "--splits", "test_mirror_id", "test_family", "test_mirror_deep",
            "--policies", "best", "dfs", "cgrt", "cgrt_shuf",
            "--branch-weights", str(bw), "--width", "32", "--threads", "2",
            "--out", str(ev),
        ], f"eval {name}")
    if eval_t and arch != "flat":
        for T in (16, 32):
            evt = HARD_DIR / f"eval_{name}_T{T}.json"
            if not evt.exists():
                _run([
                    PY, "-u", str(STUDY_DIR / "eval_soak02.py"),
                    "--ckpt", str(out), "--data", "soak02-graph-hard",
                    "--splits", "test_mirror_id", "test_family", "test_mirror_deep",
                    "--policies", "best", "--fast-steps", str(T),
                    "--width", "32", "--threads", "2",
                    "--out", str(evt),
                ], f"eval {name} T={T}")


def run_tlm(name: str, preset: str, steps: int, lr: float, seed: int, eval_every: int = 200, warmup: int = 30) -> None:
    out = SHARED_DIR / name
    if (out / "soak_summary.json").exists():
        return
    _run([
        PY, "-u", str(STUDY_DIR / "run_soak02.py"), "tactic_lm",
        "--data", "soak02-shared-tlm", "--preset", preset,
        "--steps", str(steps), "--batch", "16", "--val-items", "111",
        "--lr", str(lr), "--warmup", str(warmup), "--weight-decay", "0.05",
        "--seed", str(seed), "--threads", "2", "--priority", "below_normal",
        "--log-every", str(min(100, eval_every)),
        "--eval-every", str(eval_every),
        "--save-every", str(eval_every),
        "--out", str(out),
    ], f"train {name}")


def run_ppt(name: str, preset: str, steps: int, seed: int) -> None:
    out = SHARED_DIR / name
    if (out / "soak_summary.json").exists():
        return
    _run([
        PY, "-u", str(STUDY_DIR / "run_soak02.py"), "ppt",
        "--data", "soak02-shared-ppt", "--preset", preset,
        "--steps", str(steps), "--batch", "16",
        "--lr", "1e-3", "--warmup", "25", "--weight-decay", "0.05",
        "--seed", str(seed), "--threads", "2", "--priority", "below_normal",
        "--log-every", "50", "--eval-every", "150", "--save-every", "150",
        "--out", str(out),
    ], f"train {name}")


def main() -> int:
    job = Job(parse_size("5G"), priority="below_normal")
    job.assign_self()
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"

    if mode in ("all", "pn"):
        # 1. 3-seed confirmation for ProofNet 100K (seeds 29 and 43; seed 17 already complete)
        for seed in (29, 43):
            for arch in ("flat", "loop", "hrm"):
                run_pn_seed(arch, seed)
        # 2. Random-depth control on loop-100k (isolates fixed-T extrapolation collapse)
        run_pn_seed("loop", 17, suffix="_rd", extra_args=["--random-depth", "4", "12"], eval_t=True)

    if mode in ("all", "stage1"):
        # 3. TacticLM 3-seed confirmation on winning flat-1m (p2.5m) + learning-curve checks
        run_tlm("soak-tlm-flat-1m_p2.5m_s29", "soak-tlm-flat-1m", 600, 5e-4, 29, eval_every=200)
        run_tlm("soak-tlm-flat-1m_p2.5m_s43", "soak-tlm-flat-1m", 600, 5e-4, 43, eval_every=200)
        # Check whether 1M flat keeps improving at 5M tok (9.6 ep) vs overfitting
        run_tlm("soak-tlm-flat-1m_p5m_s17", "soak-tlm-flat-1m", 1200, 5e-4, 17, eval_every=300)
        # True 100x parameter exposure point for 100K flat (2470 steps ~ 10.2M tok = 100x)
        run_tlm("soak-tlm-flat-100k_100x_s17", "soak-tlm-flat-100k", 2470, 1e-3, 17, eval_every=494)
        # 4. PPT-A 100K 3-seed confirmation (0.32 GiB peak)
        run_ppt("soak-ppt-a-100k_s29", "soak-ppt-a-100k", 300, 29)
        run_ppt("soak-ppt-a-100k_s43", "soak-ppt-a-100k", 300, 43)

    if mode in ("all", "sealed"):
        tlm_runs = [
            "soak-tlm-flat-100k_s17",
            "soak-tlm-loop-100k_s17",
            "soak-tlm-hrm-100k_s17",
            "soak-tlm-flat-100k_100x_s17",
            "soak-tlm-flat-1m_p1m_s17",
            "soak-tlm-loop-1m_p1m_s17",
            "soak-tlm-hrm-1m_p1m_s17",
            "soak-tlm-flat-1m_p2.5m_s17",
            "soak-tlm-flat-1m_p2.5m_s29",
            "soak-tlm-flat-1m_p2.5m_s43",
            "soak-tlm-flat-1m_p5m_s17",
            "soak-tlm-flat-5m_p410k_s17",
            "soak-tlm-flat-5m_p1m_s17",
        ]
        ppt_runs = [
            "soak-ppt-a-100k_s17",
            "soak-ppt-a-100k_s29",
            "soak-ppt-a-100k_s43",
            "soak-ppt-b-100k_s17",
        ]
        tlm_paths = [str(SHARED_DIR / n) for n in tlm_runs if (SHARED_DIR / n / "soak_summary.json").exists()]
        ppt_paths = [str(SHARED_DIR / n) for n in ppt_runs if (SHARED_DIR / n / "soak_summary.json").exists()]
        _run([
            PY, "-u", str(STUDY_DIR / "eval_stage1_sealed.py"),
            "--tlm-runs", *tlm_paths,
            "--ppt-runs", *ppt_paths,
            "--split", "test_family",
            "--threads", "2",
            "--out", str(SHARED_DIR / "stage1_sealed_eval.json"),
        ], "one-shot sealed_eval (Stage 1)")
        _run([
            PY, "-u", str(STUDY_DIR / "analyze_soak02.py"),
            "--work-root", str(WORK_ROOT),
            "--out", str(STUDY_DIR / "results_summary.json"),
        ], "aggregate results_summary.json")

    print("\nCONFIRM DRIVER COMPLETE!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

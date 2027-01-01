"""Orchestrate Track B scaling ladder (1M -> 10M -> 50M -> 200M, flat vs looped RLT).

Supports `--train-only` (back-to-back GPU training, zero idle time!) and
`--eval-only` (bpb + prove.exe + standalone lean.exe verification). Default runs both
with `--skip-whole-proof` so routine ladder evals stay fast.

Resumable: skips completed runs (`summary.json` + `best.pt`) and resumes any
run with `latest.pt`.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

PY = sys.executable
STUDY_DIR = Path(__file__).resolve().parent
DATA_ROOT = Path(r"D:\lean_math_scale_01")
RUNS_DIR = DATA_ROOT / "runs"
EVALS_DIR = DATA_ROOT / "evals"

# (run_name, preset, max_tokens, micro_batch, grad_accum, lr, grad_ckpt, max_wall_s)
# All runs share exact tokens_per_step = 32,768 (seq_len=512) and matched seed=17!
# Memory-tuned so 1m-50m all fit comfortably under ~1.8 GiB peak VRAM!
LADDER = [
    ("1m_flat",    "1m_flat",    30_000_000, 16,  4, 1.5e-3, False,  600),
    ("1m_loop2",   "1m_loop2",   30_000_000, 16,  4, 1.5e-3, False,  600),
    ("10m_flat",   "10m_flat",   40_000_000,  8,  8, 8.0e-4, True,   900),
    ("10m_loop2",  "10m_loop2",  40_000_000,  8,  8, 8.0e-4, True,  1200),
    ("10m_loop4",  "10m_loop4",  40_000_000,  8,  8, 6.0e-4, True,  1500),
    ("50m_flat",   "50m_flat",   50_000_000,  4, 16, 5.0e-4, True,  1800),
    ("50m_loop2",  "50m_loop2",  50_000_000,  4, 16, 4.0e-4, True,  2100),
    ("200m_flat",  "200m_flat",  50_000_000,  2, 32, 3.0e-4, True,  2400),
]


def run_cmd(cmd: list[str], label: str) -> int:
    print(f"\n================ {label} ================", flush=True)
    t0 = time.perf_counter()
    p = subprocess.run(cmd)
    print(f"================ {label} rc={p.returncode} ({time.perf_counter()-t0:.1f}s) ================\n", flush=True)
    return p.returncode


def main() -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    EVALS_DIR.mkdir(parents=True, exist_ok=True)
    args = sys.argv[1:]
    train_only = "--train-only" in args
    eval_only = "--eval-only" in args
    device = "cpu" if "--cpu-eval" in args else "cuda"
    with_wp = "--with-whole-proof" in args
    only = {a for a in args if not a.startswith("--")}

    for name, preset, max_tok, mb, ga, lr, gckpt, max_ws in LADDER:
        if only and name not in only:
            continue
        out_dir = RUNS_DIR / name
        summary_p = out_dir / "summary.json"
        best_p = out_dir / "best.pt"
        eval_p = EVALS_DIR / f"{name}.json"

        need_train = not eval_only
        if need_train and summary_p.exists() and best_p.exists():
            sm = json.loads(summary_p.read_text(encoding="utf-8"))
            if sm.get("stop_reason") in ("completed", "wall_time_cap") and sm.get("steps_done", 0) > 0:
                need_train = False

        if need_train:
            cmd = [
                PY, "-u", str(STUDY_DIR / "train_lean_lm.py"),
                "--preset", preset,
                "--out-dir", str(out_dir),
                "--seq-len", "512",
                "--micro-batch", str(mb),
                "--grad-accum", str(ga),
                "--max-tokens", str(max_tok),
                "--max-wall-s", str(max_ws),
                "--lr", str(lr),
                "--eval-every", "100",
                "--log-every", "20",
                "--save-every", "100",
                "--seed", "17",
                "--device", "cuda",
            ]
            if gckpt:
                cmd.append("--grad-ckpt")
            rc = run_cmd(cmd, f"TRAIN {name}")
            if rc != 0:
                print(f"WARN: train {name} exited rc={rc}; stopping ladder cleanly.", flush=True)
                sys.exit(rc)

        if not train_only and not eval_p.exists() and best_p.exists():
            cmd = [
                PY, "-u", str(STUDY_DIR / "eval_lean_scale.py"),
                "--mode", "eval_ckpt",
                "--ckpt", str(best_p),
                "--out", str(eval_p),
                "--device", device,
                "--budget", "64",
                "--max-depth", "6",
                "--beam", "8",
                "--auto-k", "8",
            ]
            if not with_wp:
                cmd.append("--skip-whole-proof")
            rc = run_cmd(cmd, f"EVAL {name}")
            if rc != 0:
                print(f"WARN: eval {name} exited rc={rc}; continuing to next model.", flush=True)

    print("LADDER FINISHED!", flush=True)


if __name__ == "__main__":
    main()

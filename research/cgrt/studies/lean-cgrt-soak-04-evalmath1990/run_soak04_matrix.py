"""LEAN-CGRT-SOAK-04 matrix trainer reusing canonical `lcgrt.tactic_lm.train`.

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`), `below_normal` priority, 5 GiB
Windows Job Object commit cap, zero forked trainer. Logs exact:
  - distinct corpus tokens (enc + dec separately)
  - total training tokens seen (enc + dec supervised separately)
  - exposure per parameter and corpus epochs equivalent
  - forward FLOPs/example & total training FLOPs estimate
  - val_bpb, greedy_exact, wall_s, peak_commit_gib, checkpoint SHA-256
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

STUDY_DIR = Path(__file__).resolve().parent
CANON_DIR = STUDY_DIR.parents[2] / "lean_cgrt_hrm400"
SOAK02_DIR = STUDY_DIR.parent / "lean-cgrt-soak-02"
for _p in (CANON_DIR, SOAK02_DIR, STUDY_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import soak04_presets as s04p  # noqa: E402
from lcgrt import config as lcgrt_cfg  # noqa: E402
from lcgrt import tactic_lm as lcgrt_tlm  # noqa: E402
from lcgrt.ramcap import Job, parse_size  # noqa: E402


def run_one(spec: Dict[str, Any], data_root: Path, runs_root: Path, threads: int, job: Job | None) -> Dict[str, Any]:
    out = runs_root / spec["name"]
    out.mkdir(parents=True, exist_ok=True)
    # Skip if already completed with matching preset/data/steps/seed
    sum_path = out / "soak04_summary.json"
    if sum_path.exists() and (out / "best.pt").exists():
        prev = json.loads(sum_path.read_text(encoding="utf-8"))
        if prev.get("returncode") == 0 and prev.get("steps") == spec["steps"] and prev.get("data") == spec["data"]:
            print(f"[SKIP DONE] {spec['name']}", flush=True)
            return prev

    lcgrt_cfg.DATA_ROOT = data_root
    lcgrt_tlm.config.DATA_ROOT = data_root
    s04p.register_soak04()
    cfg = lcgrt_tlm.PRESETS[spec["preset"]]
    p_npz = lcgrt_tlm.pack(spec["data"], "train")
    st = lcgrt_tlm.Store(p_npz)
    enc_dist = int(st.el.sum())
    dec_dist = int(st.dl.sum())
    tot_dist = enc_dist + dec_dist
    mean_enc = float(st.el.mean())
    mean_dec = float(st.dl.mean())
    mean_tot = mean_enc + mean_dec

    batch = int(spec["batch"])
    steps = int(spec["steps"])
    if steps <= 0:
        steps = max(1, int(round(spec["target_tokens"] / (batch * mean_tot))))

    argv = [
        "--data", spec["data"],
        "--preset", spec["preset"],
        "--steps", str(steps),
        "--batch", str(batch),
        "--val-batch", str(min(64, batch)),
        "--val-items", str(spec.get("val_items", 512)),
        "--lr", str(spec["lr"]),
        "--warmup", str(max(20, int(0.05 * steps))),
        "--weight-decay", str(spec.get("weight_decay", 0.05)),
        "--seed", str(spec["seed"]),
        "--device", "cpu",
        "--threads", str(threads),
        "--log-every", str(max(25, steps // 12)),
        "--eval-every", str(max(50, steps // 6)),
        "--save-every", str(max(100, steps // 4)),
        "--guard-every", "100",
        "--min-disk-gib", "5",
        "--allow-battery",
        "--out", str(out),
    ]
    print(f"[TRAIN] {spec['name']} preset={spec['preset']} data={spec['data']} steps={steps} batch={batch} seed={spec['seed']} mean_tok={mean_tot:.1f}", flush=True)
    t0 = time.perf_counter()
    a = lcgrt_tlm.parser().parse_args(argv)
    a.random_depth = None
    rc = lcgrt_tlm.train(a)
    wall = time.perf_counter() - t0

    cfg_json = json.loads((out / "config.json").read_text(encoding="utf-8")) if (out / "config.json").exists() else {}
    n_params = int(cfg_json.get("parameters", {}).get("total", 0))
    fwd_flops = s04p.approx_fwd_flops_per_ex(cfg)
    enc_seen = int(round(steps * batch * mean_enc))
    dec_seen = int(round(steps * batch * mean_dec))
    tot_seen = enc_seen + dec_seen
    metrics = [json.loads(l) for l in (out / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()] if (out / "metrics.jsonl").exists() else []
    best_val = None
    for m in metrics:
        if "val" in m:
            _bpb = m["val"].get("bits_per_byte", m["val"].get("bpb", 9e9))
            if best_val is None or _bpb < best_val.get("bits_per_byte", best_val.get("bpb", 9e9)):
                best_val = {"step": m.get("step"), **m["val"]}
    ckpt_sha = hashlib.sha256((out / "best.pt").read_bytes()).hexdigest() if (out / "best.pt").exists() else ""

    summary = {
        "name": spec["name"],
        "preset": spec["preset"],
        "arch": cfg.arch,
        "fast_steps": cfg.fast_steps if cfg.arch == "loop" else cfg.layers,
        "data": spec["data"],
        "seed": spec["seed"],
        "steps": steps,
        "batch": batch,
        "lr": spec["lr"],
        "returncode": int(rc),
        "wall_s": round(wall, 2),
        "n_params": n_params,
        "fwd_mflops_per_ex": round(fwd_flops / 1e6, 2),
        "est_train_gflops_total": round(3.0 * fwd_flops * steps * batch / 1e9, 2),
        "distinct_enc_tokens": enc_dist,
        "distinct_dec_tokens": dec_dist,
        "distinct_total_tokens": tot_dist,
        "enc_tokens_seen": enc_seen,
        "dec_supervised_tokens_seen": dec_seen,
        "total_tokens_seen": tot_seen,
        "tok_per_s": round(tot_seen / max(0.01, wall), 1),
        "exposure_per_param": round(tot_seen / max(1, n_params), 3),
        "corpus_epochs_equiv": round(tot_seen / max(1, tot_dist), 3),
        "best_val": best_val,
        "last_metric": metrics[-1] if metrics else None,
        "best_ckpt_sha256": ckpt_sha,
        "telemetry": {
            "peak_commit_gib": round(job.peak_bytes() / 2**30, 3),
            "now_commit_gib": round(job.committed_bytes() / 2**30, 3),
            "cap_gib": round(job.limit / 2**30, 3),
        } if job is not None else {},
    }
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] {spec['name']} rc={rc} wall={wall:.1f}s tok/s={summary['tok_per_s']} seen={tot_seen/1e6:.2f}M (dec={dec_seen/1e6:.2f}M) best_val={best_val}", flush=True)
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", required=True)
    ap.add_argument("--matrix-json", required=True)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--ram-cap", default="5G")
    ap.add_argument("--out-summary", required=True)
    a = ap.parse_args(argv)

    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS=str(a.threads),
        MKL_NUM_THREADS=str(a.threads),
        OPENBLAS_NUM_THREADS=str(a.threads),
        PYTHONIOENCODING="utf-8",
    )
    torch.set_num_threads(a.threads)
    job = Job(parse_size(a.ram_cap), priority="below_normal") if sys.platform == "win32" else None
    if job is not None:
        job.assign_self()

    wr = Path(a.work_root)
    specs: List[Dict[str, Any]] = json.loads(Path(a.matrix_json).read_text(encoding="utf-8"))
    results = []
    for sp in specs:
        results.append(run_one(sp, wr / "data", wr / "runs", a.threads, job))
        Path(a.out_summary).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

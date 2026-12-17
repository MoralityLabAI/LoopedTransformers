"""LMT-03 Phase C: Audited Native Theta-200M FP32 Derivative Preflight Runner.

Wraps the committed LMT-02 `theta_preflight.py` without mutating either `theta_preflight.py`
or the pinned upstream `theta` checkout (`c9470aa79ac184383f16e84f5997c61d884c8668`).

Sets `ThetaConfig.has_no_defaults_at_init = True` in memory ONLY to work around a
`transformers 5.x` `PretrainedConfig.to_diff_dict()` `TypeError` when `logger.info` formats
`ThetaConfig(d_model, num_layers)` (zero change to model architecture, weights, or math;
the unmodified `TypeError` failure receipt is separately retained).

Captures wall time, peak RSS / CUDA VRAM, git pin verification, and the full JSON report from
`theta_preflight.native(args)`.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
import torch

EXPECTED_UPSTREAM = "c9470aa79ac184383f16e84f5997c61d884c8668"


def run_preflight(
    theta_src: Path,
    checkpoint: Path,
    manifest: Path,
    lape: Path,
    lape_sha256: str,
    device: str,
    out_json: Path,
) -> dict:
    # 1. Verify pinned upstream git checkout is clean and at exact commit c9470aa79ac...
    head = subprocess.run(["git", "-C", str(theta_src), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(theta_src), "status", "--porcelain"], capture_output=True, text=True, check=True).stdout.strip()
    if head != EXPECTED_UPSTREAM or dirty:
        raise RuntimeError(f"Upstream Theta checkout mismatch: head={head} dirty={dirty!r}")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, str(theta_src / "src"))
    repo_research = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_research / "loop_muon_theta_02"))
    sys.path.insert(0, str(repo_research / "loop_muon_theta_01"))

    import transformers
    from theta.configuration import ThetaConfig

    # Non-mutating transformers 5.x compatibility flag (no weights/math/upstream file modified)
    ThetaConfig.has_no_defaults_at_init = True

    import theta_preflight

    theta_preflight.self_test()
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; no silent CPU fallback")
        torch.cuda.reset_peak_memory_stats()

    proc = psutil.Process(os.getpid())
    rss_before_mib = proc.memory_info().rss / (1024**2)
    t0 = time.perf_counter()

    ns = argparse.Namespace(
        checkpoint=checkpoint,
        manifest=manifest,
        lape=lape,
        lape_sha256=lape_sha256,
        device=device,
    )
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        theta_preflight.native(ns)
    elapsed_s = time.perf_counter() - t0
    rss_after_mib = proc.memory_info().rss / (1024**2)
    peak_vram_mib = (torch.cuda.max_memory_allocated() / (1024**2)) if device == "cuda" else 0.0

    report = json.loads(buf.getvalue())
    report.update({
        "upstream_git_head_verified": head,
        "upstream_git_clean": True,
        "transformers_version": transformers.__version__,
        "transformers5_compat_shim": "ThetaConfig.has_no_defaults_at_init=True (in-memory only; unmodified c9470aa fails PretrainedConfig.to_diff_dict under transformers 5.11.0)",
        "elapsed_s": round(elapsed_s, 3),
        "rss_before_mib": round(rss_before_mib, 2),
        "rss_after_mib": round(rss_after_mib, 2),
        "peak_cuda_vram_mib": round(peak_vram_mib, 2),
        "device_name": torch.cuda.get_device_name() if device == "cuda" else "cpu",
    })
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--theta-src", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--lape", type=Path, required=True)
    ap.add_argument("--lape-sha256", required=True)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    run_preflight(a.theta_src, a.checkpoint, a.manifest, a.lape, a.lape_sha256, a.device, a.out)

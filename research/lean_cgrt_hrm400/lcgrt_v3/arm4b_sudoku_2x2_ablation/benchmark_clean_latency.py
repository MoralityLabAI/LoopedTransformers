"""Clean Interleaved GPU Wall-Clock Latency Calibration for Arm 4B (`ms/puzzle`).

Measures inference wall-clock latency (`torch.cuda.synchronize()`, BF16 CUDA, fixed `B=60`
`fam2_fresh_hard` batch) across all 6 Arm 4B architectures and all depth points using
interleaved round-robin passes so every model experiences identical GPU clocks without
sibling-process contention skew. Updates `summary.json` with `clean_latency_benchmark`,
`clean_time_matched_3seed`, and `clean_factorial_2x2_decomposition` while preserving all
raw inline timings verbatim.
"""
from __future__ import annotations

import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from .fresh_families import load_or_build_fresh_families
from .models import build_arm4b_models
from .run_arm4b import (
    EVAL_FAMILIES,
    LOOP_DEPTHS,
    OOD_FAMILIES,
    TRM_CYCLES,
    _best_under_budget,
    _interp_at_time,
    _mean_std,
)


@torch.inference_mode()
def run_clean_latency_calibration(arm_dir: Path) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    scratch_cache = Path(
        os.environ.get(
            "LCGRT_ARM4_CACHE_DIR",
            str(Path.home() / ".gemini" / "antigravity" / "scratch" / "lcgrt_arm4_cache"),
        )
    )
    splits = load_or_build_fresh_families(
        scratch_cache / "arm4b_fresh_families_v1.json",
        arm4_cache_path=scratch_cache / "sudoku_bench_tr500_id80_h60_e30.json",
    )
    bench_clues = torch.tensor([p.clues for p in splits["fam2_fresh_hard"]], dtype=torch.long, device=device)
    B = bench_clues.shape[0]

    specs = build_arm4b_models()
    models: Dict[str, Tuple[torch.nn.Module, str]] = {}
    for name, fn, kind in specs:
        m = fn().to(device).eval()
        models[name] = (m, kind)

    # Warmup all 6 models cleanly
    for name, (m, kind) in models.items():
        kw = {"K": 16} if kind == "loop2x2" else {"T_cycles": 4}
        for _ in range(5):
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                _ = m(bench_clues, **kw)
    if device.type == "cuda":
        torch.cuda.synchronize()

    # Collect 11 interleaved rounds across all (model, depth) pairs -> take median
    n_rounds = 11
    samples: Dict[str, Dict[str, List[float]]] = {
        name: {str(d): [] for d in (LOOP_DEPTHS if kind == "loop2x2" else TRM_CYCLES)}
        for name, _, kind in specs
    }

    for _ in range(n_rounds):
        for name, (m, kind) in models.items():
            depths = LOOP_DEPTHS if kind == "loop2x2" else TRM_CYCLES
            for dv in depths:
                kw = {"K": dv} if kind == "loop2x2" else {"T_cycles": dv}
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    _ = m(bench_clues, **kw)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                samples[name][str(dv)].append((time.perf_counter() - t0) * 1000.0)

    clean_lat: Dict[str, Dict[str, Any]] = {}
    for name, _, kind in specs:
        depths = LOOP_DEPTHS if kind == "loop2x2" else TRM_CYCLES
        clean_lat[name] = {}
        for dv in depths:
            arr = samples[name][str(dv)]
            med = float(statistics.median(arr))
            iqr = float(statistics.quantiles(arr, n=4)[2] - statistics.quantiles(arr, n=4)[0])
            clean_lat[name][str(dv)] = {
                "batch_size": int(B),
                "batch_median_ms": round(med, 3),
                "batch_iqr_ms": round(iqr, 3),
                "ms_per_puzzle": round(med / max(1, B), 4),
            }
        pts_str = ", ".join(f"d={dv}:{clean_lat[name][str(dv)]['ms_per_puzzle']:.3f}ms" for dv in depths)
        print(f"[clean-lat] {name:18s} | {pts_str}", flush=True)

    # Update summary.json with clean latency tables & recomputed time-matched metrics
    summary_p = arm_dir / "summary.json"
    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    seeds = [str(s) for s in summary["config"]["seeds"]]
    per_seed = summary["per_seed"]

    # Attach clean_ms_per_puzzle to aggregate_3seed for plotting & tables
    for name, _, kind in specs:
        depths = [str(d) for d in (LOOP_DEPTHS if kind == "loop2x2" else TRM_CYCLES)]
        for fam in EVAL_FAMILIES:
            for dk in depths:
                summary["aggregate_3seed"][name]["by_family"][fam][dk]["clean_ms_per_puzzle"] = (
                    clean_lat[name][dk]["ms_per_puzzle"]
                )

    # Anchor budgets strictly to clean measured `G1_S1_Peer_Stab` times + fixed clean wall-clock grid!
    anchors: Dict[str, float] = {
        "t_K16": clean_lat["G1_S1_Peer_Stab"]["16"]["ms_per_puzzle"],
        "t_K32": clean_lat["G1_S1_Peer_Stab"]["32"]["ms_per_puzzle"],
        "t_K64": clean_lat["G1_S1_Peer_Stab"]["64"]["ms_per_puzzle"],
        "t_K96": clean_lat["G1_S1_Peer_Stab"]["96"]["ms_per_puzzle"],
    }
    clean_tm: Dict[str, Any] = {"anchor_ms_per_puzzle": anchors, "by_family": {}}
    for fam in EVAL_FAMILIES:
        clean_tm["by_family"][fam] = {}
        for t_label, t_budget in anchors.items():
            row_t: Dict[str, Any] = {"budget_ms_per_puzzle": t_budget, "models": {}}
            for name, _, kind in specs:
                depths = [str(d) for d in (LOOP_DEPTHS if kind == "loop2x2" else TRM_CYCLES)]
                seed_interp: List[float] = []
                seed_step: List[float] = []
                for s in seeds:
                    pts = [
                        (
                            float(clean_lat[name][dk]["ms_per_puzzle"]),
                            float(per_seed[s][name]["eval"][fam][dk]["solve_rate_pct"]),
                        )
                        for dk in depths
                    ]
                    vi = _interp_at_time(pts, t_budget)
                    vs = _best_under_budget(pts, t_budget)
                    if vi is not None:
                        seed_interp.append(vi)
                    if vs is not None:
                        seed_step.append(vs)
                row_t["models"][name] = {
                    "interp_solve_pct": _mean_std(seed_interp) if seed_interp else None,
                    "best_le_budget_solve_pct": _mean_std(seed_step) if seed_step else None,
                }
            clean_tm["by_family"][fam][t_label] = row_t

    clean_fact: Dict[str, Any] = {}
    for t_label in ("t_K16", "t_K32", "t_K64", "t_K96"):
        clean_fact[t_label] = {}
        for fam in OOD_FAMILIES:
            ms = clean_tm["by_family"][fam][t_label]["models"]
            def _v(k: str) -> float:
                x = ms[k]["interp_solve_pct"]
                return float(x["mean"]) if x is not None else float("nan")
            g0s0, g1s0, g0s1, g1s1, trm_b, trm_s = (
                _v("G0_S0_Dense_PreLN"), _v("G1_S0_Peer_PreLN"),
                _v("G0_S1_Dense_Stab"), _v("G1_S1_Peer_Stab"),
                _v("TRM_MLP_Base"), _v("TRM_MLP_Stab"),
            )
            def _sub(a: float, b: float) -> Optional[float]:
                return None if (math.isnan(a) or math.isnan(b)) else round(a - b, 2)
            clean_fact[t_label][fam] = {
                "G0_S0": None if math.isnan(g0s0) else g0s0,
                "G1_S0": None if math.isnan(g1s0) else g1s0,
                "G0_S1": None if math.isnan(g0s1) else g0s1,
                "G1_S1": None if math.isnan(g1s1) else g1s1,
                "TRM_MLP_Base": None if math.isnan(trm_b) else trm_b,
                "TRM_MLP_Stab": None if math.isnan(trm_s) else trm_s,
                "graph_effect_without_stab": _sub(g1s0, g0s0),
                "graph_effect_with_stab": _sub(g1s1, g0s1),
                "stab_effect_without_graph": _sub(g0s1, g0s0),
                "stab_effect_with_graph": _sub(g1s1, g1s0),
                "interaction_graph_x_stab": (
                    None if any(math.isnan(v) for v in (g1s1, g0s1, g1s0, g0s0))
                    else round((g1s1 - g0s1) - (g1s0 - g0s0), 2)
                ),
                "trm_stab_gain": _sub(trm_s, trm_b),
                "peer_stab_minus_trm_stab": _sub(g1s1, trm_s),
                "dense_stab_minus_trm_stab": _sub(g0s1, trm_s),
            }

    summary["clean_latency_benchmark"] = {
        "device": str(device),
        "bf16": use_bf16,
        "batch_size": int(B),
        "interleaved_rounds": n_rounds,
        "by_model": clean_lat,
    }
    summary["clean_time_matched_3seed"] = clean_tm
    summary["clean_factorial_2x2_decomposition"] = clean_fact
    summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[clean-lat] Updated summary.json with clean interleaved latency metrics.", flush=True)
    return clean_lat


if __name__ == "__main__":
    run_clean_latency_calibration(Path(__file__).resolve().parent)

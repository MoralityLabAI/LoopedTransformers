"""LMT-03 Phase B2 (Separately Registered): Depth-Gradient Covariance & Robust-Mixing Diagnostic.

Investigates WHY robust_ema trailed mean_ema on 24/24 roots in Phase B moving-dev (-0.021661 nats),
and tests whether depth-gradient covariance (pairwise cosine conflict, nuclear norm imbalance across
depths, simplex mixture weights, and spectral-vs-Frobenius alignment) predicts when robust maximin
mixing outperforms or underperforms conventional normalized-mean aggregation.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "loop_muon_theta_02"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "loop_muon_theta_01"))

from gym import BETA, DEV_ROOTS, LR, endpoint, maximin, normal, to_device
from pilot import DEPTH, DIM, batch, losses, nuclear, polar
from pilot02 import warm


def _pearson(xs: List[float], ys: List[float]) -> float:
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return num / max(den, 1e-12)


def _maximin_with_weights(gs: torch.Tensor, steps: int = 32):
    """Exact copy of gym.maximin(spectral=True) also returning final depth simplex weights p_avg."""
    a = gs.flatten(1)
    gmax = max(nuclear(x) for x in gs)
    total = torch.zeros_like(gs[0])
    best = total.clone()
    lower, upper = 0.0, gmax
    p_sum = torch.zeros(len(gs), dtype=gs.dtype, device=gs.device)
    if gmax == 0:
        return best, lower, upper, [1.0 / len(gs)] * len(gs)
    p = torch.zeros(len(gs), dtype=gs.dtype, device=gs.device)
    eta = math.sqrt(2 * math.log(len(gs)) / steps) / gmax
    for t in range(1, steps + 1):
        ps = p.softmax(0)
        p_sum += ps
        g = (ps @ a).reshape_as(total)
        n = nuclear(g)
        upper = min(upper, n)
        d = polar(g) if n > 0 else torch.zeros_like(g)
        total += d
        avg = total / t
        score = (a @ avg.flatten()).min().item()
        if score > lower:
            best, lower = avg.clone(), score
        p -= eta * (a @ d.flatten())
    return best, lower, upper, (p_sum / steps).tolist()


def run_phase_b2(moving_dev_dir: Path, out_dir: Path, steps: int = 128, examples: int = 128) -> Dict[str, object]:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t0 = time.perf_counter()

    rows_out = []
    for seed in DEV_ROOTS:
        # Read exact Phase B moving-dev receipt for paired CE outcomes
        mb = json.loads((moving_dev_dir / f"root-{seed}.json").read_text(encoding="utf-8"))
        ce_mean = mb["arms"]["mean_ema"]["ce"]
        ce_rob = mb["arms"]["robust_ema"]["ce"]
        ce_diff_by_depth = [ce_mean[d] - ce_rob[d] for d in range(DEPTH)]
        min_ce_diff = min(ce_diff_by_depth)

        # Replay mean_ema trajectory (deterministic) to measure depth-gradient covariance & conflict at each step
        initial, _ = warm(seed)
        model = copy.deepcopy(initial.float())
        w = model.out.weight
        other = [p for p in model.parameters() if p is not w]
        opt = torch.optim.AdamW(other, lr=0.003)
        gen = torch.Generator().manual_seed(seed + 750000)
        m = torch.zeros((DEPTH, DIM, DIM))

        cos12_list, cos13_list, cos23_list = [], [], []
        nuc_ratio_3_1, nuc_ratio_2_1 = [], []
        min_cos_list = []
        p_weights_steps = []
        # Track step-level 1-step predicted gain of robust vs mean on raw & normalized EMA
        pred_d1_adv, pred_d2_adv, pred_d3_adv = [], [], []
        neg_conflict_steps = 0

        for step_i in range(steps):
            b = to_device(batch(gen, examples), torch.device("cpu"), torch.float32)
            opt.zero_grad(set_to_none=True)
            ls = losses(model, b)
            raw = torch.stack([torch.autograd.grad(l, w, retain_graph=True)[0] for l in ls]).detach()
            ls.mean().backward()
            m = BETA * m + (1 - BETA) * raw

            with torch.no_grad():
                flat_m = m.reshape(DEPTH, -1)
                nrms = flat_m.norm(dim=1).clamp_min(1e-12)
                um = flat_m / nrms[:, None]
                cm = (um @ um.T).tolist()
                c12, c13, c23 = cm[0][1], cm[0][2], cm[1][2]
                cos12_list.append(c12)
                cos13_list.append(c13)
                cos23_list.append(c23)
                mc = min(c12, c13, c23)
                min_cos_list.append(mc)
                if mc < 0.0:
                    neg_conflict_steps += 1
                nucs = [max(nuclear(m[d]), 1e-12) for d in range(DEPTH)]
                nuc_ratio_2_1.append(nucs[1] / nucs[0])
                nuc_ratio_3_1.append(nucs[2] / nucs[0])

                g = normal(m)
                d_mean = polar(g.mean(0))
                if step_i % 4 == 0:  # sample every 4th step for fast exact game weight & inner-product telemetry
                    d_rob, _, _, p_w = _maximin_with_weights(g, steps=32)
                    p_weights_steps.append(p_w)
                    # Unnormalized raw EMA alignment difference (<m_l, d_rob - d_mean>)
                    dd = (d_rob - d_mean).flatten()
                    pred_d1_adv.append(float((flat_m[0] @ dd).item()))
                    pred_d2_adv.append(float((flat_m[1] @ dd).item()))
                    pred_d3_adv.append(float((flat_m[2] @ dd).item()))

                w.sub_(LR * d_mean)
            opt.step()
            w.grad = None

        rows_out.append({
            "seed": seed,
            "ce_mean_minus_robust_by_depth": [round(x, 6) for x in ce_diff_by_depth],
            "primary_min_ce_mean_minus_robust": round(min_ce_diff, 6),
            "mean_cos_12": round(statistics.mean(cos12_list), 5),
            "mean_cos_13": round(statistics.mean(cos13_list), 5),
            "mean_cos_23": round(statistics.mean(cos23_list), 5),
            "mean_min_pairwise_cos": round(statistics.mean(min_cos_list), 5),
            "frac_steps_negative_cos": round(neg_conflict_steps / steps, 5),
            "mean_nuc_ratio_d2_d1": round(statistics.mean(nuc_ratio_2_1), 5),
            "mean_nuc_ratio_d3_d1": round(statistics.mean(nuc_ratio_3_1), 5),
            "mean_simplex_weights_p123": [
                round(statistics.mean(pw[d] for pw in p_weights_steps), 5) for d in range(DEPTH)
            ],
            "mean_step_raw_inner_prod_rob_minus_mean": [
                round(statistics.mean(pred_d1_adv), 6),
                round(statistics.mean(pred_d2_adv), 6),
                round(statistics.mean(pred_d3_adv), 6),
            ],
        })

    # Compute correlations across 24 roots between covariance features and robust_ema advantage
    y_min = [r["primary_min_ce_mean_minus_robust"] for r in rows_out]
    y_d3 = [r["ce_mean_minus_robust_by_depth"][2] for r in rows_out]
    y_d1 = [r["ce_mean_minus_robust_by_depth"][0] for r in rows_out]
    cov_keys = [
        "mean_cos_12",
        "mean_cos_13",
        "mean_cos_23",
        "mean_min_pairwise_cos",
        "frac_steps_negative_cos",
        "mean_nuc_ratio_d2_d1",
        "mean_nuc_ratio_d3_d1",
    ]
    corrs = {
        k: {
            "pearson_vs_primary_min": round(_pearson([r[k] for r in rows_out], y_min), 4),
            "pearson_vs_depth3_diff": round(_pearson([r[k] for r in rows_out], y_d3), 4),
            "pearson_vs_depth1_diff": round(_pearson([r[k] for r in rows_out], y_d1), 4),
        }
        for k in cov_keys
    }
    agg = {
        "mean_ce_diff_by_depth_mean_minus_robust": [
            round(statistics.mean(r["ce_mean_minus_robust_by_depth"][d] for r in rows_out), 6) for d in range(DEPTH)
        ],
        "positive_roots_by_depth": [
            sum(r["ce_mean_minus_robust_by_depth"][d] > 0 for r in rows_out) for d in range(DEPTH)
        ],
        "mean_cos_12": round(statistics.mean(r["mean_cos_12"] for r in rows_out), 5),
        "mean_cos_13": round(statistics.mean(r["mean_cos_13"] for r in rows_out), 5),
        "mean_cos_23": round(statistics.mean(r["mean_cos_23"] for r in rows_out), 5),
        "mean_frac_steps_negative_cos": round(statistics.mean(r["frac_steps_negative_cos"] for r in rows_out), 5),
        "mean_nuc_ratio_d2_d1": round(statistics.mean(r["mean_nuc_ratio_d2_d1"] for r in rows_out), 5),
        "mean_nuc_ratio_d3_d1": round(statistics.mean(r["mean_nuc_ratio_d3_d1"] for r in rows_out), 5),
        "mean_simplex_weights_p123": [
            round(statistics.mean(r["mean_simplex_weights_p123"][d] for r in rows_out), 5) for d in range(DEPTH)
        ],
        "mean_step_raw_inner_prod_rob_minus_mean": [
            round(statistics.mean(r["mean_step_raw_inner_prod_rob_minus_mean"][d] for r in rows_out), 6) for d in range(DEPTH)
        ],
    }

    summary = {
        "study": "LMT-03-Phase-B2-Depth-Gradient-Covariance-Diagnostic",
        "registration": "separately_registered_exploratory_diagnostic",
        "confirmation_authorized": False,
        "n_roots": len(DEV_ROOTS),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "aggregate": agg,
        "correlations_across_24_roots": corrs,
        "roots": rows_out,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "phase_b2_covariance_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("=== PHASE B2 DEPTH-GRADIENT COVARIANCE DIAGNOSTIC (24 ROOTS) ===")
    print(json.dumps(agg, indent=2))
    print("Correlations:", json.dumps(corrs, indent=2))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--moving-dev", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("phase-b2"))
    args = ap.parse_args()
    run_phase_b2(args.moving_dev, args.out)

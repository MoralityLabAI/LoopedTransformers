"""LMT-03 Phase A2 (Separately Registered): Complementary Conditioning Signals Audit.

Tests whether weight singular spectra, activation statistics, and recurrent-depth gradient
covariance provide complementary conditioning signals for retrieving historical gradient charts
from the 12 prior roots (1200..1211) to the 24 disjoint development roots (3300..3323).

Does NOT modify gym.py or the frozen Phase A charts-dev receipt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "loop_muon_theta_02"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "loop_muon_theta_01"))

from gym import DEV_ROOTS, RANK, SHORT, TRAIN_ROOTS, basis, complete, descriptor, maximin
from pilot import DEPTH, DIM, DOSE, DT, batch, losses, nuclear
from pilot02 import eval_arm, frame, from_frame, grad, normed, to_frame, warm


def activation_descriptor(model: torch.nn.Module, probe_x: torch.Tensor) -> torch.Tensor:
    """Deterministic activation statistics across all 3 recurrent depths on a fixed shared probe batch."""
    with torch.no_grad():
        h = model.embed(probe_x)
        feats = []
        for _ in range(DEPTH):
            q, k, v = model.qkv(model.norm1(h)).chunk(3, -1)
            attn_in = (q @ k.transpose(-1, -2) / math.sqrt(DIM)).softmax(-1) @ v
            # Sorted singular spectrum of attention-output input covariance (gauge-invariant across token order!)
            flat = attn_in.reshape(-1, DIM)
            flat_c = flat - flat.mean(0, keepdim=True)
            cov = (flat_c.T @ flat_c) / max(flat_c.shape[0], 1)
            eigs = torch.linalg.eigvalsh(cov).clamp_min(0.0)
            eigs_norm = eigs / eigs.norm().clamp_min(1e-12)
            # Depthwise residual & output norm statistics
            h = h + model.out(attn_in)
            h = h + model.down(F.gelu(model.up(model.norm2(h))))
            probs = model.head(h[:, -1]).softmax(-1)
            ent = -(probs * probs.clamp_min(1e-12).log()).sum(-1).mean()
            feats.append(eigs_norm)
            feats.append(torch.tensor([h.norm(dim=-1).mean().item(), ent.item()], dtype=DT))
        vec = torch.cat(feats)
        return vec / vec.norm().clamp_min(1e-12)


def depth_grad_cov_descriptor(g_raw: torch.Tensor) -> torch.Tensor:
    """3x3 recurrent-depth gradient covariance (Gram cosine + log-nuclear-norm ratios + top singular spectra)."""
    flat = g_raw.reshape(DEPTH, -1)
    norms = flat.norm(dim=1).clamp_min(1e-12)
    unit_g = flat / norms[:, None]
    cos_mat = unit_g @ unit_g.T  # [3, 3] symmetric
    tri_idx = torch.triu_indices(DEPTH, DEPTH, offset=1)
    cos_off = cos_mat[tri_idx[0], tri_idx[1]]
    nuc = torch.tensor([max(nuclear(x), 1e-12) for x in g_raw], dtype=DT)
    nuc_rel = nuc / nuc.sum()
    fro_rel = norms / norms.sum()
    # Top-4 singular spectra of each depth gradient (rotation-invariant!)
    specs = []
    for d in range(DEPTH):
        sv = torch.linalg.svdvals(g_raw[d])[:8]
        specs.append(sv / sv.norm().clamp_min(1e-12))
    vec = torch.cat([cos_off, nuc_rel, fro_rel, *specs])
    return vec / vec.norm().clamp_min(1e-12)


def run_phase_a2(out_dir: Path, examples: int = 2048, k_nn: int = 3) -> Dict[str, object]:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t0 = time.perf_counter()

    # Fixed shared probe batch (disjoint seed offset 880000) used identically for activation descriptors
    probe_x, _ = batch(torch.Generator().manual_seed(880000), 256)

    # 1. Build multi-signal prior bank from TRAIN_ROOTS (1200..1211) ONLY
    bank = []
    for seed in TRAIN_ROOTS:
        model, hist = warm(seed)
        w = model.out.weight.detach()
        u, vh = frame(w)
        # Train-only depth gradient on root's own probe stream (offset 881000)
        g_raw_tr = grad(model, batch(torch.Generator().manual_seed(seed + 881000), 256))
        bank.append({
            "seed": seed,
            "hist_aligned": to_frame(hist, u, vh),
            "spec": descriptor(w),
            "act": activation_descriptor(model, probe_x),
            "gcov": depth_grad_cov_descriptor(g_raw_tr),
        })

    def _combine(entry: Dict[str, torch.Tensor], keys: Tuple[str, ...]) -> torch.Tensor:
        v = torch.cat([entry[k] for k in keys])
        return v / v.norm().clamp_min(1e-12)

    descriptor_families: Dict[str, Tuple[str, ...]] = {
        "spec_only": ("spec",),
        "act_only": ("act",),
        "gcov_only": ("gcov",),
        "spec_plus_act": ("spec", "act"),
        "spec_plus_gcov": ("spec", "gcov"),
        "act_plus_gcov": ("act", "gcov"),
        "all_three_combined": ("spec", "act", "gcov"),
    }

    rows = []
    for seed in DEV_ROOTS:
        model, hist = warm(seed)
        w = model.out.weight.detach().clone()
        u, vh = frame(w)

        train_b = batch(torch.Generator().manual_seed(seed + 720000), examples)
        test_b = batch(torch.Generator().manual_seed(seed + 730000), examples)
        g_raw = grad(model, train_b)
        g, _ = normed(g_raw)
        ref, scale = normed(grad(model, test_b))
        with torch.no_grad():
            base = losses(model, test_b)

        tgt_sigs = {
            "spec": descriptor(w),
            "act": activation_descriptor(model, probe_x),
            "gcov": depth_grad_cov_descriptor(g_raw),
        }

        def transport(q: torch.Tensor) -> torch.Tensor:
            return from_frame(q.T.reshape(-1, DIM, DIM), u, vh).reshape(-1, DIM * DIM).T.contiguous()

        short = basis(hist[-SHORT:], SHORT)
        gen = torch.Generator().manual_seed(seed + 710000)
        rand = torch.linalg.qr(torch.randn(DIM * DIM, RANK, dtype=DT, generator=gen)).Q
        global_q = transport(basis(torch.cat([b["hist_aligned"] for b in bank])))

        # Also evaluate ORACLE best-3 neighbor ceiling from the 12-root bank (upper bound on kNN retrieval!)
        bank_trans_scores = []
        for idx, b in enumerate(bank):
            qb = transport(basis(b["hist_aligned"]))
            # Subspace alignment with target's true local_all16 (oracle diagnostic only!)
            q_loc = basis(hist)
            align = float(torch.linalg.svdvals(qb.T @ q_loc).pow(2).mean().item())
            bank_trans_scores.append((align, idx))
        oracle_idx = [idx for _, idx in sorted(bank_trans_scores, reverse=True)[:k_nn]]
        oracle_q = transport(basis(torch.cat([bank[i]["hist_aligned"] for i in oracle_idx])))

        charts = {
            "short_random16": complete(short, rand),
            "short_global16": complete(short, global_q),
            "short_oracle_knn3_ceiling": complete(short, oracle_q),
        }
        neighbors_by_family: Dict[str, List[int]] = {
            "oracle_knn3_ceiling": [TRAIN_ROOTS[i] for i in oracle_idx]
        }

        for fname, fkeys in descriptor_families.items():
            vt = _combine(tgt_sigs, fkeys)
            order = sorted(
                range(len(bank)),
                key=lambda i: ((vt - _combine(bank[i], fkeys)).norm().item(), i),
            )
            near_q = transport(basis(torch.cat([bank[i]["hist_aligned"] for i in order[:k_nn]])))
            charts[f"pure_{fname}"] = near_q
            charts[f"short_{fname}"] = complete(short, near_q)
            neighbors_by_family[fname] = [TRAIN_ROOTS[i] for i in order[:k_nn]]

        # Measure pairwise agreement between retrieved neighbor sets across signals
        arm_res = {}
        for cname, q in charts.items():
            assert (q.T @ q - torch.eye(RANK, dtype=DT)).norm() < 1e-9
            z, lo, hi = maximin(g.flatten(1) @ q, False, 256)
            d = (q @ z).reshape_as(w)
            res = eval_arm(model, w, test_b, base, ref, scale, d, g)
            arm_res[cname] = {
                "worst_eval_actual": min(res["eval_actual"]),
                "eval_actual": res["eval_actual"],
                "fro": res["fro"],
                "lower": lo,
                "upper": hi,
            }

        # Pairwise Jaccard between spec/act/gcov neighbor sets
        s_set = set(neighbors_by_family["spec_only"])
        a_set = set(neighbors_by_family["act_only"])
        g_set = set(neighbors_by_family["gcov_only"])
        o_set = set(neighbors_by_family["oracle_knn3_ceiling"])

        rows.append({
            "seed": seed,
            "neighbors": neighbors_by_family,
            "neighbor_jaccard": {
                "spec_vs_act": len(s_set & a_set) / len(s_set | a_set),
                "spec_vs_gcov": len(s_set & g_set) / len(s_set | g_set),
                "act_vs_gcov": len(a_set & g_set) / len(a_set | g_set),
                "spec_vs_oracle": len(s_set & o_set) / len(s_set | o_set),
                "act_vs_oracle": len(a_set & o_set) / len(a_set | o_set),
                "gcov_vs_oracle": len(g_set & o_set) / len(g_set | o_set),
                "all3_vs_oracle": len(set(neighbors_by_family["all_three_combined"]) & o_set) / len(set(neighbors_by_family["all_three_combined"]) | o_set),
            },
            "arms": arm_res,
        })

    arm_names = list(rows[0]["arms"].keys())
    means = {a: statistics.mean(r["arms"][a]["worst_eval_actual"] for r in rows) for a in arm_names}
    contrasts = {}
    for a in arm_names:
        if a == "short_random16":
            continue
        diffs_rand = [r["arms"][a]["worst_eval_actual"] - r["arms"]["short_random16"]["worst_eval_actual"] for r in rows]
        diffs_glob = [r["arms"][a]["worst_eval_actual"] - r["arms"]["short_global16"]["worst_eval_actual"] for r in rows]
        contrasts[a] = {
            "mean": round(means[a], 6),
            "vs_short_random16_mean": round(statistics.mean(diffs_rand), 6),
            "vs_short_random16_sd": round(statistics.stdev(diffs_rand), 6),
            "vs_short_random16_pos": sum(x > 0 for x in diffs_rand),
            "vs_short_global16_mean": round(statistics.mean(diffs_glob), 6),
            "vs_short_global16_sd": round(statistics.stdev(diffs_glob), 6),
            "vs_short_global16_pos": sum(x > 0 for x in diffs_glob),
        }

    mean_jacc = {
        k: round(statistics.mean(r["neighbor_jaccard"][k] for r in rows), 4)
        for k in rows[0]["neighbor_jaccard"]
    }

    summary = {
        "study": "LMT-03-Phase-A2-Complementary-Conditioning-Audit",
        "registration": "separately_registered_exploratory_diagnostic",
        "confirmation_authorized": False,
        "n_train_roots": len(TRAIN_ROOTS),
        "n_dev_roots": len(DEV_ROOTS),
        "k_nn": k_nn,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "mean_scores": {k: round(v, 6) for k, v in means.items()},
        "contrasts_vs_short_random16_and_global16": contrasts,
        "mean_neighbor_jaccard": mean_jacc,
        "scientific_floor": 0.05,
        "roots": rows,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "phase_a2_conditioning_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("=== PHASE A2 COMPLEMENTARY CONDITIONING SIGNALS (24 ROOTS) ===")
    for a, c in contrasts.items():
        if a.startswith("short_"):
            print(
                f"  {a:28s} | mean={c['mean']:.6f} | vs_short_rand={c['vs_short_random16_mean']:+.6f} "
                f"(SD={c['vs_short_random16_sd']:.4f}, {c['vs_short_random16_pos']}/24) "
                f"| vs_short_glob={c['vs_short_global16_mean']:+.6f} ({c['vs_short_global16_pos']}/24)"
            )
    print("  Mean neighbor Jaccard:", mean_jacc)
    return summary


def self_test() -> None:
    torch.set_num_threads(1)
    m, _ = warm(TRAIN_ROOTS[0])
    px, _ = batch(torch.Generator().manual_seed(880000), 32)
    ad = activation_descriptor(m, px)
    assert torch.isfinite(ad).all() and abs(ad.norm().item() - 1.0) < 1e-9
    gd = depth_grad_cov_descriptor(grad(m, batch(torch.Generator().manual_seed(881000), 32)))
    assert torch.isfinite(gd).all() and abs(gd.norm().item() - 1.0) < 1e-9
    print("Phase A2 unit checks passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-only", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("phase-a2"))
    args = ap.parse_args()
    self_test()
    if not args.test_only:
        run_phase_a2(args.out)

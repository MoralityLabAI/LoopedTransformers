"""Arm 3B Mechanistic Diagnostics, LSA Dark-Fiber Rotation, BPD Visit-Decoupled Steering,
Real CGRT v3 Multi-Context Reranking, and BPD Exact Null-Space Steering.

All shared primitives are imported directly from `lcgrt_v3/common.py`.
Every steering direction, visit adapter, CGRT reranker, and null-space update is fit STRICTLY
on `train` / `train_hard_adapt` (zero access to `val` labels during fitting, zero access to sealed `test_*`).
"""
from __future__ import annotations

import copy
import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lcgrt_v3.common import (
    VisitDecoupledAdapter,
    bpd_nullspace_update,
    bpd_pass_component_audit,
    depth_gradient_cosines,
    fiber_preserving_dark_patch,
    keep_leak,
    matched_tangent_sham,
    pure_radial_control,
    sphere_preserving_patch,
    split_head_fiber,
    unprotected_svd_update,
)
from .data_graph import (
    CAND_SRC_GLOBAL,
    CAND_SRC_INFILE,
    CAND_SRC_LOCAL,
    FAM_TO_ID,
    GraphBatchArrays,
    NUM_FAMILIES,
)
from .models import LCGRTv3LoopReasoner


# ---------------------------------------------------------------------------
# 1. Evaluation Metrics & Batched Inference
# ---------------------------------------------------------------------------

def compute_eval_metrics(
    fam_logits: np.ndarray,
    prem_logits: np.ndarray,
    ds: GraphBatchArrays,
    *,
    orig_auto_correct: np.ndarray | None = None,
    orig_all_correct: np.ndarray | None = None,
    orig_prem_r1_correct: np.ndarray | None = None,
    orig_hard_wrong: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute overall, non-simp, in-file premise, hard multi-hop, and collateral metrics."""
    n = len(ds)
    pred_fam = fam_logits.argmax(axis=1)
    y_fam = ds.y_fam
    acc = float((pred_fam == y_fam).mean())

    f1s = []
    for c in range(NUM_FAMILIES):
        tp = int(((pred_fam == c) & (y_fam == c)).sum())
        fp = int(((pred_fam == c) & (y_fam != c)).sum())
        fn = int(((pred_fam != c) & (y_fam == c)).sum())
        if tp + fp + fn == 0:
            continue
        f1s.append((2.0 * tp) / max(1.0, 2.0 * tp + fp + fn))
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0

    r1_all = np.zeros(n, dtype=np.float32)
    r4_all = np.zeros(n, dtype=np.float32)
    mrr_all = np.zeros(n, dtype=np.float32)
    # Dedicated in-file premise ranking metrics (ranking across ALL candidates, positive = in-file positive)
    inf_r1_list, inf_r4_list, inf_mrr_list = [], [], []
    r1_list, r4_list, mrr_list = [], [], []
    margins_list = []

    for i in range(n):
        valid_idx = np.flatnonzero(ds.cand_mask[i])
        if valid_idx.size == 0:
            continue
        sc = prem_logits[i, valid_idx]
        order = valid_idx[np.argsort(-sc)]
        if ds.has_vis_prem[i]:
            pos = set(np.flatnonzero(ds.y_prem[i] > 0.5).tolist())
            r1 = float(order[0] in pos)
            r4 = float(any(int(x) in pos for x in order[:4]))
            rr = 0.0
            for rank, idx in enumerate(order, start=1):
                if int(idx) in pos:
                    rr = 1.0 / rank
                    break
            r1_all[i], r4_all[i], mrr_all[i] = r1, r4, rr
            r1_list.append(r1)
            r4_list.append(r4)
            mrr_list.append(rr)
            # Top-positive minus top-negative margin
            pos_idx = np.array([x for x in valid_idx if int(x) in pos], dtype=np.int64)
            neg_idx = np.array([x for x in valid_idx if int(x) not in pos], dtype=np.int64)
            if pos_idx.size > 0 and neg_idx.size > 0:
                margins_list.append(float(prem_logits[i, pos_idx].max() - prem_logits[i, neg_idx].max()))

        if ds.has_vis_infile[i]:
            pos_inf = set(np.flatnonzero((ds.y_prem[i] > 0.5) & (ds.cand_source[i] == CAND_SRC_INFILE)).tolist())
            if pos_inf:
                inf_r1_list.append(float(order[0] in pos_inf))
                inf_r4_list.append(float(any(int(x) in pos_inf for x in order[:4])))
                rr_inf = 0.0
                for rank, idx in enumerate(order, start=1):
                    if int(idx) in pos_inf:
                        rr_inf = 1.0 / rank
                        break
                inf_mrr_list.append(rr_inf)

    def _subset_metrics(mask: np.ndarray) -> dict[str, float]:
        cnt = int(mask.sum())
        if cnt == 0:
            return {"n": 0, "fam_acc": 0.0, "non_simp_pred_rate": 0.0, "prem_r1": 0.0, "prem_r4": 0.0, "prem_mrr": 0.0}
        pm = mask & ds.has_vis_prem
        pc = int(pm.sum())
        return {
            "n": cnt,
            "fam_acc": round(float((pred_fam[mask] == y_fam[mask]).mean()), 4),
            "non_simp_pred_rate": round(float((pred_fam[mask] != FAM_TO_ID["simp_auto"]).mean()), 4),
            "prem_r1": round(float(r1_all[pm].mean()), 4) if pc else 0.0,
            "prem_r4": round(float(r4_all[pm].mean()), 4) if pc else 0.0,
            "prem_mrr": round(float(mrr_all[pm].mean()), 4) if pc else 0.0,
        }

    res: dict[str, Any] = {
        "n": n,
        "fam_acc": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "simp_auto_pred_rate": round(float((pred_fam == FAM_TO_ID["simp_auto"]).mean()), 4),
        "prem_r1": round(float(np.mean(r1_list)), 4) if r1_list else 0.0,
        "prem_r4": round(float(np.mean(r4_list)), 4) if r4_list else 0.0,
        "prem_mrr": round(float(np.mean(mrr_list)), 4) if mrr_list else 0.0,
        "prem_mean_margin": round(float(np.mean(margins_list)), 4) if margins_list else 0.0,
        "infile_prem": {
            "n": len(inf_r1_list),
            "prem_r1": round(float(np.mean(inf_r1_list)), 4) if inf_r1_list else 0.0,
            "prem_r4": round(float(np.mean(inf_r4_list)), 4) if inf_r4_list else 0.0,
            "prem_mrr": round(float(np.mean(inf_mrr_list)), 4) if inf_mrr_list else 0.0,
        },
        "non_simp_prem": _subset_metrics(ds.is_non_simp_prem),
        "hard_multihop": _subset_metrics(ds.is_hard_multihop),
        "plain_auto": _subset_metrics(ds.is_plain_auto),
    }
    if orig_auto_correct is not None and int(orig_auto_correct.sum()) > 0:
        still_ok = (pred_fam[orig_auto_correct] == y_fam[orig_auto_correct])
        res["collateral_corruption"] = round(float(1.0 - still_ok.mean()), 4)
        res["orig_auto_correct_n"] = int(orig_auto_correct.sum())
    if orig_all_correct is not None and int(orig_all_correct.sum()) > 0:
        still_all = (pred_fam[orig_all_correct] == y_fam[orig_all_correct])
        res["all_fam_collateral_corruption"] = round(float(1.0 - still_all.mean()), 4)
        res["orig_all_correct_n"] = int(orig_all_correct.sum())
    if orig_prem_r1_correct is not None and int(orig_prem_r1_correct.sum()) > 0:
        still_p = (r1_all[orig_prem_r1_correct] > 0.5)
        res["prem_r1_collateral_corruption"] = round(float(1.0 - still_p.mean()), 4)
        res["orig_prem_r1_correct_n"] = int(orig_prem_r1_correct.sum())
    if orig_hard_wrong is not None and int(orig_hard_wrong.sum()) > 0:
        now_ok = (pred_fam[orig_hard_wrong] == y_fam[orig_hard_wrong])
        res["hard_fam_recovery"] = round(float(now_ok.mean()), 4)
        res["orig_hard_wrong_n"] = int(orig_hard_wrong.sum())
    return res


@torch.no_grad()
def predict_dataset(
    model: nn.Module,
    ds: GraphBatchArrays,
    *,
    K: int = 6,
    batch_size: int = 128,
    radial_scale: float = 1.0,
    patch_fn=None,
    patch_step: int | None = None,
    visit_adapter: VisitDecoupledAdapter | None = None,
    collect_phi: bool = False,
    collect_mid_state: bool = False,
) -> dict[str, Any]:
    model.eval()
    n = len(ds)
    fam_all, prem_all = [], []
    phi_fam_all, phi_prem_all, mid_all = [], [], []
    for i in range(0, n, batch_size):
        j = min(n, i + batch_size)
        nf = torch.from_numpy(ds.node_feats[i:j]).float()
        nt = torch.from_numpy(ds.node_types[i:j]).long()
        et = torch.from_numpy(ds.edge_types[i:j])
        kw: dict[str, Any] = {"K": K, "return_phi": collect_phi}
        if isinstance(model, LCGRTv3LoopReasoner):
            kw.update(
                radial_scale=radial_scale,
                patch_fn=patch_fn,
                patch_step=patch_step,
                visit_adapter=visit_adapter,
            )
        out = model(nf, nt, et, **kw)
        fam_all.append(out["fam_logits"].cpu().numpy())
        prem_all.append(out["prem_logits"].cpu().numpy())
        if collect_phi:
            phi_fam_all.append(out["phi_fam"].cpu().numpy())
            phi_prem_all.append(out["phi_prem"].cpu().numpy())
        if collect_mid_state and "mid_state" in out:
            mid_all.append(out["mid_state"].cpu().numpy())
    res: dict[str, Any] = {
        "fam_logits": np.concatenate(fam_all, axis=0),
        "prem_logits": np.concatenate(prem_all, axis=0),
    }
    if collect_phi:
        res["phi_fam"] = np.concatenate(phi_fam_all, axis=0)
        res["phi_prem"] = np.concatenate(phi_prem_all, axis=0)
    if collect_mid_state:
        res["mid_state"] = np.concatenate(mid_all, axis=0)
    return res


def _premise_loss(prem_logits: torch.Tensor, y_prem: torch.Tensor, cand_mask: torch.Tensor) -> torch.Tensor:
    cm_f = cand_mask.float()
    bce = F.binary_cross_entropy_with_logits(
        prem_logits, y_prem, reduction="none", pos_weight=torch.tensor(4.5)
    )
    loss_bce = (bce * cm_f).sum() / cm_f.sum().clamp(min=1.0)
    has_pos = (y_prem * cm_f).sum(dim=1) > 0.5
    if has_pos.any():
        logits_p = prem_logits[has_pos].masked_fill(~cand_mask[has_pos], -1e4)
        tgt_p = y_prem[has_pos] * cm_f[has_pos]
        tgt_p = tgt_p / tgt_p.sum(dim=1, keepdim=True).clamp(min=1e-6)
        log_probs = F.log_softmax(logits_p, dim=-1)
        loss_rank = -(tgt_p * log_probs).sum(dim=-1).mean()
        return loss_bce + 0.50 * loss_rank
    return loss_bce


# ---------------------------------------------------------------------------
# 2. Contraction Curve, Spectral Audit, LMT-03 Depth-Grad, BPD Pass Audit
# ---------------------------------------------------------------------------

@torch.no_grad()
def contraction_and_norm_audit(
    model: LCGRTv3LoopReasoner,
    ds: GraphBatchArrays,
    ks: tuple[int, ...] = (1, 2, 4, 6, 8, 12, 16),
    n_probe: int = 128,
    seed: int = 17,
) -> dict[str, Any]:
    """Measure contraction curve cos(s_1..s_16), state norm ||s_K||, and perturbation gain."""
    model.eval()
    m = min(n_probe, len(ds))
    nf = torch.from_numpy(ds.node_feats[:m]).float()
    nt = torch.from_numpy(ds.node_types[:m]).long()
    et = torch.from_numpy(ds.edge_types[:m])
    max_k = max(ks)
    out_clean = model(nf, nt, et, K=max_k, return_trace=True)
    norms_by_k = {str(k): round(float(out_clean["state_norms"][k - 1]), 4) for k in ks}
    cos_to_final_by_r = {str(r + 1): out_clean["cos_to_final"][r] for r in range(max_k)}
    cos_adj_by_r = {f"{r+1}_{r+2}": out_clean["cos_adjacent"][r] for r in range(max_k - 1)}

    g = torch.Generator().manual_seed(seed)
    delta = torch.randn((m, nf.shape[1], model.d), generator=g)
    delta = delta / delta.norm(dim=-1, keepdim=True).clamp(min=1e-8) * 0.05
    d_norm = float(delta.norm(dim=-1).mean().item())

    gains_by_k: dict[str, float] = {}
    for k in ks:
        oc = model(nf, nt, et, K=k)
        op = model(nf, nt, et, K=k, prelude_delta=delta)
        diff = float((op["loop_state"] - oc["loop_state"]).norm(dim=-1).mean().item())
        gains_by_k[str(k)] = round(diff / max(1e-8, d_norm), 4)
    return {
        "state_norm_by_K": norms_by_k,
        "perturbation_gain_by_K": gains_by_k,
        "cos_to_s16_by_r": cos_to_final_by_r,
        "cos_adjacent_by_r": cos_adj_by_r,
    }


def run_mechinterp_diagnostics(
    model: LCGRTv3LoopReasoner,
    val_ds: GraphBatchArrays,
    class_weights: torch.Tensor,
    *,
    K_audit: int = 12,
    grad_depths: tuple[int, ...] = (1, 2, 4, 6, 8, 12),
    n_probe: int = 160,
) -> dict[str, Any]:
    """Run adapter spectral audit, contraction curve, BPD pass-component audit, and LMT-03 depth cosines."""
    model.eval()
    spectral = model.adapter.spectral_audit(k=8)
    contraction = contraction_and_norm_audit(model, val_ds, n_probe=min(128, n_probe))

    m = min(n_probe, len(val_ds))
    nf = torch.from_numpy(val_ds.node_feats[:m]).float()
    nt = torch.from_numpy(val_ds.node_types[:m]).long()
    et = torch.from_numpy(val_ds.edge_types[:m])
    cm = torch.from_numpy(val_ds.cand_mask[:m])
    yf = torch.from_numpy(val_ds.y_fam[:m]).long()
    yp = torch.from_numpy(val_ds.y_prem[:m]).float()

    with torch.no_grad():
        out = model(nf, nt, et, K=K_audit, record_bpd_acts=True)
    bpd_qkv = bpd_pass_component_audit(out["attn_qkv_acts"], model.core.attn.qkv.weight, top_r=16)
    bpd_o = bpd_pass_component_audit(out["attn_o_acts"], model.core.attn.o.weight, top_r=16)
    bpd_mlp = bpd_pass_component_audit(out["mlp_w3_acts"], model.core.mlp.w3.weight, top_r=16)

    def _make_loss_fn(k_val: int):
        def _loss() -> torch.Tensor:
            o = model(nf, nt, et, K=k_val)
            l_f = F.cross_entropy(o["fam_logits"], yf, weight=class_weights)
            l_p = _premise_loss(o["prem_logits"], yp, cm)
            return l_f + 1.4 * l_p
        return _loss

    core_params = list(model.core.parameters()) + list(model.adapter.parameters())
    grad_cos_core = depth_gradient_cosines(core_params, {k: _make_loss_fn(k) for k in grad_depths})
    for p in model.parameters():
        p.grad = None

    return {
        "init_mode": model.init_mode,
        "adapter_spectral_audit": spectral,
        "contraction_audit": contraction,
        "bpd_pass_audit_core_attn_qkv": bpd_qkv,
        "bpd_pass_audit_core_attn_o": bpd_o,
        "bpd_pass_audit_core_mlp_w3": bpd_mlp,
        "lmt03_depth_gradient_cosines_core": grad_cos_core,
    }


# ---------------------------------------------------------------------------
# 3. LSA Dark-Fiber Rotation Audit (`fiber_preserving_dark_patch`, chord=0.25)
# ---------------------------------------------------------------------------

def run_lsa_dark_fiber_audit(
    model: LCGRTv3LoopReasoner,
    train_ds: GraphBatchArrays,
    val_ds: GraphBatchArrays,
    *,
    K: int = 12,
    chord: float = 0.25,
    seed: int = 17,
) -> tuple[dict[str, Any], torch.Tensor]:
    """Fit train-only premise/in-file contrast vector and verify exact `ker(P_head)` dark-fiber
    invariance at final loop `r=K` plus mid-loop (`r=K//2`) rotation into `im(P_head)` vs shams.
    """
    model.eval()
    mid_step = max(1, K // 2)
    eff_head_w = model.eff_head_weight().detach().cpu()  # [16, D]

    # Fit contrast vector STRICTLY on train_ds mid-loop states
    tr_out = predict_dataset(model, train_ds, K=K, patch_step=mid_step, collect_mid_state=True)
    mid_tr = tr_out["mid_state"]  # [M_tr, N, D]

    # Target slot contrast: hard non-simp / in-file premise states vs plain-auto states
    prem_m = train_ds.is_non_simp_prem
    auto_m = train_ds.is_plain_auto
    if int(auto_m.sum()) < 5:
        auto_m = ~prem_m
    d_tgt = torch.from_numpy(mid_tr[prem_m, 0, :].mean(axis=0) - mid_tr[auto_m, 0, :].mean(axis=0)).float()

    # Candidate node contrast: positive premise slots vs negative valid candidate slots
    pos_mask = train_ds.cand_mask & (train_ds.y_prem > 0.5)
    neg_mask = train_ds.cand_mask & (train_ds.y_prem <= 0.5)
    d_cand = torch.from_numpy(mid_tr[pos_mask].mean(axis=0) - mid_tr[neg_mask].mean(axis=0)).float()

    n_nodes = mid_tr.shape[1]
    d_full = torch.zeros((1, n_nodes, model.d), dtype=torch.float32)
    d_full[0, 0, :] = d_tgt / max(1e-8, float(d_tgt.norm().item()))
    d_full[0, 1:, :] = d_cand / max(1e-8, float(d_cand.norm().item()))

    d_obs, d_dark = split_head_fiber(d_full, eff_head_w)
    obs_frac = float((d_obs.norm() ** 2) / max(1e-8, float(d_full.norm() ** 2)))
    dark_frac = float((d_dark.norm() ** 2) / max(1e-8, float(d_full.norm() ** 2)))

    base_val = predict_dataset(model, val_ds, K=K)
    base_pred = base_val["fam_logits"].argmax(axis=1)
    orig_auto_ok = val_ds.is_plain_auto & (base_pred == val_ds.y_fam)
    orig_hard_wrong = val_ds.is_non_simp_prem & (base_pred != val_ds.y_fam)
    base_met = compute_eval_metrics(
        base_val["fam_logits"], base_val["prem_logits"], val_ds,
        orig_auto_correct=orig_auto_ok, orig_hard_wrong=orig_hard_wrong,
    )
    base_fam_lg = base_val["fam_logits"]
    base_prem_lg = base_val["prem_logits"]
    cm_val = val_ds.cand_mask

    def _eval_patch(patch_fn, p_step: int, ge_rad: list[float], ge_head: list[float]) -> dict[str, Any]:
        pr = predict_dataset(model, val_ds, K=K, patch_fn=patch_fn, patch_step=p_step)
        met = compute_eval_metrics(
            pr["fam_logits"], pr["prem_logits"], val_ds,
            orig_auto_correct=orig_auto_ok, orig_hard_wrong=orig_hard_wrong,
        )
        fam_d = float(np.abs(pr["fam_logits"] - base_fam_lg).mean())
        prem_d = float(np.abs(pr["prem_logits"][cm_val] - base_prem_lg[cm_val]).mean())
        return {
            "mean_abs_fam_logit_delta": round(fam_d, 6),
            "mean_abs_prem_logit_delta": round(prem_d, 6),
            "prem_margin_delta": round(met["prem_mean_margin"] - base_met["prem_mean_margin"], 5),
            "non_simp_prem_r1": met["non_simp_prem"]["prem_r1"],
            "non_simp_prem_mrr": met["non_simp_prem"]["prem_mrr"],
            "infile_prem_r1": met["infile_prem"]["prem_r1"],
            "infile_prem_mrr": met["infile_prem"]["prem_mrr"],
            "hard_multihop_mrr": met["hard_multihop"]["prem_mrr"],
            "collateral_corruption": met.get("collateral_corruption", 0.0),
            "max_radius_rel_err": float(f"{max(ge_rad):.2e}") if ge_rad else 0.0,
            "max_head_invariance_err": float(f"{max(ge_head):.2e}") if ge_head else 0.0,
        }

    by_pos: dict[str, Any] = {}
    for pos_name, p_step in [("mid_loop", mid_step), ("final_loop", K)]:
        pos_res: dict[str, Any] = {}

        # (1) dark_fiber_exact via fiber_preserving_dark_patch
        ge_r, ge_h = [], []
        def _dark_fn(s: torch.Tensor, dv=d_full, hw=eff_head_w, gr=ge_r, gh=ge_h):
            p, info = fiber_preserving_dark_patch(s, dv.to(s.device), hw.to(s.device), chord)
            gr.append(info["radius_rel_err"])
            gh.append(info["head_invariance_err"])
            return p
        pos_res["dark_fiber_exact"] = _eval_patch(_dark_fn, p_step, ge_r, ge_h)

        # (2) obs_fiber (im(P_head))
        ge_r2, ge_h2 = [], []
        def _obs_fn(s: torch.Tensor, dv=d_obs, gr=ge_r2):
            p, info = sphere_preserving_patch(s, dv.to(s.device), chord)
            gr.append(info["radius_rel_err"])
            return p
        pos_res["obs_fiber"] = _eval_patch(_obs_fn, p_step, ge_r2, ge_h2)

        # (3) full_tangent
        ge_r3, ge_h3 = [], []
        def _full_fn(s: torch.Tensor, dv=d_full, gr=ge_r3):
            p, info = sphere_preserving_patch(s, dv.to(s.device), chord)
            gr.append(info["radius_rel_err"])
            return p
        pos_res["full_tangent"] = _eval_patch(_full_fn, p_step, ge_r3, ge_h3)

        # (4) matched_dark_sham (3-draw mean using fiber_preserving_dark_patch with random direction)
        sham_dark_runs = []
        for sd in range(3):
            rng = torch.Generator().manual_seed(seed + 500 + 37 * sd + p_step)
            rdir = torch.randn(d_full.shape, generator=rng)
            gr_s, gh_s = [], []
            def _sd_fn(s: torch.Tensor, dv=rdir, hw=eff_head_w, gr=gr_s, gh=gh_s):
                p, info = fiber_preserving_dark_patch(s, dv.to(s.device), hw.to(s.device), chord)
                gr.append(info["radius_rel_err"])
                gh.append(info["head_invariance_err"])
                return p
            sham_dark_runs.append(_eval_patch(_sd_fn, p_step, gr_s, gh_s))
        pos_res["matched_dark_sham_mean3"] = {
            k: (max(x[k] for x in sham_dark_runs) if "err" in k else round(float(np.mean([x[k] for x in sham_dark_runs])), 6))
            for k in sham_dark_runs[0]
        }

        # (5) matched_tangent_sham (3-draw mean)
        sham_tan_runs = []
        for sd in range(3):
            rng = torch.Generator().manual_seed(seed + 900 + 37 * sd + p_step)
            gr_t = []
            def _st_fn(s: torch.Tensor, rg=rng, gr=gr_t):
                p, info = matched_tangent_sham(s, chord, rng=rg)
                gr.append(info["radius_rel_err"])
                return p
            sham_tan_runs.append(_eval_patch(_st_fn, p_step, gr_t, []))
        pos_res["matched_tangent_sham_mean3"] = {
            k: (max(x[k] for x in sham_tan_runs) if "err" in k else round(float(np.mean([x[k] for x in sham_tan_runs])), 6))
            for k in sham_tan_runs[0]
        }

        # (6) pure_radial_control
        pos_res["pure_radial_control"] = _eval_patch(lambda s: pure_radial_control(s, chord), p_step, [], [])
        by_pos[pos_name] = pos_res

    mid_dark_fam = by_pos["mid_loop"]["dark_fiber_exact"]["mean_abs_fam_logit_delta"]
    mid_sham_fam = by_pos["mid_loop"]["matched_dark_sham_mean3"]["mean_abs_fam_logit_delta"]
    mid_dark_prem = by_pos["mid_loop"]["dark_fiber_exact"]["mean_abs_prem_logit_delta"]
    mid_sham_prem = by_pos["mid_loop"]["matched_dark_sham_mean3"]["mean_abs_prem_logit_delta"]

    report = {
        "init_mode": model.init_mode,
        "K": K,
        "mid_step": mid_step,
        "chord_frac": chord,
        "head_rank": int(eff_head_w.shape[0]),
        "d_model": int(eff_head_w.shape[1]),
        "dark_fiber_dim": int(eff_head_w.shape[1] - eff_head_w.shape[0]),
        "contrast_im_P_head_energy_frac": round(obs_frac, 4),
        "contrast_ker_P_head_energy_frac": round(dark_frac, 4),
        "mid_dark_to_sham_fam_ratio": round(mid_dark_fam / max(1e-8, mid_sham_fam), 3),
        "mid_dark_to_sham_prem_ratio": round(mid_dark_prem / max(1e-8, mid_sham_prem), 3),
        "baseline": base_met,
        "by_position": by_pos,
    }
    return report, d_full


# ---------------------------------------------------------------------------
# 4. BPD Visit-Decoupled Low-Rank Residual Adapters (`rank=8`)
# ---------------------------------------------------------------------------

def fit_visit_decoupled_adapter(
    model: LCGRTv3LoopReasoner,
    adapt_ds: GraphBatchArrays,
    class_weights: torch.Tensor,
    *,
    mode: str = "late_only",
    rank: int = 8,
    K: int = 12,
    steps: int = 40,
    batch_size: int = 64,
    lr: float = 8e-3,
    seed: int = 17,
) -> VisitDecoupledAdapter:
    """Fit frozen-base `VisitDecoupledAdapter(rank=8)` on hard non-`simp` / multi-premise adapt train rows."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Focus strictly on hard non-simp / multi-premise / in-file train_hard_adapt rows
    hard_idx = np.flatnonzero(adapt_ds.is_non_simp_prem | adapt_ds.has_vis_infile | adapt_ds.is_hard_multihop)
    if len(hard_idx) < 32:
        hard_idx = np.arange(len(adapt_ds))

    adapter = VisitDecoupledAdapter(model.d, rank=rank, mode=mode)
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=2e-2)

    for _ in range(steps):
        pick = rng.choice(hard_idx, size=min(batch_size, len(hard_idx)), replace=False)
        nf = torch.from_numpy(adapt_ds.node_feats[pick]).float()
        nt = torch.from_numpy(adapt_ds.node_types[pick]).long()
        et = torch.from_numpy(adapt_ds.edge_types[pick])
        cm = torch.from_numpy(adapt_ds.cand_mask[pick])
        yf = torch.from_numpy(adapt_ds.y_fam[pick]).long()
        yp = torch.from_numpy(adapt_ds.y_prem[pick]).float()

        opt.zero_grad(set_to_none=True)
        out = model(nf, nt, et, K=K, visit_adapter=adapter)
        loss = (
            1.1 * F.cross_entropy(out["fam_logits"], yf, weight=class_weights, label_smoothing=0.02)
            + 1.5 * _premise_loss(out["prem_logits"], yp, cm)
        )
        loss.backward()
        nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt.step()

    for p in model.parameters():
        p.requires_grad_(True)
    adapter.eval()
    return adapter


def run_visit_decoupled_steering(
    model: LCGRTv3LoopReasoner,
    adapt_ds: GraphBatchArrays,
    val_ds: GraphBatchArrays,
    class_weights: torch.Tensor,
    *,
    K_eval: int = 12,
    K_easy: int = 6,
    rank: int = 8,
    steps: int = 40,
    seed: int = 17,
) -> tuple[dict[str, Any], VisitDecoupledAdapter, str]:
    """Compare `early_only`, `late_only`, `shared_all` VisitDecoupledAdapters fit on `train_hard_adapt`."""
    # Split adapt_ds 75/25 by index for leak-free mode selection (never select on val!)
    n_ad = len(adapt_ds)
    cut = max(1, int(0.75 * n_ad))
    ad_fit_mask = np.zeros(n_ad, dtype=bool); ad_fit_mask[:cut] = True
    ad_sel_mask = ~ad_fit_mask

    def _slice_ds(ds: GraphBatchArrays, mask: np.ndarray) -> GraphBatchArrays:
        idx = np.flatnonzero(mask)
        return GraphBatchArrays(
            node_feats=ds.node_feats[idx],
            node_types=ds.node_types[idx],
            edge_types=ds.edge_types[idx],
            cand_mask=ds.cand_mask[idx],
            cand_source=ds.cand_source[idx],
            y_fam=ds.y_fam[idx],
            y_prem=ds.y_prem[idx],
            has_vis_prem=ds.has_vis_prem[idx],
            has_vis_infile=ds.has_vis_infile[idx],
            has_vis_no_infile=ds.has_vis_no_infile[idx],
            is_non_simp_prem=ds.is_non_simp_prem[idx],
            is_hard_multihop=ds.is_hard_multihop[idx],
            is_plain_auto=ds.is_plain_auto[idx],
            cand_names=[ds.cand_names[i] for i in idx],
            meta=[ds.meta[i] for i in idx],
        )

    ad_fit = _slice_ds(adapt_ds, ad_fit_mask)
    ad_sel = _slice_ds(adapt_ds, ad_sel_mask)

    base_easy = predict_dataset(model, val_ds, K=K_easy)
    base_deep = predict_dataset(model, val_ds, K=K_eval)
    base_easy_pred = base_easy["fam_logits"].argmax(axis=1)
    base_deep_pred = base_deep["fam_logits"].argmax(axis=1)
    orig_auto_ok = val_ds.is_plain_auto & (base_easy_pred == val_ds.y_fam)
    orig_all_ok = (base_deep_pred == val_ds.y_fam)
    orig_hard_wrong = val_ds.is_non_simp_prem & (base_deep_pred != val_ds.y_fam)

    orig_r1_ok = np.zeros(len(val_ds), dtype=bool)
    for i in range(len(val_ds)):
        if val_ds.has_vis_prem[i]:
            cs = np.flatnonzero(val_ds.cand_mask[i])
            if cs.size > 0 and val_ds.y_prem[i, int(cs[int(np.argmax(base_deep["prem_logits"][i, cs]))])] > 0.5:
                orig_r1_ok[i] = True

    base_easy_met = compute_eval_metrics(base_easy["fam_logits"], base_easy["prem_logits"], val_ds, orig_auto_correct=orig_auto_ok)
    base_deep_met = compute_eval_metrics(
        base_deep["fam_logits"], base_deep["prem_logits"], val_ds,
        orig_auto_correct=orig_auto_ok, orig_all_correct=orig_all_ok,
        orig_prem_r1_correct=orig_r1_ok, orig_hard_wrong=orig_hard_wrong,
    )

    modes_out: dict[str, Any] = {}
    adapters: dict[str, VisitDecoupledAdapter] = {}
    sel_scores: dict[str, float] = {}

    for mode in ("early_only", "late_only", "shared_all"):
        adp_sel = fit_visit_decoupled_adapter(
            model, ad_fit, class_weights, mode=mode, rank=rank, K=K_eval, steps=steps, seed=seed
        )
        pr_sel = predict_dataset(model, ad_sel, K=K_eval, visit_adapter=adp_sel)
        msel = compute_eval_metrics(pr_sel["fam_logits"], pr_sel["prem_logits"], ad_sel)
        sel_scores[mode] = 0.5 * msel["non_simp_prem"]["prem_mrr"] + 0.3 * msel["infile_prem"]["prem_mrr"] + 0.2 * msel["macro_f1"]

        # Refit final adapter on full adapt_ds (still 100% train-split!)
        adp = fit_visit_decoupled_adapter(
            model, adapt_ds, class_weights, mode=mode, rank=rank, K=K_eval, steps=steps, seed=seed
        )
        adapters[mode] = adp
        pr_e = predict_dataset(model, val_ds, K=K_easy, visit_adapter=adp)
        pr_d = predict_dataset(model, val_ds, K=K_eval, visit_adapter=adp)

        met_e = compute_eval_metrics(pr_e["fam_logits"], pr_e["prem_logits"], val_ds, orig_auto_correct=orig_auto_ok)
        met_d = compute_eval_metrics(
            pr_d["fam_logits"], pr_d["prem_logits"], val_ds,
            orig_auto_correct=orig_auto_ok, orig_all_correct=orig_all_ok,
            orig_prem_r1_correct=orig_r1_ok, orig_hard_wrong=orig_hard_wrong,
        )
        easy_drift = float(np.abs(pr_e["fam_logits"][val_ds.is_plain_auto] - base_easy["fam_logits"][val_ds.is_plain_auto]).mean()) if val_ds.is_plain_auto.any() else 0.0
        modes_out[mode] = {
            "params": sum(p.numel() for p in adp.parameters()),
            "adapt_holdout_select_score": round(sel_scores[mode], 4),
            "val_K6_auto_collateral": met_e.get("collateral_corruption", 0.0),
            "val_K6_auto_logit_drift": round(easy_drift, 5),
            "val_K12_fam_acc": met_d["fam_acc"],
            "val_K12_macro_f1": met_d["macro_f1"],
            "val_K12_non_simp_prem_r1": met_d["non_simp_prem"]["prem_r1"],
            "val_K12_non_simp_prem_mrr": met_d["non_simp_prem"]["prem_mrr"],
            "val_K12_infile_prem_r1": met_d["infile_prem"]["prem_r1"],
            "val_K12_infile_prem_mrr": met_d["infile_prem"]["prem_mrr"],
            "val_K12_hard_multihop_r1": met_d["hard_multihop"]["prem_r1"],
            "val_K12_hard_multihop_mrr": met_d["hard_multihop"]["prem_mrr"],
            "val_K12_prem_r1_collateral": met_d.get("prem_r1_collateral_corruption", 0.0),
            "val_K12_delta_non_simp_r1": round(met_d["non_simp_prem"]["prem_r1"] - base_deep_met["non_simp_prem"]["prem_r1"], 4),
            "val_K12_delta_infile_r1": round(met_d["infile_prem"]["prem_r1"] - base_deep_met["infile_prem"]["prem_r1"], 4),
            "val_K12_delta_hard_mrr": round(met_d["hard_multihop"]["prem_mrr"] - base_deep_met["hard_multihop"]["prem_mrr"], 4),
        }

    best_mode = max(sel_scores, key=lambda m: sel_scores[m])
    report = {
        "rank": rank,
        "K_easy": K_easy,
        "K_eval": K_eval,
        "adapt_rows_n": len(adapt_ds),
        "selected_mode_on_adapt_cv": best_mode,
        "baseline_K6": base_easy_met,
        "baseline_K12": base_deep_met,
        "modes": modes_out,
    }
    return report, adapters[best_mode], best_mode


# ---------------------------------------------------------------------------
# 5. Real CGRT v3 Multi-Context Scoring (Pure NumPy/LBFGS, 5-Fold File-Grouped CV)
# ---------------------------------------------------------------------------

def roc_auc_score_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    pos = y == 1
    neg = y == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = s[order]
    i, n = 0, len(sorted_s)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return float((float(ranks[pos].sum()) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _fit_l2_logistic(X: np.ndarray, y: np.ndarray, l2: float = 2.0) -> np.ndarray:
    X_t = torch.tensor(X, dtype=torch.float64)
    y_t = torch.tensor(y, dtype=torch.float64)
    w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], lr=1.0, max_iter=80, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = X_t @ w
        bce = F.binary_cross_entropy_with_logits(z, y_t)
        reg = 0.5 * l2 * (w[:-1] ** 2).sum() / max(1, len(y))
        loss = bce + reg
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy()


CGRT_PREM_FEATS = (
    "p1", "p2", "p3",
    "p2_minus_p1", "p3_minus_p1", "p3_minus_p2",
    "p_max", "p_min", "p_std", "agree_top1",
    "is_local", "is_infile", "is_global", "bias",
)


def _extract_cgrt_prem_features(
    c1: np.ndarray,
    c2: np.ndarray,
    c3: np.ndarray,
    ds: GraphBatchArrays,
    *,
    shuffle_siblings: bool = False,
    seed: int = 17,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]], list[str]]:
    """Build candidate-level multi-context feature matrix over all valid candidates in `ds`."""
    rng = np.random.default_rng(seed) if shuffle_siblings else None
    rows_x = []
    rows_y = []
    idx_map: list[tuple[int, int]] = []
    files: list[str] = []

    for i in range(len(ds)):
        valid = np.flatnonzero(ds.cand_mask[i])
        if valid.size == 0:
            continue
        v1 = c1[i, valid].astype(np.float64)
        v2 = c2[i, valid].astype(np.float64)
        v3 = c3[i, valid].astype(np.float64)
        if shuffle_siblings and rng is not None and valid.size > 1:
            perm = rng.permutation(valid.size)
            v1 = v1[perm]
            v2 = v2[rng.permutation(valid.size)]
            v3 = v3[rng.permutation(valid.size)]

        # Softmax-normalized per-example candidate probabilities + raw centered logits
        def _zscore(v: np.ndarray) -> np.ndarray:
            return (v - v.mean()) / max(1e-4, float(v.std()))

        z1, z2, z3 = _zscore(v1), _zscore(v2), _zscore(v3)
        t1, t2, t3 = int(np.argmax(v1)), int(np.argmax(v2)), int(np.argmax(v3))
        agree = float((t1 == t2) and (t2 == t3))
        fn = ds.meta[i]["file"]
        for k_pos, slot in enumerate(valid):
            p1, p2, p3 = float(z1[k_pos]), float(z2[k_pos]), float(z3[k_pos])
            arr = (p1, p2, p3)
            src = int(ds.cand_source[i, slot])
            rows_x.append([
                p1, p2, p3,
                p2 - p1, p3 - p1, p3 - p2,
                max(arr), min(arr), float(np.std(arr)), agree,
                float(src == CAND_SRC_LOCAL),
                float(src == CAND_SRC_INFILE),
                float(src == CAND_SRC_GLOBAL),
                1.0,
            ])
            rows_y.append(int(ds.y_prem[i, slot] > 0.5))
            idx_map.append((i, int(slot)))
            files.append(fn)

    return np.array(rows_x, dtype=np.float64), np.array(rows_y, dtype=np.int64), idx_map, files


def _fit_cgrt_fam_weights(
    f1: np.ndarray,
    f2: np.ndarray,
    f3: np.ndarray,
    y_fam: np.ndarray,
    class_weights: torch.Tensor,
) -> np.ndarray:
    """Fit 3 non-negative context blend weights + temperature strictly on `train_hard_adapt`."""
    t1 = torch.tensor(f1, dtype=torch.float32)
    t2 = torch.tensor(f2, dtype=torch.float32)
    t3 = torch.tensor(f3, dtype=torch.float32)
    yt = torch.tensor(y_fam, dtype=torch.long)
    w_raw = torch.zeros(3, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([w_raw], lr=0.5, max_iter=50)

    def closure():
        opt.zero_grad()
        a = F.softmax(w_raw, dim=0)
        blended = a[0] * t1 + a[1] * t2 + a[2] * t3
        loss = F.cross_entropy(blended, yt, weight=class_weights) + 0.05 * (w_raw ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return F.softmax(w_raw.detach(), dim=0).numpy()


def run_cgrt_v3_reranking(
    model: LCGRTv3LoopReasoner,
    adapt_ds: GraphBatchArrays,
    val_ds: GraphBatchArrays,
    class_weights: torch.Tensor,
    *,
    dark_contrast_vec: torch.Tensor,
    visit_adapter: VisitDecoupledAdapter,
    chord: float = 0.25,
    seed: int = 17,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run real CGRT v3 multi-context reranking across 3 mechanistically distinct trajectories:
      ctx1: base K=6, r=1.0
      ctx2: deep/radial K=12, r=1.25
      ctx3: K=12 dark-fiber rotation (chord=0.25) + best BPD VisitDecoupledAdapter
    Compared against each single context, FLOP-matched K=16, and sibling-shuffled `cgrt_shuf`.
    """
    eff_head_w = model.eff_head_weight().detach().cpu()

    def _ctx3_patch(s: torch.Tensor):
        p, _ = fiber_preserving_dark_patch(s, dark_contrast_vec.to(s.device), eff_head_w.to(s.device), chord)
        return p

    def _run_3_contexts(ds: GraphBatchArrays):
        o1 = predict_dataset(model, ds, K=6, radial_scale=1.0)
        o2 = predict_dataset(model, ds, K=12, radial_scale=1.25)
        o3 = predict_dataset(model, ds, K=12, radial_scale=1.0, patch_fn=_ctx3_patch, patch_step=6, visit_adapter=visit_adapter)
        return o1, o2, o3

    ad1, ad2, ad3 = _run_3_contexts(adapt_ds)
    va1, va2, va3 = _run_3_contexts(val_ds)
    va_k16 = predict_dataset(model, val_ds, K=16, radial_scale=1.0)

    # Measure genuine context disagreement (top-1 premise & family) on adapt_ds and val_ds
    def _disagreement(o1, o2, o3, ds: GraphBatchArrays) -> dict[str, float]:
        fam_dis = 0
        prem_dis = 0
        prem_tot = 0
        diff12_p, diff13_p = [], []
        for i in range(len(ds)):
            f_preds = {int(o1["fam_logits"][i].argmax()), int(o2["fam_logits"][i].argmax()), int(o3["fam_logits"][i].argmax())}
            fam_dis += int(len(f_preds) > 1)
            valid = np.flatnonzero(ds.cand_mask[i])
            if valid.size >= 2:
                prem_tot += 1
                p_preds = {
                    int(valid[int(np.argmax(o1["prem_logits"][i, valid]))]),
                    int(valid[int(np.argmax(o2["prem_logits"][i, valid]))]),
                    int(valid[int(np.argmax(o3["prem_logits"][i, valid]))]),
                }
                prem_dis += int(len(p_preds) > 1)
                diff12_p.append(float(np.abs(o2["prem_logits"][i, valid] - o1["prem_logits"][i, valid]).mean()))
                diff13_p.append(float(np.abs(o3["prem_logits"][i, valid] - o1["prem_logits"][i, valid]).mean()))
        return {
            "fam_top1_disagreement_rate": round(fam_dis / max(1, len(ds)), 4),
            "prem_top1_disagreement_rate": round(prem_dis / max(1, prem_tot), 4),
            "mean_abs_prem_logit_ctx2_vs_ctx1": round(float(np.mean(diff12_p)), 4) if diff12_p else 0.0,
            "mean_abs_prem_logit_ctx3_vs_ctx1": round(float(np.mean(diff13_p)), 4) if diff13_p else 0.0,
        }

    dis_adapt = _disagreement(ad1, ad2, ad3, adapt_ds)
    dis_val = _disagreement(va1, va2, va3, val_ds)

    # Fit premise reranker on adapt_ds with 5-fold file-grouped CV
    X_ad, y_ad, _, files_ad = _extract_cgrt_prem_features(ad1["prem_logits"], ad2["prem_logits"], ad3["prem_logits"], adapt_ds)
    mu = X_ad[:, :-1].mean(axis=0)
    sd = np.maximum(X_ad[:, :-1].std(axis=0), 1e-6)
    Xs = np.ones_like(X_ad)
    Xs[:, :-1] = (X_ad[:, :-1] - mu) / sd

    uniq_files = sorted(set(files_ad))
    rng_py = random.Random(seed)
    rng_py.shuffle(uniq_files)
    n_folds = 5
    fold_of = {fn: idx % n_folds for idx, fn in enumerate(uniq_files)}
    row_folds = np.array([fold_of[fn] for fn in files_ad])
    oof = np.zeros(len(y_ad), dtype=np.float64)
    for f in range(n_folds):
        tr_m = row_folds != f
        va_m = row_folds == f
        if va_m.sum() == 0 or tr_m.sum() == 0:
            continue
        wf = _fit_l2_logistic(Xs[tr_m], y_ad[tr_m], l2=4.0)
        oof[va_m] = Xs[va_m] @ wf
    cv_auc = roc_auc_score_np(y_ad, oof)
    w_std = _fit_l2_logistic(Xs, y_ad, l2=4.0)
    train_auc = roc_auc_score_np(y_ad, Xs @ w_std)

    w_raw = np.zeros_like(w_std)
    w_raw[:-1] = w_std[:-1] / sd
    w_raw[-1] = w_std[-1] - float(np.dot(w_std[:-1], mu / sd))

    fam_blend = _fit_cgrt_fam_weights(ad1["fam_logits"], ad2["fam_logits"], ad3["fam_logits"], adapt_ds.y_fam, class_weights)

    def _apply_cgrt(o1, o2, o3, ds: GraphBatchArrays, *, shuffle_siblings: bool = False) -> tuple[np.ndarray, np.ndarray]:
        X_e, _, idx_map, _ = _extract_cgrt_prem_features(
            o1["prem_logits"], o2["prem_logits"], o3["prem_logits"], ds,
            shuffle_siblings=shuffle_siblings, seed=seed + 77,
        )
        scores = X_e @ w_raw
        prem_out = np.full_like(o1["prem_logits"], -1e4, dtype=np.float32)
        for s_val, (i_row, slot) in zip(scores, idx_map):
            prem_out[i_row, slot] = float(s_val)
        if shuffle_siblings:
            rng_f = np.random.default_rng(seed + 88)
            f_out = o1["fam_logits"].copy()
            for r_i in range(len(ds)):
                f_out[r_i] = f_out[r_i, rng_f.permutation(NUM_FAMILIES)]
        else:
            f_out = (fam_blend[0] * o1["fam_logits"] + fam_blend[1] * o2["fam_logits"] + fam_blend[2] * o3["fam_logits"]).astype(np.float32)
        return f_out, prem_out

    cgrt_fam_val, cgrt_prem_val = _apply_cgrt(va1, va2, va3, val_ds, shuffle_siblings=False)
    shuf_fam_val, shuf_prem_val = _apply_cgrt(va1, va2, va3, val_ds, shuffle_siblings=True)

    evals = {
        "ctx1_base_K6": compute_eval_metrics(va1["fam_logits"], va1["prem_logits"], val_ds),
        "ctx2_deep_radial_K12_r1.25": compute_eval_metrics(va2["fam_logits"], va2["prem_logits"], val_ds),
        "ctx3_dark_bpd_K12": compute_eval_metrics(va3["fam_logits"], va3["prem_logits"], val_ds),
        "flop_matched_K16": compute_eval_metrics(va_k16["fam_logits"], va_k16["prem_logits"], val_ds),
        "cgrt_v3": compute_eval_metrics(cgrt_fam_val, cgrt_prem_val, val_ds),
        "cgrt_shuf": compute_eval_metrics(shuf_fam_val, shuf_prem_val, val_ds),
    }

    report = {
        "contexts": ["ctx1_base_K6", "ctx2_deep_radial_K12_r1.25", "ctx3_dark_bpd_K12"],
        "adapt_disagreement": dis_adapt,
        "val_disagreement": dis_val,
        "prem_reranker": {
            "n_cand_rows": int(len(y_ad)),
            "n_pos": int(y_ad.sum()),
            "cv_5fold_file_grouped_auc": round(cv_auc, 4),
            "train_auc": round(train_auc, 4),
            "weights_std": {k: round(float(w_std[i]), 4) for i, k in enumerate(CGRT_PREM_FEATS)},
        },
        "fam_blend_weights": {
            "ctx1": round(float(fam_blend[0]), 4),
            "ctx2": round(float(fam_blend[1]), 4),
            "ctx3": round(float(fam_blend[2]), 4),
        },
        "val_evals": evals,
    }
    scorer_bundle = {
        "w_raw": w_raw,
        "fam_blend": fam_blend,
        "dark_contrast_vec": dark_contrast_vec,
        "eff_head_w": eff_head_w,
        "visit_adapter": visit_adapter,
        "chord": chord,
    }
    return report, scorer_bundle


def predict_with_cgrt_v3(
    model: LCGRTv3LoopReasoner,
    ds: GraphBatchArrays,
    bundle: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Run the fitted CGRT v3 3-context scorer on any dataset (e.g., live Lean val slice)."""
    dv = bundle["dark_contrast_vec"]
    hw = bundle["eff_head_w"]
    chord = bundle["chord"]
    va = bundle["visit_adapter"]

    def _ctx3_patch(s: torch.Tensor):
        p, _ = fiber_preserving_dark_patch(s, dv.to(s.device), hw.to(s.device), chord)
        return p

    o1 = predict_dataset(model, ds, K=6, radial_scale=1.0)
    o2 = predict_dataset(model, ds, K=12, radial_scale=1.25)
    o3 = predict_dataset(model, ds, K=12, radial_scale=1.0, patch_fn=_ctx3_patch, patch_step=6, visit_adapter=va)
    X_e, _, idx_map, _ = _extract_cgrt_prem_features(o1["prem_logits"], o2["prem_logits"], o3["prem_logits"], ds)
    scores = X_e @ bundle["w_raw"]
    prem_out = np.full_like(o1["prem_logits"], -1e4, dtype=np.float32)
    for s_val, (i_row, slot) in zip(scores, idx_map):
        prem_out[i_row, slot] = float(s_val)
    fb = bundle["fam_blend"]
    fam_out = (fb[0] * o1["fam_logits"] + fb[1] * o2["fam_logits"] + fb[2] * o3["fam_logits"]).astype(np.float32)
    return fam_out, prem_out


# ---------------------------------------------------------------------------
# 6. BPD Exact Null-Space Steering (`bpd_nullspace_update`, ridge_rel=1e-2)
# ---------------------------------------------------------------------------

def _apply_head_deltas(
    base_model: LCGRTv3LoopReasoner,
    d_fam: np.ndarray,
    d_prem: np.ndarray | None = None,
) -> LCGRTv3LoopReasoner:
    edited = copy.deepcopy(base_model)
    with torch.no_grad():
        edited.fam_head.weight.add_(torch.from_numpy(d_fam.T).to(edited.fam_head.weight.dtype))
        if d_prem is not None:
            edited.prem_head.weight.add_(torch.from_numpy(d_prem.T).to(edited.prem_head.weight.dtype))
    return edited


def run_bpd_nullspace_steering(
    model: LCGRTv3LoopReasoner,
    train_ds: GraphBatchArrays,
    adapt_ds: GraphBatchArrays,
    val_ds: GraphBatchArrays,
    *,
    K: int = 6,
    ridge_rel: float = 1e-2,
    seed: int = 17,
) -> tuple[dict[str, Any], LCGRTv3LoopReasoner]:
    """Compare BPD Exact Null-Space Edit (`n_keep < d_in=96`, `ridge_rel=1e-2`) vs
    energy-90 BPD vs dose-matched `unprotected_svd` vs `label_shuffled_nullspace_sham`.

    Protected `X_keep`: solved easy/auto train rows (from `train` / `adapt`).
    Target `(X_new, R)`: non-`simp` / in-file premise failures (from `adapt_ds`).
    """
    model.eval()
    tr = predict_dataset(model, train_ds, K=K, collect_phi=True)
    ad = predict_dataset(model, adapt_ds, K=K, collect_phi=True)
    va = predict_dataset(model, val_ds, K=K, collect_phi=True)

    tr_pred = tr["fam_logits"].argmax(axis=1)
    ad_pred = ad["fam_logits"].argmax(axis=1)
    va_pred = va["fam_logits"].argmax(axis=1)

    orig_val_auto_ok = val_ds.is_plain_auto & (va_pred == val_ds.y_fam)
    orig_val_all_ok = (va_pred == val_ds.y_fam)
    orig_val_prem_r1_ok = np.zeros(len(val_ds), dtype=bool)
    for i in range(len(val_ds)):
        if not val_ds.has_vis_prem[i]:
            continue
        cs = np.flatnonzero(val_ds.cand_mask[i])
        if cs.size > 0 and val_ds.y_prem[i, int(cs[int(np.argmax(va["prem_logits"][i, cs]))])] > 0.5:
            orig_val_prem_r1_ok[i] = True
    orig_val_hard_wrong = val_ds.is_non_simp_prem & (va_pred != val_ds.y_fam)

    base_val_metrics = compute_eval_metrics(
        va["fam_logits"], va["prem_logits"], val_ds,
        orig_auto_correct=orig_val_auto_ok,
        orig_all_correct=orig_val_all_ok,
        orig_prem_r1_correct=orig_val_prem_r1_ok,
        orig_hard_wrong=orig_val_hard_wrong,
    )

    rng = np.random.default_rng(seed)
    d_in = int(tr["phi_fam"].shape[1])  # 96

    # Protected rows: solved easy/auto train states (plus correctly solved train states if needed)
    keep_auto_idx = np.flatnonzero(train_ds.is_plain_auto & (tr_pred == train_ds.y_fam))
    if len(keep_auto_idx) < 40:
        extra_ok = np.flatnonzero((~train_ds.is_plain_auto) & (tr_pred == train_ds.y_fam))
        need = min(len(extra_ok), 60 - len(keep_auto_idx))
        keep_idx = np.concatenate([keep_auto_idx, rng.choice(extra_ok, size=need, replace=False)])
    else:
        keep_idx = keep_auto_idx

    X_keep_fam_full = tr["phi_fam"][keep_idx].astype(np.float64)
    # Exact rank-deficient protection strictly < d_in (leave >= 32 null dimensions out of 96!)
    m_exact = min(len(X_keep_fam_full), max(16, d_in - 32))
    X_keep_fam_exact = X_keep_fam_full[rng.permutation(len(X_keep_fam_full))[:m_exact]]

    # Target family failures from file-disjoint train_hard_adapt (non-simp / in-file premise rows)
    fail_fam_idx = np.flatnonzero((adapt_ds.is_non_simp_prem | adapt_ds.has_vis_infile) & (ad_pred != adapt_ds.y_fam))
    X_new_fam = ad["phi_fam"][fail_fam_idx].astype(np.float64)
    logits_fail = ad["fam_logits"][fail_fam_idx].astype(np.float64)
    R_fam = np.zeros_like(logits_fail, dtype=np.float64)
    for row_i, idx in enumerate(fail_fam_idx):
        gt = int(adapt_ds.y_fam[idx])
        wp = int(ad_pred[idx])
        gap = max(0.5, float(logits_fail[row_i, wp] - logits_fail[row_i, gt]) + 1.2)
        R_fam[row_i, gt] = +gap
        R_fam[row_i, wp] = -0.6 * gap
        if wp != FAM_TO_ID["simp_auto"]:
            R_fam[row_i, FAM_TO_ID["simp_auto"]] = -0.20 * gap

    # Premise head protection: originally-correct top-1 premise candidate pairs on train_ds
    prem_keep_rows = []
    for idx in np.flatnonzero(train_ds.has_vis_prem)[:400]:
        cs = np.flatnonzero(train_ds.cand_mask[idx])
        if cs.size == 0:
            continue
        top_s = int(cs[int(np.argmax(tr["prem_logits"][idx, cs]))])
        if train_ds.y_prem[idx, top_s] > 0.5:
            prem_keep_rows.append(tr["phi_prem"][idx, top_s])
    X_keep_prem_all = np.stack(prem_keep_rows, axis=0).astype(np.float64) if prem_keep_rows else np.zeros((0, d_in))
    m_exact_p = min(len(X_keep_prem_all), max(16, d_in - 32))
    X_keep_prem_exact = X_keep_prem_all[rng.permutation(len(X_keep_prem_all))[:m_exact_p]] if m_exact_p > 0 else np.zeros((0, d_in))

    # Premise failures on train_hard_adapt (prioritize in-file & non-simp premise ranking errors!)
    prem_new_x, prem_new_r = [], []
    adapt_prem_order = np.concatenate([
        np.flatnonzero(adapt_ds.has_vis_infile),
        np.flatnonzero(adapt_ds.is_non_simp_prem & (~adapt_ds.has_vis_infile)),
    ])
    for idx in adapt_prem_order:
        cs = np.flatnonzero(adapt_ds.cand_mask[idx])
        if cs.size < 2:
            continue
        sc = ad["prem_logits"][idx, cs]
        top_slot = int(cs[int(np.argmax(sc))])
        pos_slots = np.flatnonzero(adapt_ds.y_prem[idx] > 0.5)
        if pos_slots.size == 0 or top_slot in set(pos_slots.tolist()):
            continue
        pos_s = int(pos_slots[0])
        gap = max(0.6, float(ad["prem_logits"][idx, top_slot] - ad["prem_logits"][idx, pos_s]) + 1.2)
        prem_new_x.append(ad["phi_prem"][idx, pos_s])
        prem_new_r.append([+gap])
        prem_new_x.append(ad["phi_prem"][idx, top_slot])
        prem_new_r.append([-0.7 * gap])
        if len(prem_new_x) >= 500:
            break
    X_new_prem = np.stack(prem_new_x, axis=0).astype(np.float64) if prem_new_x else np.zeros((0, d_in))
    R_prem = np.array(prem_new_r, dtype=np.float64) if prem_new_r else np.zeros((0, 1))

    w_fam_norm = float(model.fam_head.weight.detach().norm().item())
    w_prem_norm = float(model.prem_head.weight.detach().norm().item())
    max_norm_fam = 0.65 * w_fam_norm
    max_norm_prem = 0.55 * w_prem_norm

    def _eval_edit(d_f: np.ndarray, d_p: np.ndarray | None, xk_f: np.ndarray, xk_p: np.ndarray, info_f: dict, info_p: dict | None):
        ed_model = _apply_head_deltas(model, d_f, d_p)
        va_ed = predict_dataset(ed_model, val_ds, K=K)
        met = compute_eval_metrics(
            va_ed["fam_logits"], va_ed["prem_logits"], val_ds,
            orig_auto_correct=orig_val_auto_ok,
            orig_all_correct=orig_val_all_ok,
            orig_prem_r1_correct=orig_val_prem_r1_ok,
            orig_hard_wrong=orig_val_hard_wrong,
        )
        met["train_fam_keep_leak"] = float(f"{keep_leak(xk_f, d_f):.3e}")
        met["train_prem_keep_leak"] = float(f"{keep_leak(xk_p, d_p):.3e}") if (d_p is not None and len(xk_p) > 0) else 0.0
        met["fam_edit_frob"] = round(float(np.linalg.norm(d_f)), 4)
        met["prem_edit_frob"] = round(float(np.linalg.norm(d_p)), 4) if d_p is not None else 0.0
        met["fam_edit_info"] = {
            k: (float(f"{v:.3e}") if "leak" in k else (round(v, 4) if isinstance(v, float) else v))
            for k, v in info_f.items()
        }
        if info_p is not None and d_p is not None:
            met["prem_edit_info"] = {
                k: (float(f"{v:.3e}") if "leak" in k else (round(v, 4) if isinstance(v, float) else v))
                for k, v in info_p.items()
            }
        return met, ed_model

    # 1. BPD Exact Null-Space (`n_keep < d_in = 96`, `ridge_rel = 1e-2`)
    D_fam_ex, info_f_ex = bpd_nullspace_update(
        X_keep_fam_exact, X_new_fam, R_fam, ridge_rel=ridge_rel, rank=6, max_norm=max_norm_fam
    )
    D_prem_ex, info_p_ex = (
        bpd_nullspace_update(
            X_keep_prem_exact, X_new_prem, R_prem, ridge_rel=ridge_rel, rank=1, max_norm=max_norm_prem
        )
        if len(X_new_prem) > 0
        else (None, None)
    )
    met_exact, model_bpd_exact = _eval_edit(D_fam_ex, D_prem_ex, X_keep_fam_exact, X_keep_prem_exact, info_f_ex, info_p_ex)

    # Exact Frobenius norms for dose-matched comparators
    dose_fam = float(np.linalg.norm(D_fam_ex))
    dose_prem = float(np.linalg.norm(D_prem_ex)) if D_prem_ex is not None else max_norm_prem

    # 2. BPD Energy-90 Protection over ALL protected rows
    D_fam_en, info_f_en = bpd_nullspace_update(
        X_keep_fam_full, X_new_fam, R_fam, ridge_rel=ridge_rel, rank=6, keep_energy_frac=0.90, max_norm=max(dose_fam, 1e-6)
    )
    D_prem_en, info_p_en = (
        bpd_nullspace_update(
            X_keep_prem_all, X_new_prem, R_prem, ridge_rel=ridge_rel, rank=1, keep_energy_frac=0.90, max_norm=max(dose_prem, 1e-6)
        )
        if len(X_new_prem) > 0
        else (None, None)
    )
    met_energy, _ = _eval_edit(D_fam_en, D_prem_en, X_keep_fam_full, X_keep_prem_all, info_f_en, info_p_en)

    # 3. Dose-Matched Unprotected SVD comparator (ignores X_keep!)
    D_fam_un, info_f_un = unprotected_svd_update(
        X_new_fam, R_fam, ridge_rel=ridge_rel, rank=6, max_norm=max(dose_fam, 1e-6)
    )
    D_prem_un, info_p_un = (
        unprotected_svd_update(X_new_prem, R_prem, ridge_rel=ridge_rel, rank=1, max_norm=max(dose_prem, 1e-6))
        if len(X_new_prem) > 0
        else (None, None)
    )
    met_unprot, _ = _eval_edit(D_fam_un, D_prem_un, X_keep_fam_exact, X_keep_prem_exact, info_f_un, info_p_un)

    # 4. Label-Shuffled Null-Space Sham (same X_keep_exact, same X_new, permuted R!)
    shuf_f = rng.permutation(len(R_fam))
    D_fam_sh, info_f_sh = bpd_nullspace_update(
        X_keep_fam_exact, X_new_fam, R_fam[shuf_f], ridge_rel=ridge_rel, rank=6, max_norm=max(dose_fam, 1e-6)
    )
    if len(X_new_prem) > 0:
        shuf_p = rng.permutation(len(R_prem))
        D_prem_sh, info_p_sh = bpd_nullspace_update(
            X_keep_prem_exact, X_new_prem, R_prem[shuf_p], ridge_rel=ridge_rel, rank=1, max_norm=max(dose_prem, 1e-6)
        )
    else:
        D_prem_sh, info_p_sh = None, None
    met_sham, _ = _eval_edit(D_fam_sh, D_prem_sh, X_keep_fam_exact, X_keep_prem_exact, info_f_sh, info_p_sh)

    report = {
        "K": K,
        "d_in": d_in,
        "ridge_rel": ridge_rel,
        "train_keep_full_n": int(len(X_keep_fam_full)),
        "train_keep_exact_n": int(m_exact),
        "train_keep_prem_exact_n": int(m_exact_p),
        "adapt_fail_fam_n": int(len(fail_fam_idx)),
        "adapt_fail_prem_pairs_n": int(len(X_new_prem)),
        "baseline": base_val_metrics,
        "bpd_nullspace_exact": met_exact,
        "bpd_nullspace_energy90": met_energy,
        "unprotected_svd": met_unprot,
        "label_shuffled_nullspace_sham": met_sham,
    }
    return report, model_bpd_exact

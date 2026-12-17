"""LSA + BPD Mechanistic Diagnostics and Sham-Controlled Anti-simp-Collapse Steering Battery.

Uses shared primitives from `lcgrt_v3/common.py`:
  - `adapter.spectral_audit()`, state norm & perturbation gain across K = 1..16
  - LMT-03 `depth_gradient_cosines` across K in {1, 2, 4, 6}
  - `bpd_pass_component_audit` (`early_late_profile_cos`)
  - LSA sphere-preserving anti-simp steering: full vs im(P_head) vs ker(P_head) dark fiber
    vs dose-matched `matched_tangent_sham` vs `pure_radial_control` at chord_frac in {0.15, 0.25}
  - Pre-adapter radial gate (`radial_scale` in {0.75, 1.0, 1.25, 1.5})
  - BPD null-space protected weight edit (`bpd_nullspace_update`) vs `unprotected_svd_update`
    vs label-shuffled null-space sham on coda readout heads (`W_fam` + `W_prem`).
"""
from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from lcgrt_v3.common import (
    bpd_nullspace_update,
    bpd_pass_component_audit,
    depth_gradient_cosines,
    keep_leak,
    matched_tangent_sham,
    pure_radial_control,
    sphere_preserving_patch,
    split_head_fiber,
    unprotected_svd_update,
)
from .data_graph import AUTO_EASY_FAMS, FAM_TO_ID, GraphBatchArrays, NUM_FAMILIES
from .models import LCGRTv3LoopReasoner, LegacyLoopReasoner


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
    """Compute overall, non-simp premise-bearing, multi-hop hard, and collateral-corruption metrics."""
    n = len(ds)
    pred_fam = fam_logits.argmax(axis=1)
    y_fam = ds.y_fam
    acc = float((pred_fam == y_fam).mean())

    # Macro-F1 across present families
    f1s = []
    for c in range(NUM_FAMILIES):
        tp = int(((pred_fam == c) & (y_fam == c)).sum())
        fp = int(((pred_fam == c) & (y_fam != c)).sum())
        fn = int(((pred_fam != c) & (y_fam == c)).sum())
        if tp + fp + fn == 0:
            continue
        f1s.append((2.0 * tp) / max(1.0, 2.0 * tp + fp + fn))
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0

    # Per-example premise ranking metrics over visible candidate slots
    r1_list, r4_list, mrr_list = [], [], []
    r1_all = np.zeros(n, dtype=np.float32)
    r4_all = np.zeros(n, dtype=np.float32)
    mrr_all = np.zeros(n, dtype=np.float32)
    for i in range(n):
        if not ds.has_vis_prem[i]:
            continue
        valid_idx = np.flatnonzero(ds.cand_mask[i])
        if valid_idx.size == 0:
            continue
        sc = prem_logits[i, valid_idx]
        order = valid_idx[np.argsort(-sc)]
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

    # Plain-simp/auto subset (for collateral corruption tracking)
    auto_mask = ds.is_plain_auto
    non_simp_mask = ds.is_non_simp_prem
    hard_mask = ds.is_hard_multihop
    single_mask = ds.is_non_simp_prem & (~ds.is_hard_multihop)

    res: dict[str, Any] = {
        "n": n,
        "fam_acc": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "simp_auto_pred_rate": round(float((pred_fam == FAM_TO_ID["simp_auto"]).mean()), 4),
        "prem_r1": round(float(np.mean(r1_list)), 4) if r1_list else 0.0,
        "prem_r4": round(float(np.mean(r4_list)), 4) if r4_list else 0.0,
        "prem_mrr": round(float(np.mean(mrr_list)), 4) if mrr_list else 0.0,
        "non_simp_prem": _subset_metrics(non_simp_mask),
        "single_prem": _subset_metrics(single_mask),
        "hard_multihop": _subset_metrics(hard_mask),
        "plain_auto": _subset_metrics(auto_mask),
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
    model: torch.nn.Module,
    ds: GraphBatchArrays,
    *,
    K: int = 6,
    batch_size: int = 128,
    radial_scale: float = 1.0,
    patch_fn=None,
    patch_step: int | None = None,
    collect_coda_feats: bool = False,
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
        kw: dict[str, Any] = {"K": K}
        if isinstance(model, LCGRTv3LoopReasoner):
            kw.update(radial_scale=radial_scale, patch_fn=patch_fn, patch_step=patch_step)
        out = model(nf, nt, et, **kw)
        fam_all.append(out["fam_logits"].cpu().numpy())
        prem_all.append(out["prem_logits"].cpu().numpy())
        if collect_coda_feats:
            pf, pp = model.readout_features(out["coda_h"], nt)
            phi_fam_all.append(pf.cpu().numpy())
            phi_prem_all.append(pp.cpu().numpy())
        if collect_mid_state and "mid_state" in out:
            mid_all.append(out["mid_state"].cpu().numpy())
    res: dict[str, Any] = {
        "fam_logits": np.concatenate(fam_all, axis=0),
        "prem_logits": np.concatenate(prem_all, axis=0),
    }
    if collect_coda_feats:
        res["phi_fam"] = np.concatenate(phi_fam_all, axis=0)
        res["phi_prem"] = np.concatenate(phi_prem_all, axis=0)
    if collect_mid_state:
        res["mid_state"] = np.concatenate(mid_all, axis=0)
    return res


@torch.no_grad()
def norm_and_perturbation_audit(
    model: LCGRTv3LoopReasoner | LegacyLoopReasoner,
    ds: GraphBatchArrays,
    ks: tuple[int, ...] = (1, 2, 4, 6, 8, 12, 16),
    n_probe: int = 128,
    seed: int = 17,
) -> dict[str, Any]:
    """Measure per-loop state norm ||s_r||_2 and perturbation gain ||s_K(e+delta)-s_K(e)||/||delta||."""
    model.eval()
    m = min(n_probe, len(ds))
    nf = torch.from_numpy(ds.node_feats[:m]).float()
    nt = torch.from_numpy(ds.node_types[:m]).long()
    et = torch.from_numpy(ds.edge_types[:m])
    max_k = max(ks)
    out_clean = model(nf, nt, et, K=max_k, return_trace=True)
    norms_by_k = {str(k): round(float(out_clean["state_norms"][k - 1]), 4) for k in ks}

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
    return {"state_norm_by_K": norms_by_k, "perturbation_gain_by_K": gains_by_k}


def run_mechinterp_diagnostics(
    model: LCGRTv3LoopReasoner,
    val_ds: GraphBatchArrays,
    class_weights: torch.Tensor,
    *,
    K_audit: int = 8,
    n_probe: int = 160,
) -> dict[str, Any]:
    """Run adapter spectral audit, BPD pass-component audit, and LMT-03 depth gradient cosines."""
    model.eval()
    spectral = model.adapter.spectral_audit(k=8)

    m = min(n_probe, len(val_ds))
    nf = torch.from_numpy(val_ds.node_feats[:m]).float()
    nt = torch.from_numpy(val_ds.node_types[:m]).long()
    et = torch.from_numpy(val_ds.edge_types[:m])
    cm = torch.from_numpy(val_ds.cand_mask[:m])
    yf = torch.from_numpy(val_ds.y_fam[:m]).long()
    yp = torch.from_numpy(val_ds.y_prem[:m]).float()

    with torch.no_grad():
        out = model(nf, nt, et, K=K_audit, record_bpd_acts=True)
    bpd_attn = bpd_pass_component_audit(out["attn_in_acts"], model.core.attn.o.weight, top_r=16)
    bpd_mlp = bpd_pass_component_audit(out["mlp_in_acts"], model.core.mlp.w3.weight, top_r=16)

    # LMT-03 depth gradient cosines on real Mathlib val batch across K in {1, 2, 4, 6}
    def _make_loss_fn(k_val: int):
        def _loss() -> torch.Tensor:
            o = model(nf, nt, et, K=k_val)
            l_f = F.cross_entropy(o["fam_logits"], yf, weight=class_weights)
            # Masked BCE with pos_weight=4.0
            bce = F.binary_cross_entropy_with_logits(
                o["prem_logits"], yp, reduction="none", pos_weight=torch.tensor(4.0)
            )
            l_p = (bce * cm.float()).sum() / cm.float().sum().clamp(min=1.0)
            return l_f + 1.5 * l_p
        return _loss

    core_params = list(model.core.parameters()) + list(model.adapter.parameters())
    all_params = list(model.parameters())
    grad_cos_core = depth_gradient_cosines(core_params, {k: _make_loss_fn(k) for k in (1, 2, 4, 6)})
    grad_cos_all = depth_gradient_cosines(all_params, {k: _make_loss_fn(k) for k in (1, 2, 4, 6)})
    # Clean residual grads
    for p in all_params:
        p.grad = None

    return {
        "adapter_spectral_audit": spectral,
        "bpd_pass_audit_core_attn_o": bpd_attn,
        "bpd_pass_audit_core_mlp_w3": bpd_mlp,
        "lmt03_depth_gradient_cosines_core": grad_cos_core,
        "lmt03_depth_gradient_cosines_all": grad_cos_all,
    }


def run_lsa_anti_simp_steering(
    model: LCGRTv3LoopReasoner,
    train_ds: GraphBatchArrays,
    val_ds: GraphBatchArrays,
    *,
    K: int = 6,
    patch_step: int = 3,
    chords: tuple[float, ...] = (0.15, 0.25),
    seed: int = 17,
) -> tuple[dict[str, Any], torch.Tensor]:
    """Fit train-only anti-simp latent contrast vector at s_mid and run sham-controlled LSA sweep on val."""
    model.eval()
    # 1. Baseline val predictions
    base_val = predict_dataset(model, val_ds, K=K)
    base_pred = base_val["fam_logits"].argmax(axis=1)
    orig_auto_ok = val_ds.is_plain_auto & (base_pred == val_ds.y_fam)
    orig_hard_wrong = val_ds.is_non_simp_prem & (base_pred != val_ds.y_fam)
    base_metrics = compute_eval_metrics(
        base_val["fam_logits"], base_val["prem_logits"], val_ds,
        orig_auto_correct=orig_auto_ok, orig_hard_wrong=orig_hard_wrong,
    )

    # 2. Fit contrast direction STRICTLY on train_ds mid-loop states
    tr_out = predict_dataset(model, train_ds, K=K, patch_step=patch_step, collect_mid_state=True)
    mid_tr = tr_out["mid_state"]  # [M_tr, N, D]
    prem_mask_tr = train_ds.is_non_simp_prem
    auto_mask_tr = train_ds.is_plain_auto
    # Compute node-slot-aware contrast (target slot 0 + pooled candidate slots)
    mu_prem_tgt = mid_tr[prem_mask_tr, 0, :].mean(axis=0)
    mu_auto_tgt = mid_tr[auto_mask_tr, 0, :].mean(axis=0)
    d_tgt = torch.from_numpy(mu_prem_tgt - mu_auto_tgt).float()  # [D]

    # Candidate-node contrast (valid candidate slots in premise-bearing vs plain-auto)
    cm_tr = train_ds.cand_mask
    prem_cands = mid_tr[prem_mask_tr][cm_tr[prem_mask_tr]]
    auto_cands = mid_tr[auto_mask_tr][cm_tr[auto_mask_tr]]
    d_cand = torch.from_numpy(prem_cands.mean(axis=0) - auto_cands.mean(axis=0)).float()  # [D]

    # Build broadcastable [1, N, D] direction (target gets d_tgt, other nodes get d_cand)
    n_nodes = mid_tr.shape[1]
    d_full = torch.zeros((1, n_nodes, model.d), dtype=torch.float32)
    d_full[0, 0, :] = d_tgt
    d_full[0, 1:, :] = d_cand

    head_w = model.head_subspace_weight_d().detach().cpu()  # [9, D]
    d_obs, d_dark = split_head_fiber(d_full, head_w)
    obs_frac = float(d_obs.norm() / max(1e-8, float(d_full.norm())))
    dark_frac = float(d_dark.norm() / max(1e-8, float(d_full.norm())))

    results: dict[str, Any] = {
        "K": K,
        "patch_step": patch_step,
        "train_prem_states_n": int(prem_mask_tr.sum()),
        "train_auto_states_n": int(auto_mask_tr.sum()),
        "contrast_im_P_head_norm_frac": round(obs_frac, 4),
        "contrast_ker_P_head_norm_frac": round(dark_frac, 4),
        "baseline": base_metrics,
        "sweeps": {},
    }

    for c in chords:
        sweep_c: dict[str, Any] = {}
        # (a) full, (b) im(P_head), (c) ker(P_head) dark fiber
        for label, d_vec in [("full_anti_simp", d_full), ("im_P_head", d_obs), ("ker_P_head_dark", d_dark)]:
            geom_errs, geom_chords = [], []

            def _patch(s: torch.Tensor, dv=d_vec, cf=c, ge=geom_errs, gc=geom_chords):
                p, info = sphere_preserving_patch(s, dv.to(s.device), cf)
                ge.append(info["radius_rel_err"])
                gc.append(info["mean_chord_frac"])
                return p

            pred = predict_dataset(model, val_ds, K=K, patch_fn=_patch, patch_step=patch_step)
            met = compute_eval_metrics(
                pred["fam_logits"], pred["prem_logits"], val_ds,
                orig_auto_correct=orig_auto_ok, orig_hard_wrong=orig_hard_wrong,
            )
            met["max_radius_rel_err"] = float(f"{max(geom_errs):.2e}") if geom_errs else 0.0
            met["mean_chord_frac"] = round(float(np.mean(geom_chords)), 5) if geom_chords else 0.0
            sweep_c[label] = met

        # (d) matched_tangent_sham (averaged over 3 random draws)
        sham_runs = []
        for s_draw in range(3):
            rng = torch.Generator().manual_seed(seed + 1000 * s_draw + int(round(c * 100)))
            geom_errs_s, geom_chords_s = [], []

            def _sham_patch(s: torch.Tensor, rgen=rng, cf=c, ge=geom_errs_s, gc=geom_chords_s):
                p, info = matched_tangent_sham(s, cf, rng=rgen)
                ge.append(info["radius_rel_err"])
                gc.append(info["mean_chord_frac"])
                return p

            pred_s = predict_dataset(model, val_ds, K=K, patch_fn=_sham_patch, patch_step=patch_step)
            ms = compute_eval_metrics(
                pred_s["fam_logits"], pred_s["prem_logits"], val_ds,
                orig_auto_correct=orig_auto_ok, orig_hard_wrong=orig_hard_wrong,
            )
            ms["max_radius_rel_err"] = float(f"{max(geom_errs_s):.2e}") if geom_errs_s else 0.0
            ms["mean_chord_frac"] = round(float(np.mean(geom_chords_s)), 5) if geom_chords_s else 0.0
            sham_runs.append(ms)

        # Average scalar metrics across 3 sham draws
        sweep_c["matched_tangent_sham_mean3"] = {
            "fam_acc": round(float(np.mean([x["fam_acc"] for x in sham_runs])), 4),
            "macro_f1": round(float(np.mean([x["macro_f1"] for x in sham_runs])), 4),
            "non_simp_prem": {
                "fam_acc": round(float(np.mean([x["non_simp_prem"]["fam_acc"] for x in sham_runs])), 4),
                "non_simp_pred_rate": round(float(np.mean([x["non_simp_prem"]["non_simp_pred_rate"] for x in sham_runs])), 4),
                "prem_r1": round(float(np.mean([x["non_simp_prem"]["prem_r1"] for x in sham_runs])), 4),
                "prem_r4": round(float(np.mean([x["non_simp_prem"]["prem_r4"] for x in sham_runs])), 4),
                "prem_mrr": round(float(np.mean([x["non_simp_prem"]["prem_mrr"] for x in sham_runs])), 4),
            },
            "collateral_corruption": round(float(np.mean([x.get("collateral_corruption", 0.0) for x in sham_runs])), 4),
            "hard_fam_recovery": round(float(np.mean([x.get("hard_fam_recovery", 0.0) for x in sham_runs])), 4),
            "max_radius_rel_err": max(x["max_radius_rel_err"] for x in sham_runs),
            "mean_chord_frac": round(float(np.mean([x["mean_chord_frac"] for x in sham_runs])), 5),
        }

        # (e) pure_radial_control
        def _rad_patch(s: torch.Tensor, cf=c):
            return pure_radial_control(s, cf)

        pred_r = predict_dataset(model, val_ds, K=K, patch_fn=_rad_patch, patch_step=patch_step)
        sweep_c["pure_radial_control"] = compute_eval_metrics(
            pred_r["fam_logits"], pred_r["prem_logits"], val_ds,
            orig_auto_correct=orig_auto_ok, orig_hard_wrong=orig_hard_wrong,
        )

        results["sweeps"][f"chord_{c:.2f}"] = sweep_c

    return results, d_full


def run_radial_gate_sweep(
    model: LCGRTv3LoopReasoner,
    val_ds: GraphBatchArrays,
    *,
    scales: tuple[float, ...] = (0.75, 1.0, 1.25, 1.5),
    K: int = 6,
) -> dict[str, Any]:
    """Sweep pre-adapter radial_scale on val, broken down by easy/auto vs single-prem vs hard multi-hop."""
    out: dict[str, Any] = {"K": K, "scales": {}}
    base = predict_dataset(model, val_ds, K=K, radial_scale=1.0)
    base_pred = base["fam_logits"].argmax(axis=1)
    orig_auto_ok = val_ds.is_plain_auto & (base_pred == val_ds.y_fam)
    for sc in scales:
        pr = predict_dataset(model, val_ds, K=K, radial_scale=sc)
        out["scales"][f"{sc:.2f}"] = compute_eval_metrics(
            pr["fam_logits"], pr["prem_logits"], val_ds, orig_auto_correct=orig_auto_ok
        )
    return out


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
    val_ds: GraphBatchArrays,
    *,
    K: int = 6,
    seed: int = 17,
) -> tuple[dict[str, Any], LCGRTv3LoopReasoner]:
    """Compare BPD Null-Space Protected Edit vs Unprotected SVD vs Label-Shuffled Null-Space Sham.

    Edits coda readout heads `W_fam` ([8, 2D]) and `W_prem` ([1, 2D]):
      - X_keep: originally-correct plain-simp/auto train states
      - X_new, R: hard non-simp premise-binding train failure states
    Runs BOTH:
      (1) exact_lowrank_keep (m_keep = 110 < d_in = 176 -> exact machine-precision keep_leak ~ 1e-16),
      (2) full_energy_keep (ALL originally-correct auto train states protected at keep_energy_frac=0.90).
    Returns (report_dict, best_bpd_edited_model).
    """
    model.eval()
    tr = predict_dataset(model, train_ds, K=K, collect_coda_feats=True)
    va = predict_dataset(model, val_ds, K=K, collect_coda_feats=True)

    tr_pred = tr["fam_logits"].argmax(axis=1)
    va_pred = va["fam_logits"].argmax(axis=1)

    orig_val_auto_ok = val_ds.is_plain_auto & (va_pred == val_ds.y_fam)
    orig_val_all_ok = (va_pred == val_ds.y_fam)
    orig_val_prem_r1_ok = np.zeros(len(val_ds), dtype=bool)
    for i in range(len(val_ds)):
        if not val_ds.has_vis_prem[i]:
            continue
        c_slots = np.flatnonzero(val_ds.cand_mask[i])
        if c_slots.size > 0:
            top_s = int(c_slots[int(np.argmax(va["prem_logits"][i, c_slots]))])
            if val_ds.y_prem[i, top_s] > 0.5:
                orig_val_prem_r1_ok[i] = True
    orig_val_hard_wrong = val_ds.is_non_simp_prem & (va_pred != val_ds.y_fam)
    base_val_metrics = compute_eval_metrics(
        va["fam_logits"], va["prem_logits"], val_ds,
        orig_auto_correct=orig_val_auto_ok,
        orig_all_correct=orig_val_all_ok,
        orig_prem_r1_correct=orig_val_prem_r1_ok,
        orig_hard_wrong=orig_val_hard_wrong,
    )

    # Protected train set: originally-correct plain-simp/auto states
    keep_idx = np.flatnonzero(train_ds.is_plain_auto & (tr_pred == train_ds.y_fam))
    # Target train failures: hard non-simp premise-bearing states where family was mispredicted
    fail_fam_idx = np.flatnonzero(train_ds.is_non_simp_prem & (tr_pred != train_ds.y_fam))

    rng = np.random.default_rng(seed)
    d_in = tr["phi_fam"].shape[1]  # 2 * D = 176

    # Build X_new, R for W_fam (margin-pushing residual towards ground-truth family, away from wrong pred)
    X_new_fam = tr["phi_fam"][fail_fam_idx].astype(np.float64)
    logits_fail = tr["fam_logits"][fail_fam_idx].astype(np.float64)
    R_fam = np.zeros_like(logits_fail, dtype=np.float64)
    for row_i, idx in enumerate(fail_fam_idx):
        gt = int(train_ds.y_fam[idx])
        wp = int(tr_pred[idx])
        gap = max(0.5, float(logits_fail[row_i, wp] - logits_fail[row_i, gt]) + 1.2)
        R_fam[row_i, gt] = +gap
        R_fam[row_i, wp] = -0.6 * gap
        if wp != FAM_TO_ID["simp_auto"]:
            R_fam[row_i, FAM_TO_ID["simp_auto"]] = -0.25 * gap

    # Build X_keep_prem and X_new_prem, R_prem for premise-scoring head W_prem ([1, 2D])
    # Protected candidate features from originally-correct easy/auto & correct-R@1 non-simp states
    prem_keep_rows = []
    for idx in keep_idx[:200]:
        c_slots = np.flatnonzero(train_ds.cand_mask[idx])
        if c_slots.size > 0:
            # Top-scoring candidate slot in protected easy state (keep its score low/unchanged)
            top_s = c_slots[int(np.argmax(tr["prem_logits"][idx, c_slots]))]
            prem_keep_rows.append(tr["phi_prem"][idx, top_s])
    X_keep_prem_all = np.stack(prem_keep_rows, axis=0).astype(np.float64) if prem_keep_rows else np.zeros((0, d_in))

    # Hard train premise ranking failures: states where top-1 candidate was NOT a true premise
    prem_new_x, prem_new_r = [], []
    for idx in np.flatnonzero(train_ds.is_non_simp_prem):
        c_slots = np.flatnonzero(train_ds.cand_mask[idx])
        if c_slots.size < 2:
            continue
        sc = tr["prem_logits"][idx, c_slots]
        top_slot = int(c_slots[int(np.argmax(sc))])
        pos_slots = np.flatnonzero(train_ds.y_prem[idx] > 0.5)
        if pos_slots.size == 0 or top_slot in set(pos_slots.tolist()):
            continue
        pos_s = int(pos_slots[0])
        gap = max(0.5, float(tr["prem_logits"][idx, top_slot] - tr["prem_logits"][idx, pos_s]) + 1.0)
        # Push positive premise up and false top-1 negative down
        prem_new_x.append(tr["phi_prem"][idx, pos_s])
        prem_new_r.append([+gap])
        prem_new_x.append(tr["phi_prem"][idx, top_slot])
        prem_new_r.append([-0.7 * gap])
        if len(prem_new_x) >= 600:
            break
    X_new_prem = np.stack(prem_new_x, axis=0).astype(np.float64) if prem_new_x else np.zeros((0, d_in))
    R_prem = np.array(prem_new_r, dtype=np.float64) if prem_new_r else np.zeros((0, 1))

    X_keep_fam_full = tr["phi_fam"][keep_idx].astype(np.float64)
    # Exact low-rank subset strictly < d_in (leave >= 48 null dimensions) to verify exact ~1e-16 nullspace
    m_exact = min(len(keep_idx), max(16, d_in - 48))
    perm_k = rng.permutation(len(keep_idx))[:m_exact]
    X_keep_fam_exact = X_keep_fam_full[perm_k]
    m_exact_p = min(len(X_keep_prem_all), max(16, d_in - 48))
    X_keep_prem_exact = X_keep_prem_all[:m_exact_p]

    w_fam_norm = float(model.fam_head.weight.detach().norm().item())
    w_prem_norm = float(model.prem_head.weight.detach().norm().item())
    max_norm_fam = 0.65 * w_fam_norm
    max_norm_prem = 0.55 * w_prem_norm

    def _eval_edit(d_f: np.ndarray, d_p: np.ndarray | None, xk_f: np.ndarray, info_f: dict, info_p: dict | None):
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
        met["train_fam_keep_leak_full"] = float(f"{keep_leak(X_keep_fam_full, d_f):.3e}")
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

    # 1. Exact null-space regime (m_keep < d_in -> keep_leak ~ 1e-16)
    D_fam_exact, info_f_ex = bpd_nullspace_update(
        X_keep_fam_exact, X_new_fam, R_fam, ridge_rel=0.05, rank=6, max_norm=max_norm_fam
    )
    D_prem_exact, info_p_ex = (
        bpd_nullspace_update(
            X_keep_prem_exact, X_new_prem, R_prem, ridge_rel=0.05, rank=1, max_norm=max_norm_prem
        )
        if len(X_new_prem) > 0
        else (None, None)
    )
    met_exact, model_bpd_exact = _eval_edit(D_fam_exact, D_prem_exact, X_keep_fam_exact, info_f_ex, info_p_ex)

    # 2. Full-set empirical energy protection (keep_energy_frac=0.90 over ALL originally-correct auto states)
    D_fam_energy, info_f_en = bpd_nullspace_update(
        X_keep_fam_full, X_new_fam, R_fam, ridge_rel=0.05, rank=6, keep_energy_frac=0.90, max_norm=max_norm_fam
    )
    D_prem_energy, info_p_en = (
        bpd_nullspace_update(
            X_keep_prem_all, X_new_prem, R_prem, ridge_rel=0.05, rank=1, keep_energy_frac=0.90, max_norm=max_norm_prem
        )
        if len(X_new_prem) > 0
        else (None, None)
    )
    met_energy, model_bpd_energy = _eval_edit(D_fam_energy, D_prem_energy, X_keep_fam_full, info_f_en, info_p_en)

    # 3. Unprotected SVD Edit comparator (ignores X_keep, same ridge/rank/max_norm!)
    D_fam_unprot, info_f_un = unprotected_svd_update(
        X_new_fam, R_fam, ridge_rel=0.05, rank=6, max_norm=max_norm_fam
    )
    D_prem_unprot, info_p_un = (
        unprotected_svd_update(X_new_prem, R_prem, ridge_rel=0.05, rank=1, max_norm=max_norm_prem)
        if len(X_new_prem) > 0
        else (None, None)
    )
    met_unprot, _ = _eval_edit(D_fam_unprot, D_prem_unprot, X_keep_fam_full, info_f_un, info_p_un)

    # 4. Label-Shuffled Null-Space Sham (same X_keep, same X_new, randomly permuted R rows!)
    shuf_f = rng.permutation(len(R_fam))
    D_fam_sham, info_f_sh = bpd_nullspace_update(
        X_keep_fam_full, X_new_fam, R_fam[shuf_f], ridge_rel=0.05, rank=6, keep_energy_frac=0.90, max_norm=max_norm_fam
    )
    if len(X_new_prem) > 0:
        shuf_p = rng.permutation(len(R_prem))
        D_prem_sham, info_p_sh = bpd_nullspace_update(
            X_keep_prem_all, X_new_prem, R_prem[shuf_p], ridge_rel=0.05, rank=1, keep_energy_frac=0.90, max_norm=max_norm_prem
        )
    else:
        D_prem_sham, info_p_sh = None, None
    met_sham, _ = _eval_edit(D_fam_sham, D_prem_sham, X_keep_fam_full, info_f_sh, info_p_sh)

    report = {
        "K": K,
        "d_in": d_in,
        "train_keep_full_n": int(len(keep_idx)),
        "train_keep_exact_n": int(m_exact),
        "train_fail_fam_n": int(len(fail_fam_idx)),
        "train_fail_prem_pairs_n": int(len(X_new_prem)),
        "baseline": base_val_metrics,
        "bpd_nullspace_exact_lowrank": met_exact,
        "bpd_nullspace_energy90": met_energy,
        "unprotected_svd": met_unprot,
        "label_shuffled_nullspace_sham": met_sham,
    }
    return report, model_bpd_exact

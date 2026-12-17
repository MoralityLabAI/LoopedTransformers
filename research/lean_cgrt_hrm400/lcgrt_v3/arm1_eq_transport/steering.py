"""LSA + BPD Mechanistic Diagnostics and Steering Battery for Arm 1 (Equality Transport).

Strict train-only discipline:
  - Every steering direction, fiber contrast vector, X_keep basis, and (X_new, R)
    edit target is extracted EXCLUSIVELY from `train_dev` states/labels.
  - `val_id` is evaluated strictly for collateral damage / retention.
  - `val_ood` (OOD distances 9-12) is evaluated strictly for recovery / gain.
  - Every claimed search closure is registered with `LeanBatchCertifier` for
    independent Lean 4.19.0 axiom-free verification.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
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
from ppt_gym.equality_suite import EqCase
from .lean_cert import LeanBatchCertifier
from .models import (
    LCGRTv3Loop,
    LegacyLoop,
    compute_step_loss,
    evaluate_frames,
    slice_batch,
)
from .search import run_neural_suite_multi_cap


# ---------------------------------------------------------------------------
# 1. LSA & BPD Mechanistic Diagnostics
# ---------------------------------------------------------------------------

def run_lsa_diagnostics(
    loop_model: LCGRTv3Loop,
    legacy_model: LegacyLoop | None,
    train_tensors: dict[str, torch.Tensor],
    val_id_tensors: dict[str, torch.Tensor],
    val_ood_tensors: dict[str, torch.Tensor],
    *,
    max_K: int = 16,
    bpd_K: int = 12,
) -> dict:
    """Run full LSA/BPD mechanistic audit on LCGRT-v3-Loop (+ Legacy-Loop norm comparison)."""
    loop_model.eval()
    adapter_audit = loop_model.adapter.spectral_audit(k=8)

    # 1a. Trajectory contraction across K=1..max_K (zero-init vs noise-init)
    n_probe = min(64, val_ood_tensors["curr_chars"].shape[0])
    probe_b = slice_batch(val_ood_tensors, torch.arange(n_probe))
    with torch.no_grad():
        out_zero = loop_model(probe_b, K=max_K, return_trace=True)
        e_ref = out_zero["prelude_e"]
        g_rng = torch.Generator().manual_seed(20261217)
        noise_init = torch.randn(e_ref.shape, generator=g_rng, dtype=e_ref.dtype)
        # Scale noise_init to match prelude RMS norm for a fair perturbation test
        e_rms = e_ref.norm(dim=-1, keepdim=True).mean()
        noise_init = noise_init * (e_rms / noise_init.norm(dim=-1, keepdim=True).mean().clamp(min=1e-6))
        out_noise = loop_model(probe_b, K=max_K, init_state=noise_init, return_trace=True)

        s_zero = out_zero["loop_states"]
        s_noise = out_noise["loop_states"]
        cos_zn = []
        rel_diff_zn = []
        step_delta = []
        for r in range(max_K):
            a = s_zero[r].float().reshape(-1, loop_model.d_model)
            b = s_noise[r].float().reshape(-1, loop_model.d_model)
            c = F.cosine_similarity(a, b, dim=-1).mean().item()
            rd = ((a - b).norm(dim=-1) / a.norm(dim=-1).clamp(min=1e-6)).mean().item()
            cos_zn.append(round(float(c), 5))
            rel_diff_zn.append(round(float(rd), 5))
            if r == 0:
                step_delta.append(1.0)
            else:
                prev = s_zero[r - 1].float().reshape(-1, loop_model.d_model)
                sd = ((a - prev).norm(dim=-1) / a.norm(dim=-1).clamp(min=1e-6)).mean().item()
                step_delta.append(round(float(sd), 5))

        legacy_norms = None
        if legacy_model is not None:
            legacy_model.eval()
            legacy_norms = [round(x, 4) for x in legacy_model(probe_b, K=max_K, return_trace=True)["loop_norms"]]

    contraction = {
        "max_K": max_K,
        "loop_norms_zero_init": [round(x, 4) for x in out_zero["loop_norms"]],
        "loop_norms_noise_init": [round(x, 4) for x in out_noise["loop_norms"]],
        "cos_zero_vs_noise": cos_zn,
        "rel_diff_zero_vs_noise": rel_diff_zn,
        "step_delta_rel": step_delta,
        "legacy_loop_norms": legacy_norms,
        "contractive_verified": bool(cos_zn[-1] > 0.99 and rel_diff_zn[-1] < rel_diff_zn[0]),
    }

    # 1b. LMT-03 depth_gradient_cosines across K in {1, 2, 4, 6} on train_dev batch
    n_grad = min(96, train_tensors["curr_chars"].shape[0])
    grad_b = slice_batch(train_tensors, torch.arange(n_grad))
    core_params = list(loop_model.core.parameters()) + list(loop_model.adapter.parameters())
    loop_model.train()
    lmt03_loop = depth_gradient_cosines(
        core_params,
        {k: (lambda kk=k: compute_step_loss(loop_model(grad_b, K=kk), grad_b)[0]) for k in (1, 2, 4, 6)},
    )
    loop_model.eval()

    lmt03_legacy = None
    if legacy_model is not None:
        legacy_model.train()
        lmt03_legacy = depth_gradient_cosines(
            list(legacy_model.core.parameters()),
            {k: (lambda kk=k: compute_step_loss(legacy_model(grad_b, K=kk), grad_b)[0]) for k in (1, 2, 4, 6)},
        )
        legacy_model.eval()

    # 1c. BPD pass-indexed component audit on core.attn.o and core.mlp.w3 across bpd_K loops
    acts_o: list[torch.Tensor] = []
    acts_w3: list[torch.Tensor] = []

    def _hook_o(_mod, inp):
        acts_o.append(inp[0].detach().cpu())

    def _hook_w3(_mod, inp):
        acts_w3.append(inp[0].detach().cpu())

    h1 = loop_model.core.attn.o.register_forward_pre_hook(_hook_o)
    h2 = loop_model.core.mlp.w3.register_forward_pre_hook(_hook_w3)
    try:
        with torch.no_grad():
            loop_model(probe_b, K=bpd_K)
    finally:
        h1.remove()
        h2.remove()

    bpd_audit = {
        "core_attn_o": bpd_pass_component_audit(acts_o, loop_model.core.attn.o.weight, top_r=16),
        "core_mlp_w3": bpd_pass_component_audit(acts_w3, loop_model.core.mlp.w3.weight, top_r=16),
    }

    return {
        "adapter_spectral": adapter_audit,
        "trajectory_contraction": contraction,
        "lmt03_depth_grad_cosines_loop": lmt03_loop,
        "lmt03_depth_grad_cosines_legacy": lmt03_legacy,
        "bpd_pass_component_audit": bpd_audit,
    }


# ---------------------------------------------------------------------------
# 2. Steering Intervention 1: Pre-Adapter Radial Dial (Huginn Probe 3)
# ---------------------------------------------------------------------------

def run_radial_dial_steering(
    model: LCGRTv3Loop,
    val_id_cases: list[EqCase],
    val_ood_cases: list[EqCase],
    val_id_tensors: dict[str, torch.Tensor],
    val_ood_tensors: dict[str, torch.Tensor],
    certifier: LeanBatchCertifier,
    *,
    eval_K: int = 8,
    scales: tuple[float, ...] = (0.75, 1.0, 1.25, 1.5),
    caps: tuple[int, ...] = (32, 64),
) -> tuple[dict, dict]:
    """Sweep pre-adapter radial_scale on val_id (collateral) and val_ood (OOD dist 9-12)."""
    results = {}
    raw_records = {}
    for rs in scales:
        tag = f"rs_{rs:.2f}"
        id_off = evaluate_frames(model, val_id_tensors, K=eval_K, radial_scale=rs)
        ood_off = evaluate_frames(model, val_ood_tensors, K=eval_K, radial_scale=rs)
        id_rec = run_neural_suite_multi_cap(
            model, val_id_cases, caps, certifier=certifier, K=eval_K, radial_scale=rs
        )
        ood_rec = run_neural_suite_multi_cap(
            model, val_ood_cases, caps, certifier=certifier, K=eval_K, radial_scale=rs
        )
        results[tag] = {
            "radial_scale": rs,
            "eval_K": eval_K,
            "val_id_offline": {k: v for k, v in id_off.items() if k != "per_item_correct"},
            "val_ood_offline": {k: v for k, v in ood_off.items() if k != "per_item_correct"},
        }
        raw_records[tag] = {"val_id": id_rec, "val_ood": ood_rec}
    return results, raw_records


# ---------------------------------------------------------------------------
# 3. Steering Intervention 2: LSA Sphere-Preserving Dark-Fiber vs Observable
# ---------------------------------------------------------------------------

def _collateral_and_recovery(base_correct: list[bool], new_correct: list[bool]) -> dict:
    assert len(base_correct) == len(new_correct)
    n_base_ok = sum(base_correct)
    n_base_bad = len(base_correct) - n_base_ok
    corrupted = sum(1 for b, n in zip(base_correct, new_correct) if b and not n)
    recovered = sum(1 for b, n in zip(base_correct, new_correct) if (not b) and n)
    return {
        "base_correct": n_base_ok,
        "new_correct": sum(new_correct),
        "net_delta": sum(new_correct) - n_base_ok,
        "corrupted_count": corrupted,
        "collateral_corruption_rate": round(corrupted / max(1, n_base_ok), 4),
        "recovered_count": recovered,
        "recovery_rate_of_errors": round(recovered / max(1, n_base_bad), 4),
    }


@torch.no_grad()
def run_lsa_fiber_steering(
    model: LCGRTv3Loop,
    train_tensors: dict[str, torch.Tensor],
    val_id_cases: list[EqCase],
    val_ood_cases: list[EqCase],
    val_id_tensors: dict[str, torch.Tensor],
    val_ood_tensors: dict[str, torch.Tensor],
    certifier: LeanBatchCertifier,
    *,
    eval_K: int = 8,
    patch_loop: int = 4,
    chord_fracs: tuple[float, ...] = (0.15, 0.25),
    caps: tuple[int, ...] = (32, 64),
    seed: int = 17,
) -> tuple[dict, dict]:
    """Train-only contrast vector decomposed into im(P_head) vs ker(P_head) + dose-matched shams."""
    model.eval()

    # Step 1: Extract contrast vector STRICTLY from train_dev states at loop `patch_loop`
    N_tr = train_tensors["curr_chars"].shape[0]
    s_all_list = []
    ok_all_list = []
    for start in range(0, N_tr, 128):
        b = slice_batch(train_tensors, torch.arange(start, min(N_tr, start + 128)))
        out = model(b, K=eval_K, return_trace=True)
        s_all_list.append(out["loop_states"][patch_loop - 1])  # [B, 23, D]
        pred = out["move_logits"].argmax(dim=-1)
        ok = b["opt_mask"][torch.arange(len(pred)), pred]
        ok_all_list.append(ok)
    s_tr = torch.cat(s_all_list, dim=0)  # [N_tr, 23, D]
    ok_tr = torch.cat(ok_all_list, dim=0)
    rem_tr = train_tensors["rem_dist"]

    # Deep-optimal (rem_dist >= 5 and correct) vs shallow/stalled (rem_dist <= 2 OR deep error)
    pos_mask = (rem_tr >= 5.0) & ok_tr
    neg_mask = (rem_tr <= 2.0) | ((rem_tr >= 5.0) & (~ok_tr))
    if pos_mask.sum() < 10 or neg_mask.sum() < 10:
        pos_mask = rem_tr >= 5.0
        neg_mask = rem_tr <= 2.0
    delta_dir = (s_tr[pos_mask].mean(dim=0) - s_tr[neg_mask].mean(dim=0)).detach()  # [23, D]

    head_w = model.head_readout_matrix().detach()  # [17, D]
    obs_dir, dark_dir = split_head_fiber(delta_dir, head_w)

    e_tot = float((delta_dir ** 2).sum().item())
    e_obs = float((obs_dir ** 2).sum().item())
    e_dark = float((dark_dir ** 2).sum().item())
    ortho_err = float(abs((obs_dir * dark_dir).sum().item()) / max(1e-12, e_tot))
    _, s_hw, _ = torch.linalg.svd(head_w.float(), full_matrices=False)
    head_rank = int((s_hw > 1e-6 * float(s_hw[0].item())).sum().item())

    # Baseline (unpatched)
    base_id = evaluate_frames(model, val_id_tensors, K=eval_K)
    base_ood = evaluate_frames(model, val_ood_tensors, K=eval_K)

    summary_meta = {
        "eval_K": eval_K,
        "patch_loop": patch_loop,
        "train_pos_count": int(pos_mask.sum().item()),
        "train_neg_count": int(neg_mask.sum().item()),
        "d_model": model.d_model,
        "head_readout_rank": head_rank,
        "dark_fiber_dim": model.d_model - head_rank,
        "obs_energy_frac": round(e_obs / max(1e-12, e_tot), 4),
        "dark_energy_frac": round(e_dark / max(1e-12, e_tot), 4),
        "obs_dark_orthogonality_err": ortho_err,
        "baseline_val_id_acc": base_id["move_top1_acc"],
        "baseline_val_ood_acc": base_ood["move_top1_acc"],
    }

    conditions = {}
    raw_records = {}

    for c in chord_fracs:
        specs = [
            ("full_contrast", "sphere", delta_dir),
            ("dark_fiber", "sphere", dark_dir),
            ("observable", "sphere", obs_dir),
            ("matched_tangent_sham", "sham_full", None),
            ("dark_tangent_sham", "sham_dark", None),
            ("pure_radial_control", "radial", None),
            ("sign_flipped_sham", "sphere", -delta_dir),
        ]
        for cname, kind, vec in specs:
            key = f"c{int(round(c * 100)):02d}_{cname}"
            rad_errs: list[float] = []
            chords: list[float] = []

            def _make_patch(seed_offset: int, _kind=kind, _vec=vec, _c=c):
                rng = torch.Generator().manual_seed(seed * 10007 + int(round(_c * 1000)) + seed_offset)

                def _patch(r: int, s: torch.Tensor) -> torch.Tensor:
                    if r != patch_loop:
                        return s
                    if _kind == "sphere":
                        patched, info = sphere_preserving_patch(s, _vec[None, :, :], _c)
                        rad_errs.append(info["radius_rel_err"])
                        chords.append(info["mean_chord_frac"])
                        return patched
                    if _kind == "sham_full":
                        patched, info = matched_tangent_sham(s, _c, rng=rng)
                        rad_errs.append(info["radius_rel_err"])
                        chords.append(info["mean_chord_frac"])
                        return patched
                    if _kind == "sham_dark":
                        patched, info = matched_tangent_sham(s, _c, rng=rng, head_weight=head_w, dark_only=True)
                        rad_errs.append(info["radius_rel_err"])
                        chords.append(info["mean_chord_frac"])
                        return patched
                    if _kind == "radial":
                        patched = pure_radial_control(s, _c)
                        rel_rad = float(((patched.norm(dim=-1) - s.norm(dim=-1)).abs() / s.norm(dim=-1).clamp(min=1e-8)).mean().item())
                        rad_errs.append(rel_rad)
                        chords.append(rel_rad)
                        return patched
                    raise ValueError(_kind)

                return _patch

            id_off = evaluate_frames(model, val_id_tensors, K=eval_K, patch_fn=_make_patch(1))
            ood_off = evaluate_frames(model, val_ood_tensors, K=eval_K, patch_fn=_make_patch(2))

            id_rec = run_neural_suite_multi_cap(
                model, val_id_cases, caps, certifier=certifier, K=eval_K, patch_fn=_make_patch(3)
            )
            ood_rec = run_neural_suite_multi_cap(
                model, val_ood_cases, caps, certifier=certifier, K=eval_K, patch_fn=_make_patch(4)
            )

            conditions[key] = {
                "condition": cname,
                "chord_frac": c,
                "max_radius_rel_err": max(rad_errs) if rad_errs else 0.0,
                "mean_chord_frac": round(sum(chords) / max(1, len(chords)), 5),
                "val_id_offline": {k: v for k, v in id_off.items() if k != "per_item_correct"},
                "val_ood_offline": {k: v for k, v in ood_off.items() if k != "per_item_correct"},
                "val_id_collateral": _collateral_and_recovery(base_id["per_item_correct"], id_off["per_item_correct"]),
                "val_ood_recovery": _collateral_and_recovery(base_ood["per_item_correct"], ood_off["per_item_correct"]),
            }
            raw_records[key] = {"val_id": id_rec, "val_ood": ood_rec}

    return {"meta": summary_meta, "conditions": conditions}, raw_records


# ---------------------------------------------------------------------------
# 4. Steering Intervention 3: BPD Null-Space Protected Steering
# ---------------------------------------------------------------------------

@torch.no_grad()
def _collect_move_margin_matrices(
    model: LCGRTv3Loop,
    train_tensors: dict[str, torch.Tensor],
    *,
    eval_K: int = 8,
    seed: int = 17,
) -> dict:
    """Build train-only X_keep (solved dist 3-6) and (X_new, R) (hard dist 7 / train errors)."""
    model.eval()
    N = train_tensors["curr_chars"].shape[0]
    w = model.readout.move_out.weight.detach().double().cpu().numpy().reshape(-1)  # [128]

    keep_rows: list[np.ndarray] = []
    new_rows: list[np.ndarray] = []
    new_resids: list[float] = []
    sham_rows: list[np.ndarray] = []
    sham_resids: list[float] = []

    rng = np.random.default_rng(seed + 777)

    for start in range(0, N, 128):
        b = slice_batch(train_tensors, torch.arange(start, min(N, start + 128)))
        out = model(b, K=eval_K, return_move_feats=True)
        logits = out["move_logits"].cpu().numpy()  # [B, M]
        feats = out["move_feats"].double().cpu().numpy()  # [B, M, 128]
        cand_mask = b["cand_mask"].cpu().numpy()
        opt_mask = (b["opt_mask"] & b["cand_mask"]).cpu().numpy()
        rem = b["rem_dist"].cpu().numpy()

        for i in range(logits.shape[0]):
            valid_idx = np.where(cand_mask[i])[0]
            opt_idx = np.where(opt_mask[i])[0]
            nonopt_idx = np.where(cand_mask[i] & (~opt_mask[i]))[0]
            if len(opt_idx) == 0 or len(nonopt_idx) == 0:
                continue

            pred = int(valid_idx[np.argmax(logits[i, valid_idx])])
            is_correct = bool(opt_mask[i, pred])
            best_opt = int(opt_idx[np.argmax(logits[i, opt_idx])])
            best_nonopt = int(nonopt_idx[np.argmax(logits[i, nonopt_idx])])

            # X_keep: already-solved ID train states (dist 3-6)
            if is_correct and (3.0 <= rem[i] <= 6.0):
                margin_vec = feats[i, pred] - feats[i, best_nonopt]
                keep_rows.append(margin_vec)

            # X_new, R: hard/deep train states (dist 7 OR train-only errors)
            if (rem[i] >= 7.0) or (not is_correct):
                x_row = feats[i, best_opt] - feats[i, best_nonopt]
                curr_margin = float(np.dot(w, x_row))
                target_margin = 2.5
                resid = max(0.5, target_margin - curr_margin)
                new_rows.append(x_row)
                new_resids.append(resid)

                # Label-shuffled sham: swap a random non-optimal move as fake target vs optimal
                fake_opt = int(rng.choice(nonopt_idx))
                other_pool = [j for j in valid_idx if j != fake_opt]
                fake_neg = int(rng.choice(other_pool))
                sham_rows.append(feats[i, fake_opt] - feats[i, fake_neg])
                sham_resids.append(resid)

    X_keep_full = np.stack(keep_rows, axis=0) if keep_rows else np.zeros((0, len(w)), dtype=np.float64)
    X_new = np.stack(new_rows, axis=0) if new_rows else np.zeros((0, len(w)), dtype=np.float64)
    R = np.asarray(new_resids, dtype=np.float64)[:, None]
    X_sham = np.stack(sham_rows, axis=0) if sham_rows else np.zeros((0, len(w)), dtype=np.float64)
    R_sham = np.asarray(sham_resids, dtype=np.float64)[:, None]

    # Deterministic subset of 88 < 128 solved ID train states for exact float64 nullspace (leak ~ 1e-16)
    d_in = len(w)
    n_exact = min(len(X_keep_full), d_in - 40)
    if len(X_keep_full) > n_exact > 0:
        idx_exact = np.linspace(0, len(X_keep_full) - 1, n_exact, dtype=int)
        X_keep_exact = X_keep_full[idx_exact]
    else:
        X_keep_exact = X_keep_full.copy()

    return {
        "X_keep_full": X_keep_full,
        "X_keep_exact": X_keep_exact,
        "X_new": X_new,
        "R": R,
        "X_sham": X_sham,
        "R_sham": R_sham,
        "base_w_norm": float(np.linalg.norm(w)),
    }


@torch.no_grad()
def run_bpd_nullspace_steering(
    model: LCGRTv3Loop,
    train_tensors: dict[str, torch.Tensor],
    val_id_cases: list[EqCase],
    val_ood_cases: list[EqCase],
    val_id_tensors: dict[str, torch.Tensor],
    val_ood_tensors: dict[str, torch.Tensor],
    certifier: LeanBatchCertifier,
    *,
    eval_K: int = 8,
    ridge_rel: float = 1e-2,
    caps: tuple[int, ...] = (32, 64),
    seed: int = 17,
) -> tuple[dict, dict]:
    """Compare BPD Null-Space Edit vs Unprotected SVD Edit vs Label-Shuffled Null-Space Sham."""
    model.eval()
    mats = _collect_move_margin_matrices(model, train_tensors, eval_K=eval_K, seed=seed)
    Xk_full = mats["X_keep_full"]
    Xk_exact = mats["X_keep_exact"]
    Xn = mats["X_new"]
    R = mats["R"]
    X_sham = mats["X_sham"]
    R_sham = mats["R_sham"]
    base_w_norm = mats["base_w_norm"]

    # Baseline (un-edited)
    base_id = evaluate_frames(model, val_id_tensors, K=eval_K)
    base_ood = evaluate_frames(model, val_ood_tensors, K=eval_K)

    # Cap edit Frobenius norm cleanly relative to readout weight norm to keep edits realistic
    max_edit_norm = max(0.5, 0.75 * base_w_norm)

    # 1. BPD Null-Space (exact rank-deficient X_keep_exact -> float64 leak ~ 1e-16)
    D_bpd_exact, info_bpd_exact = bpd_nullspace_update(
        Xk_exact, Xn, R, ridge_rel=ridge_rel, max_norm=max_edit_norm
    )
    # 2. BPD Null-Space (full solved ID set, protecting 95% spectral energy)
    D_bpd_full, info_bpd_full = bpd_nullspace_update(
        Xk_full, Xn, R, ridge_rel=ridge_rel, keep_energy_frac=0.95, max_norm=max_edit_norm
    )
    # 3. Unprotected SVD (raw, ignoring X_keep)
    D_unp_raw, info_unp_raw = unprotected_svd_update(Xn, R, ridge_rel=ridge_rel)
    # 4. Unprotected SVD (strictly norm-matched to BPD full edit Frobenius norm)
    D_unp_matched, info_unp_matched = unprotected_svd_update(
        Xn, R, ridge_rel=ridge_rel, max_norm=info_bpd_full["edit_frob"]
    )
    # 5. Label-Shuffled Null-Space Sham (same X_keep nullspace & norm as BPD full, shuffled labels)
    D_sham, info_sham = bpd_nullspace_update(
        Xk_full, X_sham, R_sham, ridge_rel=ridge_rel, keep_energy_frac=0.95, max_norm=info_bpd_full["edit_frob"]
    )

    edits = [
        ("bpd_nullspace_exact", D_bpd_exact, info_bpd_exact),
        ("bpd_nullspace_full95", D_bpd_full, info_bpd_full),
        ("unprotected_svd_raw", D_unp_raw, info_unp_raw),
        ("unprotected_svd_matched", D_unp_matched, info_unp_matched),
        ("label_shuffled_nullspace_sham", D_sham, info_sham),
    ]

    orig_w = model.readout.move_out.weight.detach().clone()
    results = {}
    raw_records = {}

    try:
        for name, D, info in edits:
            delta_t = torch.from_numpy(D.T).to(device=orig_w.device, dtype=orig_w.dtype)
            model.readout.move_out.weight.data.copy_(orig_w + delta_t)

            id_off = evaluate_frames(model, val_id_tensors, K=eval_K)
            ood_off = evaluate_frames(model, val_ood_tensors, K=eval_K)

            id_rec = run_neural_suite_multi_cap(
                model, val_id_cases, caps, certifier=certifier, K=eval_K
            )
            ood_rec = run_neural_suite_multi_cap(
                model, val_ood_cases, caps, certifier=certifier, K=eval_K
            )

            results[name] = {
                "edit_frob": round(float(np.linalg.norm(D)), 5),
                "raw_frob": round(float(info.get("raw_frob", np.linalg.norm(D))), 5),
                "keep_rank": info.get("keep_rank"),
                "null_dim": info.get("null_dim"),
                "keep_leak_exact_subset": float(keep_leak(Xk_exact, D)),
                "keep_leak_full_id": float(keep_leak(Xk_full, D)),
                "target_resid_rel": round(float(info["target_resid_rel"]), 4) if "target_resid_rel" in info else None,
                "val_id_offline": {k: v for k, v in id_off.items() if k != "per_item_correct"},
                "val_ood_offline": {k: v for k, v in ood_off.items() if k != "per_item_correct"},
                "val_id_collateral": _collateral_and_recovery(base_id["per_item_correct"], id_off["per_item_correct"]),
                "val_ood_recovery": _collateral_and_recovery(base_ood["per_item_correct"], ood_off["per_item_correct"]),
            }
            raw_records[name] = {"val_id": id_rec, "val_ood": ood_rec}
    finally:
        model.readout.move_out.weight.data.copy_(orig_w)

    meta = {
        "eval_K": eval_K,
        "ridge_rel": ridge_rel,
        "target_layer": "readout.move_out (Linear 128->1)",
        "base_weight_frob": round(base_w_norm, 5),
        "n_keep_full_train_id": int(Xk_full.shape[0]),
        "n_keep_exact_subset": int(Xk_exact.shape[0]),
        "n_new_train_hard": int(Xn.shape[0]),
        "baseline_val_id_acc": base_id["move_top1_acc"],
        "baseline_val_ood_acc": base_ood["move_top1_acc"],
    }
    return {"meta": meta, "edits": results}, raw_records

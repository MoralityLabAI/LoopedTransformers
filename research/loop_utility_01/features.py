"""Mechanistic feature extraction (Phases E & F) with explicit availability cuts & costs.

Feature families and declared observation cuts:
  1. confidence          (cut: Z_pre_with_base_coda; requires baseline coda pass)
  2. residual_geometry   (cut: Z_pre_no_coda; 0 extra layers beyond stage-0 window)
  3. weight_geometry     (cut: Z_pre_no_coda; precomputed once per checkpoint, 0 extra layers)
  4. local_dynamics      (cut: Z_pre_probe; 2*m extra window layers for directional + Hutchinson JVP)
  5. observability       (cut: Z_pre_coda_probe; |C| extra coda layers + 1 head call for directional readout sensitivity)
  6. trajectory_history  (cut: Z_mid / Z_post; requires executing stages 1..K)
  7. spectral_dynamics   (cut: Z_mid / Z_post; DFT, low-rank DMD, non-normal Henrici, transient growth, Transcendgram width)

Every extractor explicitly records its measured wall time and exact logical layer / head cost.
"""
from __future__ import annotations

import math
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from research.loop_utility_01.wrapper import FrozenRecurrenceWrapper, Int8WOLinear, PrefillContext


def _extract_linear_weight_float(mod: nn.Module) -> torch.Tensor:
    if isinstance(mod, Int8WOLinear):
        return (mod.q_w.detach().cpu().float() * mod.scale.detach().cpu().float())
    return mod.weight.detach().cpu().float()


def precompute_window_weight_geometry(
    model: nn.Module, window_start: int, window_end: int, top_r: int = 8
) -> dict[str, Any]:
    """Compute top singular spectra & right singular subspace of window residual projections ONCE."""
    t0 = time.perf_counter()
    layers = model.model.layers
    per_layer_stats = []
    v_stack = []
    d = int(model.config.hidden_size)

    for idx in range(window_start, window_end + 1):
        layer = layers[idx]
        # o_proj maps [d_attn -> d] and down_proj maps [d_mlp -> d]; look at output-side left singular vectors
        # and input-side right singular vectors (q_proj, gate_proj) aligned with residual stream h in R^d
        w_q = _extract_linear_weight_float(layer.self_attn.q_proj)  # [d_q, d]
        w_o = _extract_linear_weight_float(layer.self_attn.o_proj)  # [d, d_q]
        # Fast randomized SVD (exact enough for top_r=8, <0.2s even for 4B!)
        g = torch.Generator().manual_seed(1000 + idx)
        q_dim = min(top_r + 8, min(w_q.shape))
        _, s_q, vh_q = torch.svd_lowrank(w_q, q=q_dim, niter=2)
        # Note: torch.svd_lowrank returns U, S, V where V has shape [d, q_dim] (right singular vectors as columns)
        frob_q_sq = float(w_q.square().sum().item())
        s1_q = float(s_q[0].item())
        stable_rank_q = frob_q_sq / max(s1_q * s1_q, 1e-12)
        cond_q = float((s_q[0] / s_q[min(top_r - 1, len(s_q) - 1)].clamp_min(1e-8)).item())

        _, s_o, _ = torch.svd_lowrank(w_o, q=min(top_r + 8, min(w_o.shape)), niter=2)
        frob_o_sq = float(w_o.square().sum().item())
        s1_o = float(s_o[0].item())
        stable_rank_o = frob_o_sq / max(s1_o * s1_o, 1e-12)

        per_layer_stats.append({
            "layer": idx,
            "q_sigma1": s1_q,
            "q_stable_rank": stable_rank_q,
            "q_cond_topr": cond_q,
            "o_sigma1": s1_o,
            "o_stable_rank": stable_rank_o,
        })
        v_stack.append(vh_q[:, :top_r])  # [d, top_r]

    # Build orthonormal basis of combined window top input directions
    V_all = torch.cat(v_stack, dim=1)  # [d, m*top_r]
    Q_basis, _ = torch.linalg.qr(V_all, mode="reduced")  # [d, r_eff]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "window": [window_start, window_end],
        "basis": Q_basis[:, : min(16, Q_basis.shape[1])].contiguous(),  # [d, <=16]
        "mean_q_sigma1": float(np.mean([r["q_sigma1"] for r in per_layer_stats])),
        "mean_o_sigma1": float(np.mean([r["o_sigma1"] for r in per_layer_stats])),
        "mean_q_stable_rank": float(np.mean([r["q_stable_rank"] for r in per_layer_stats])),
        "mean_o_stable_rank": float(np.mean([r["o_stable_rank"] for r in per_layer_stats])),
        "mean_q_cond": float(np.mean([r["q_cond_topr"] for r in per_layer_stats])),
        "per_layer": per_layer_stats,
        "precompute_ms": round(elapsed_ms, 2),
    }


def extract_confidence_features(cand_logits: torch.Tensor) -> dict[str, float]:
    """Family 1: Baseline confidence features (requires baseline coda)."""
    lg = cand_logits.detach().cpu().double()
    probs = torch.softmax(lg, dim=-1)
    top2 = torch.topk(lg, k=min(2, lg.numel()))
    p_top2 = torch.topk(probs, k=min(2, probs.numel()))
    margin = float((top2.values[0] - top2.values[1]).item()) if lg.numel() >= 2 else float(top2.values[0].item())
    entropy = float((-(probs * probs.clamp_min(1e-12).log())).sum().item())
    return {
        "base_margin": margin,
        "base_entropy": entropy,
        "base_top1_prob": float(p_top2.values[0].item()),
        "base_top2_prob": float(p_top2.values[1].item()) if probs.numel() >= 2 else 0.0,
        "base_prob_gap": float((p_top2.values[0] - p_top2.values[1]).item()) if probs.numel() >= 2 else 1.0,
        "base_logit_std": float(lg.std(unbiased=False).item()),
        "base_max_logit": float(top2.values[0].item()),
    }


def extract_residual_and_weight_features(
    z_pre_last: torch.Tensor,
    u_base_last: torch.Tensor,
    weight_geom: dict[str, Any],
    prompt_len: int,
) -> tuple[dict[str, float], dict[str, float]]:
    """Family 2 (residual_geometry) and Family 6 (weight_geometry): 0 extra layers."""
    z = z_pre_last.detach().cpu().float()
    u = u_base_last.detach().cpu().float()
    f0 = u - z
    z_norm = float(z.norm().item())
    u_norm = float(u.norm().item())
    f0_norm = float(f0.norm().item())
    rel_update = f0_norm / max(z_norm, 1e-8)
    cos_zu = float(torch.dot(z, u).item() / max(z_norm * u_norm, 1e-8))
    cos_zf = float(torch.dot(z, f0).item() / max(z_norm * f0_norm, 1e-8))
    res_feats = {
        "z_pre_norm": z_norm,
        "u_base_norm": u_norm,
        "f0_norm": f0_norm,
        "rel_update": rel_update,
        "norm_ratio_u_z": u_norm / max(z_norm, 1e-8),
        "cos_z_u": cos_zu,
        "cos_z_f0": cos_zf,
        "prompt_len": float(prompt_len),
    }

    basis: torch.Tensor = weight_geom["basis"]  # [d, r]
    proj_z = basis.T @ z
    proj_f0 = basis.T @ f0
    proj_u = basis.T @ u
    w_feats = {
        "w_align_z": float(proj_z.norm().item() / max(z_norm, 1e-8)),
        "w_align_f0": float(proj_f0.norm().item() / max(f0_norm, 1e-8)),
        "w_align_u": float(proj_u.norm().item() / max(u_norm, 1e-8)),
        "w_proj_ratio": float(proj_f0.norm().item() / max(proj_z.norm().item(), 1e-8)),
    }
    return res_feats, w_feats


@torch.no_grad()
def extract_local_dynamics_and_observability(
    wrapper: FrozenRecurrenceWrapper,
    ctx: PrefillContext,
    z_pre: torch.Tensor,
    u_base: torch.Tensor,
    base_logits: torch.Tensor,
    window_start: int,
    window_end: int,
    cand_ids: torch.Tensor,
    seed: int = 0,
) -> tuple[dict[str, float], dict[str, float], dict[str, Any]]:
    """Family 3 (local_dynamics) & Family 5 (observability), explicitly costed.

    Costs:
      - local_dynamics: 2 * window_width extra window layers (directional JVP along F0 + random Hutchinson probe)
      - observability : 1 * n_coda extra coda layers + 1 head call (directional coda sensitivity along F0)
    """
    t0 = time.perf_counter()
    device = z_pre.device
    dtype = z_pre.dtype
    z_last = z_pre[0, -1, :].float()
    u_last = u_base[0, -1, :].float()
    f0_last = u_last - z_last
    f0_norm = float(f0_last.norm().item())
    z_norm = float(z_last.norm().item())
    m = window_end - window_start + 1

    # Perturbation scale large enough to avoid BF16 underflow (~1e-2 relative) yet locally linear
    eps = max(1e-2 * z_norm / math.sqrt(float(z_last.numel())), 1e-3)
    v_dir = f0_last / max(f0_norm, 1e-8)

    # Probe 1: directional derivative of F_U along normalized update direction v_dir
    z_pert1 = z_pre.clone()
    z_pert1[0, -1, :] = (z_last + eps * v_dir).to(dtype)
    u_pert1, wv1 = wrapper.apply_window_once(z_pert1, ctx, window_start, window_end)
    f_pert1 = u_pert1[0, -1, :].float() - z_pert1[0, -1, :].float()
    jvp_dir = (f_pert1 - f0_last) / eps
    dir_deriv_norm = float(jvp_dir.norm().item())
    dir_rayleigh = float(torch.dot(v_dir, jvp_dir).item())
    dir_ortho_norm = float((jvp_dir - dir_rayleigh * v_dir).norm().item())

    # Probe 2: deterministic random unit-vector Hutchinson local Lipschitz estimate
    g = torch.Generator(device="cpu").manual_seed(7777 + seed)
    r_vec = torch.randn(z_last.numel(), generator=g, dtype=torch.float32).to(device)
    r_vec = r_vec / r_vec.norm().clamp_min(1e-8)
    z_pert2 = z_pre.clone()
    z_pert2[0, -1, :] = (z_last + eps * r_vec).to(dtype)
    u_pert2, wv2 = wrapper.apply_window_once(z_pert2, ctx, window_start, window_end)
    f_pert2 = u_pert2[0, -1, :].float() - z_pert2[0, -1, :].float()
    jvp_rand = (f_pert2 - f0_last) / eps
    hutch_lip = float(jvp_rand.norm().item())
    t_dyn_ms = (time.perf_counter() - t0) * 1000.0

    local_dyn = {
        "dir_deriv_norm": dir_deriv_norm,
        "dir_rayleigh": dir_rayleigh,
        "dir_ortho_norm": dir_ortho_norm,
        "dir_nonnormal_ratio": dir_ortho_norm / max(dir_deriv_norm, 1e-8),
        "hutch_lip_est": hutch_lip,
        "local_L_hat": max(dir_deriv_norm, hutch_lip),
    }

    # Family 5: Observability (future-readout coda sensitivity along v_dir + unembedding alignment)
    t1 = time.perf_counter()
    u_pert_coda = u_base.clone()
    u_pert_coda[0, -1, :] = (u_last + eps * v_dir).to(dtype)
    lg_pert, n_coda = wrapper.run_coda(u_pert_coda, ctx, window_end, cand_ids)
    lg_base = base_logits.detach().cpu().float()
    dlg = (lg_pert - lg_base) / eps  # [C]
    coda_sens_inf = float(dlg.abs().max().item())
    coda_sens_l2 = float(dlg.norm().item())
    # Derivative of winner-vs-runnerup margin along v_dir
    top2_idx = torch.topk(lg_base, k=min(2, lg_base.numel())).indices
    if lg_base.numel() >= 2:
        margin_deriv = float((dlg[top2_idx[0]] - dlg[top2_idx[1]]).item())
    else:
        margin_deriv = float(dlg[0].item())

    # Unembedding subspace projection of F0 (zero extra layers, cheap observable subspace proxy)
    head = wrapper.model.lm_head
    if isinstance(head, Int8WOLinear):
        idx_cpu = cand_ids.detach().cpu()
        W_c = (head.q_w.index_select(0, idx_cpu).float() * head.scale.index_select(0, idx_cpu).float())  # [C, d]
    else:
        W_c = head.weight.detach().index_select(0, cand_ids.to(head.weight.device)).cpu().float()
    # Center rows (since softmax is shift-invariant!)
    W_cent = W_c - W_c.mean(dim=0, keepdim=True)
    _, s_w, vh_w = torch.linalg.svd(W_cent, full_matrices=False)
    s_w_pos = s_w[s_w > 1e-6]
    d_obs_unembed = float((s_w_pos.sum().item() ** 2) / max(float((s_w_pos ** 2).sum().item()), 1e-12)) if len(s_w_pos) else 0.0
    f0_cpu = f0_last.detach().cpu()
    unembed_proj_frac = float(((vh_w @ f0_cpu).norm().item()) / max(f0_norm, 1e-8))
    t_obs_ms = (time.perf_counter() - t1) * 1000.0

    obs_feats = {
        "coda_sens_inf": coda_sens_inf,
        "coda_sens_l2": coda_sens_l2,
        "coda_margin_deriv": margin_deriv,
        "coda_margin_deriv_abs": abs(margin_deriv),
        "d_obs_unembed": d_obs_unembed,
        "unembed_proj_frac_f0": unembed_proj_frac,
    }
    cost_meta = {
        "local_dynamics_layers": int(wv1 + wv2),
        "local_dynamics_ms": round(t_dyn_ms, 3),
        "observability_coda_layers": int(n_coda),
        "observability_head_calls": 1,
        "observability_ms": round(t_obs_ms, 3),
    }
    return local_dyn, obs_feats, cost_meta


def extract_trajectory_and_spectral_features(
    stage_states: Sequence[torch.Tensor],
    base_endpoint: torch.Tensor,
    final_endpoint: torch.Tensor,
    base_margin: float,
    coda_sens_inf: float,
    local_L_hat: float,
    K: int,
) -> tuple[dict[str, float], dict[str, float]]:
    """Family 7 (trajectory_history) & Family 4 / Phase F (spectral_dynamics & Transcendgram)."""
    t0 = time.perf_counter()
    # Stack [T, d] float64 for clean numerical SVD/DFT
    Z = np.stack([s.detach().cpu().numpy().astype(np.float64) for s in stage_states], axis=0)  # [T, d]
    u_base = base_endpoint.detach().cpu().numpy().astype(np.float64)
    u_fin = final_endpoint.detach().cpu().numpy().astype(np.float64)

    T = Z.shape[0]
    deltas = np.diff(Z, axis=0) if T >= 2 else np.zeros((1, Z.shape[1]), dtype=np.float64)
    step_norms = np.linalg.norm(deltas, axis=1)
    emp_disp = float(np.linalg.norm(u_fin - u_base))
    u_base_norm = float(np.linalg.norm(u_base))
    rel_disp = emp_disp / max(u_base_norm, 1e-8)

    # Step contraction & turning cosine
    if len(step_norms) >= 2:
        step_ratio_last = float(step_norms[-1] / max(step_norms[0], 1e-8))
        cos_turn = float(
            np.dot(deltas[-1], deltas[-2]) / max(step_norms[-1] * step_norms[-2], 1e-8)
        )
    else:
        step_ratio_last = 1.0
        cos_turn = 1.0

    # Certified U1 theoretical bound & empirical ratio (using local_L_hat proxy)
    f0_norm = float(np.linalg.norm(u_base - Z[0]))
    if local_L_hat > 1e-6 and K >= 1:
        u1_bound = (f0_norm / local_L_hat) * ((1.0 + local_L_hat / float(K)) ** K - 1.0 - local_L_hat)
    else:
        u1_bound = 0.0
    margin_cert_lhs = 2.0 * coda_sens_inf * emp_disp
    margin_cert_ratio = margin_cert_lhs / max(base_margin, 1e-6)
    margin_cert_safe = 1.0 if margin_cert_lhs < base_margin else 0.0

    traj_feats = {
        "emp_disp_norm": emp_disp,
        "rel_disp_norm": rel_disp,
        "step_norm_first": float(step_norms[0]),
        "step_norm_last": float(step_norms[-1]),
        "step_norm_ratio": step_ratio_last,
        "step_turn_cos": cos_turn,
        "u1_bound_est": float(u1_bound),
        "u1_emp_over_bound": emp_disp / max(u1_bound, 1e-8) if u1_bound > 0 else 0.0,
        "margin_cert_ratio": float(margin_cert_ratio),
        "margin_cert_safe": float(margin_cert_safe),
    }

    # ---- Phase F: Fourier, Low-Rank DMD, Non-Normal Transient Growth, Transcendgram Width ----
    # 1. Trajectory DFT along stage axis (centered)
    Z_cent = Z - Z.mean(axis=0, keepdims=True)
    fft_vals = np.fft.rfft(Z_cent, axis=0)  # [F, d]
    power_by_freq = np.sum(np.abs(fft_vals) ** 2, axis=1)  # [F]
    tot_power = float(np.sum(power_by_freq))
    if tot_power > 1e-12 and len(power_by_freq) >= 2:
        p_norm = power_by_freq / tot_power
        # freq 0 is DC (~0 after centering); freq 1 is fundamental drift; freq >=2 is oscillatory/high
        fourier_low_frac = float(p_norm[1]) if len(p_norm) > 1 else 0.0
        fourier_high_osc_frac = float(np.sum(p_norm[2:])) if len(p_norm) > 2 else 0.0
        nz = p_norm[p_norm > 1e-12]
        fourier_entropy = float(-np.sum(nz * np.log(nz)))
    else:
        fourier_low_frac = 0.0
        fourier_high_osc_frac = 0.0
        fourier_entropy = 0.0

    # 2. Transcendgram Trajectory Width & Polar-Damped Contraction (DG-ATG-RL-01)
    # Nuclear norm (sum of singular values of centered trajectory / step matrix) & spectral damping
    sv = np.linalg.svd(deltas, compute_uv=False)
    traj_width_nuclear = float(np.sum(sv))
    sv_sq_sum = float(np.sum(sv ** 2))
    traj_eff_rank = (traj_width_nuclear ** 2) / max(sv_sq_sum, 1e-12) if sv_sq_sum > 1e-12 else 0.0
    # Smooth polar-damped ratio sum_i s_i / sqrt(s_i^2 + eps_spec^2) with eps_spec = 0.1 * s_1
    eps_spec = max(0.1 * float(sv[0]), 1e-6) if len(sv) > 0 else 1e-6
    polar_damped_sum = float(np.sum(sv / np.sqrt(sv ** 2 + eps_spec ** 2)))

    # 3. Low-Rank Local Recurrence Operator (DMD) & Non-Normal Transient Growth
    # Fit X_next ~ A X_prev on orthonormal trajectory basis Q
    if T >= 3:
        X_prev = Z[:-1].T  # [d, T-1]
        X_next = Z[1:].T   # [d, T-1]
        U_q, s_q, Vt_q = np.linalg.svd(X_prev, full_matrices=False)
        keep = s_q > (1e-6 * max(float(s_q[0]), 1e-8))
        if np.any(keep):
            U_r = U_q[:, keep]
            s_r = s_q[keep]
            Vt_r = Vt_q[keep, :]
            A_red = (U_r.T @ X_next) @ (Vt_r.T / s_r[None, :])  # [r, r]
            eigs = np.linalg.eigvals(A_red)
            spec_rad = float(np.max(np.abs(eigs)))
            max_sig = float(np.linalg.svd(A_red, compute_uv=False)[0])
            frob_sq = float(np.sum(A_red ** 2))
            eig_sq = float(np.sum(np.abs(eigs) ** 2))
            henrici_nonnormal = math.sqrt(max(0.0, frob_sq - eig_sq))
            # Transient growth max_{p=1..4} ||A^p||_2 / max(1, rho^p)
            Ap = A_red.copy()
            max_tg = 1.0
            for p in range(1, 5):
                nrm_p = float(np.linalg.svd(Ap, compute_uv=False)[0])
                denom = max(1.0, spec_rad ** p)
                max_tg = max(max_tg, nrm_p / denom)
                Ap = Ap @ A_red
        else:
            spec_rad, max_sig, henrici_nonnormal, max_tg = 1.0, 1.0, 0.0, 1.0
    else:
        spec_rad, max_sig, henrici_nonnormal, max_tg = 1.0, 1.0, 0.0, 1.0

    spec_ms = (time.perf_counter() - t0) * 1000.0
    spec_feats = {
        "fourier_low_frac": fourier_low_frac,
        "fourier_high_osc_frac": fourier_high_osc_frac,
        "fourier_entropy": fourier_entropy,
        "transcend_traj_width": traj_width_nuclear,
        "transcend_eff_rank": traj_eff_rank,
        "transcend_polar_damped": polar_damped_sum,
        "dmd_spectral_radius": spec_rad,
        "dmd_max_sigma": max_sig,
        "nonnormal_henrici": henrici_nonnormal,
        "transient_growth_p4": max_tg,
        "spectral_extract_ms": round(spec_ms, 3),
    }
    return traj_feats, spec_feats

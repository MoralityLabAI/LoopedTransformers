"""Mechanistic BPD analyses for Arm 1B (`LSA-02K` Equality Transport v2).

Uses the authentic ``mechinterp.bpd`` primitives:
  - ``extract_schedule``
  - ``classify_transient_sustaining``
  - ``compute_transition_operator``
  - ``compose_interventional_path``
  - ``rank_sustaining_checkpoint_diffs``
  - ``apply_sustaining_weight_edit``
  - ``apply_norm_matched_sham_weight_edit``
  - ``evaluate_pgd_stability_curve``
plus Arm 1B domain-specific semantic detour specialization, pre-adapter radial-dial
decomposition (r=1.0 vs 1.25), and Lean 4.19.0 certified causal ablations.
"""
from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from lcgrt_v3.arm1b_eq_transport_v2.dataset import StepFrame, hamming_dist
from lcgrt_v3.arm1b_eq_transport_v2.lean_cert import LeanBatchCertifier
from lcgrt_v3.arm1b_eq_transport_v2.models import evaluate_frames, slice_batch
from lcgrt_v3.arm1b_eq_transport_v2.search import (
    run_neural_suite_multi_cap,
    summarize_certified_records,
)
from ppt_gym.equality_suite import EqCase

from .adapter import (
    Arm1BBPDAdapter,
    ensure_bpd_on_path,
    make_recording_rollout_fn,
)

ensure_bpd_on_path()

from mechinterp.bpd.analysis import (  # noqa: E402
    ComponentKey,
    SustainingCheckpointDiff,
    TransientSustainingEntry,
    apply_norm_matched_sham_weight_edit,
    apply_sustaining_weight_edit,
    compose_interventional_path,
    compute_transition_operator,
    extract_schedule,
    rank_sustaining_checkpoint_diffs,
)
from mechinterp.bpd.ci import CIOutputs, TiedCINetwork, active_component_budget  # noqa: E402
from mechinterp.bpd.components import BPDModel, RolloutTrajectory  # noqa: E402
from mechinterp.bpd.losses import (  # noqa: E402
    deterministic_ci_schedules,
    faithfulness_loss,
    kl_divergence_logits,
    trajectory_recon_loss,
)


# ---------------------------------------------------------------------------
# 1. Zero-shot OOD Pass-Mean Calibration & Batched Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def calibrate_ood_pass_means(
    bpd_model: BPDModel,
    adapter: Arm1BBPDAdapter,
    cal_tensors: dict[str, Tensor],
    *,
    n_passes_train: int,
    n_passes_ood: int,
    batch_size: int = 24,
    n_batches: int = 4,
) -> None:
    """Populate clean pass-mean buffers for OOD passes ``n_passes_train..n_passes_ood-1``.

    Strictly uses ``train_dev`` batches and preserves the trained buffers for passes
    ``0..n_passes_train-1`` bit-for-bit, so zero-shot OOD pass generalization at
    ``n_passes=16`` uses consistent ``pass_mean`` + ``sphere_rescale`` ablation semantics.
    """
    if n_passes_ood <= n_passes_train:
        return

    saved: dict[str, tuple[Tensor, Tensor, Tensor, Tensor]] = {}
    for name, w in bpd_model.wrappers.items():
        w._ensure_pass_capacity(n_passes_ood - 1)
        saved[name] = (
            w.mean_comp_acts[:n_passes_train].clone(),
            w.mean_delta_out[:n_passes_train].clone(),
            w.mean_write_rms[:n_passes_train].clone(),
            w.calibrated_passes[:n_passes_train].clone(),
        )

    n_total = int(cal_tensors["curr_chars"].shape[0])
    for b_idx in range(n_batches):
        start = (b_idx * batch_size) % max(1, n_total - batch_size + 1)
        idx = torch.arange(start, min(n_total, start + batch_size))
        sub = slice_batch(cal_tensors, idx)
        with bpd_model.target_capture(pass_offset=0, update_means=True, detach_inputs=True):
            adapter.rollout(sub, n_passes_ood, 0, None)

    for name, w in bpd_model.wrappers.items():
        mc, md, mr, cp = saved[name]
        w.mean_comp_acts[:n_passes_train].copy_(mc)
        w.mean_delta_out[:n_passes_train].copy_(md)
        w.mean_write_rms[:n_passes_train].copy_(mr)
        w.calibrated_passes[:n_passes_train].copy_(cp)


@torch.no_grad()
def evaluate_bpd_over_split(
    bpd_model: BPDModel,
    ci_net: TiedCINetwork,
    adapter: Arm1BBPDAdapter,
    tensors: dict[str, Tensor],
    *,
    n_passes: int,
    pass_tolerances: dict[int, float] | None = None,
    batch_size: int = 24,
    radial_scale: float = 1.0,
    delta_value: float = 0.0,
) -> dict[str, Any]:
    """Chunked deterministic BPD evaluation + authentic ``extract_schedule`` over a full split."""
    n_total = int(tensors["curr_chars"].shape[0])
    keys = [
        ComponentKey(module=m, component=c)
        for m in bpd_model.module_order
        for c in range(bpd_model.wrappers[m].C)
    ]

    recon_weighted_sum = 0.0
    final_kl_weighted_sum = 0.0
    active_sum = 0.0
    recruited_sum = 0.0
    tv_sum = 0.0
    per_pass_weighted: dict[int, float] = {tau: 0.0 for tau in range(n_passes)}

    ci_lower_chunks: dict[str, list[Tensor]] = {m: [] for m in bpd_model.module_order}
    read_rms_chunks: list[Tensor] = []  # each [b, T, C_total]

    for start in range(0, n_total, batch_size):
        end = min(n_total, start + batch_size)
        bsz = end - start
        idx = torch.arange(start, end)
        sub = slice_batch(tensors, idx)

        with bpd_model.target_capture(pass_offset=0, update_means=False, detach_inputs=True):
            ro, bs, vis, prm = adapter.rollout(sub, n_passes, 0, None, radial_scale=radial_scale)
        mod_in = bpd_model.collect_recorded_inputs(expected_passes=n_passes)
        clean_traj = RolloutTrajectory(
            readouts=ro,
            boundary_states=bs,
            module_inputs=mod_in,
            visible_states=vis,
            prompt_features=prm,
        )

        ci_out = ci_net.forward_trajectory(clean_traj, pass_offset=0)
        sched = deterministic_ci_schedules(ci_out.lower_leaky, delta_value=delta_value)
        with bpd_model.masked_components(sched, pass_offset=0):
            p_ro, p_bs, p_vis, p_prm = adapter.rollout(
                sub, n_passes, 0, None, radial_scale=radial_scale
            )
        pred_traj = RolloutTrajectory(
            readouts=p_ro,
            boundary_states=p_bs,
            module_inputs={},
            visible_states=p_vis,
            prompt_features=p_prm,
        )

        rec, per_pass = trajectory_recon_loss(
            pred_traj,
            clean_traj,
            pass_tolerances=pass_tolerances,
            state_boundary_weight=1.0,
            readout_policy="readout_only",
        )
        f_tau = max(clean_traj.readouts.keys())
        f_kl = float(
            kl_divergence_logits(pred_traj.readouts[f_tau], clean_traj.readouts[f_tau]).item()
        )
        bud = active_component_budget(ci_out)

        recon_weighted_sum += float(rec.item()) * bsz
        final_kl_weighted_sum += f_kl * bsz
        active_sum += bud["mean_active_per_pass"] * bsz
        recruited_sum += bud["recruited_any_pass"] * bsz
        tv_sum += bud["mean_tv_switches"] * bsz
        for tau, val in per_pass.items():
            per_pass_weighted[tau] = per_pass_weighted.get(tau, 0.0) + float(val) * bsz

        rms_parts: list[Tensor] = []
        for m in bpd_model.module_order:
            ci_lower_chunks[m].append(ci_out.lower_leaky[m].detach().float().cpu())
            w = bpd_model.wrappers[m]
            acts = mod_in[m].float() @ w.V.detach().float()  # [b, T, P, C]
            rms_parts.append(acts.pow(2).mean(dim=2).sqrt().cpu())  # [b, T, C]
        read_rms_chunks.append(torch.cat(rms_parts, dim=-1))

    full_lower = {m: torch.cat(ci_lower_chunks[m], dim=0) for m in bpd_model.module_order}
    full_ci = CIOutputs(lower_leaky=full_lower, upper_leaky=full_lower, pre_sigmoid=full_lower)
    sched_rep = extract_schedule(full_ci, position_pool="mean", threshold=0.5)
    read_rms = torch.cat(read_rms_chunks, dim=0)  # [N, T, C_total]

    denom = float(max(1, n_total))
    metrics: dict[str, Any] = {
        "n_frames": n_total,
        "n_passes": n_passes,
        "radial_scale": radial_scale,
        "recon_loss": round(recon_weighted_sum / denom, 6),
        "final_kl": round(final_kl_weighted_sum / denom, 6),
        "faith_loss": round(float(faithfulness_loss(bpd_model.wrappers).item()), 6),
        "mean_active_per_pass": round(active_sum / denom, 4),
        "recruited_any_pass": round(recruited_sum / denom, 4),
        "mean_tv_switches": round(tv_sum / denom, 4),
        "stationary_fraction": round(float(sched_rep.is_stationary.float().mean().item()), 4),
        "stationary_count": int(sched_rep.is_stationary.sum().item()),
        "mean_duty_cycle": round(float(sched_rep.duty_cycle.mean().item()), 4),
        "mean_switch_rate": round(float(sched_rep.switch_rate.mean().item()), 5),
        "mean_temporal_entropy": round(float(sched_rep.temporal_entropy.mean().item()), 4),
        "per_pass_loss": {str(t): round(v / denom, 6) for t, v in sorted(per_pass_weighted.items())},
    }

    per_component: list[dict[str, Any]] = []
    for idx_c, k in enumerate(keys):
        per_component.append(
            {
                "index": idx_c,
                "module": k.module,
                "component": k.component,
                "mean_g": round(float(sched_rep.mean_schedule[:, idx_c].mean().item()), 5),
                "duty_cycle": round(float(sched_rep.duty_cycle[idx_c].item()), 4),
                "center_of_mass_pass": round(float(sched_rep.center_of_mass_pass[idx_c].item()), 4),
                "temporal_entropy": round(float(sched_rep.temporal_entropy[idx_c].item()), 4),
                "switch_rate": round(float(sched_rep.switch_rate[idx_c].item()), 5),
                "is_stationary": bool(sched_rep.is_stationary[idx_c].item()),
                "mean_read_rms": round(float(read_rms[:, :, idx_c].mean().item()), 5),
                "mean_schedule_by_pass": [
                    round(float(x), 4) for x in sched_rep.mean_schedule[:, idx_c].tolist()
                ],
            }
        )

    return {
        "metrics": metrics,
        "schedule_report": sched_rep,
        "per_input_schedule": sched_rep.per_input_schedule,  # [N, T, C_total]
        "per_input_read_rms": read_rms,  # [N, T, C_total]
        "per_component": per_component,
        "keys": keys,
    }


# ---------------------------------------------------------------------------
# 2. Semantic Detour Specialization Audit (Non-Hamming Detour vs Hamming-Greedy)
# ---------------------------------------------------------------------------

def _rank_auroc_and_d(pos_vals: np.ndarray, neg_vals: np.ndarray) -> dict[str, float]:
    """Exact average-rank Mann-Whitney AUROC, Cohen's d, and two-sided normal-approx p-value."""
    pos = np.asarray(pos_vals, dtype=np.float64)
    neg = np.asarray(neg_vals, dtype=np.float64)
    n1, n0 = int(pos.size), int(neg.size)
    if n1 == 0 or n0 == 0:
        return {"mean_pos": 0.0, "mean_neg": 0.0, "delta": 0.0, "cohens_d": 0.0, "auroc": 0.5, "p_approx": 1.0}

    m1, m0 = float(pos.mean()), float(neg.mean())
    delta = m1 - m0
    v1 = float(pos.var(ddof=1)) if n1 > 1 else 0.0
    v0 = float(neg.var(ddof=1)) if n0 > 1 else 0.0
    pooled_var = ((max(0, n1 - 1) * v1) + (max(0, n0 - 1) * v0)) / max(1, n1 + n0 - 2)
    pooled_std = math.sqrt(max(pooled_var, 0.0))
    cohens_d = delta / pooled_std if pooled_std > 1e-12 else 0.0

    # Exact average-rank Mann-Whitney U
    combined = np.concatenate([pos, neg])
    order = np.argsort(combined, kind="mergesort")
    sorted_vals = combined[order]
    ranks = np.empty(combined.size, dtype=np.float64)
    i = 0
    n_all = combined.size
    tie_corr_sum = 0.0
    while i < n_all:
        j = i + 1
        while j < n_all and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0  # 1-based average rank
        ranks[order[i:j]] = avg_rank
        t = j - i
        if t > 1:
            tie_corr_sum += float(t * t * t - t)
        i = j

    r1 = float(ranks[:n1].sum())
    u1 = r1 - 0.5 * n1 * (n1 + 1)
    auroc = u1 / float(n1 * n0)

    # Tie-corrected variance for two-sided z-score
    mu_u = 0.5 * n1 * n0
    denom_t = float(n_all * (n_all - 1)) if n_all > 1 else 1.0
    var_u = (n1 * n0 / 12.0) * ((n_all + 1.0) - tie_corr_sum / denom_t)
    if var_u > 1e-12:
        z = abs(u1 - mu_u) / math.sqrt(var_u)
        p_approx = math.erfc(z / math.sqrt(2.0))
    else:
        p_approx = 1.0

    return {
        "mean_pos": round(m1, 6),
        "mean_neg": round(m0, 6),
        "delta": round(delta, 6),
        "cohens_d": round(cohens_d, 4),
        "auroc": round(auroc, 4),
        "p_approx": float(f"{p_approx:.3e}"),
    }


def label_detour_frames(frames: list[StepFrame]) -> dict[str, np.ndarray]:
    """Label each frame as pure non-Hamming detour, pure Hamming-greedy, mixed, or teacher-detour."""
    n = len(frames)
    pure_detour = np.zeros(n, dtype=bool)
    pure_hamming = np.zeros(n, dtype=bool)
    mixed = np.zeros(n, dtype=bool)
    teacher_detour = np.zeros(n, dtype=bool)

    for i, f in enumerate(frames):
        h0 = hamming_dist(f.current_word, f.goal_word)
        opt_dhs = [hamming_dist(f.candidates[idx].next_word, f.goal_word) - h0 for idx in f.optimal_indices]
        t_dh = hamming_dist(f.candidates[f.teacher_idx].next_word, f.goal_word) - h0
        teacher_detour[i] = t_dh >= 0
        if all(dh >= 0 for dh in opt_dhs):
            pure_detour[i] = True
        elif all(dh < 0 for dh in opt_dhs):
            pure_hamming[i] = True
        else:
            mixed[i] = True

    return {
        "pure_detour": pure_detour,
        "pure_hamming": pure_hamming,
        "mixed": mixed,
        "teacher_detour": teacher_detour,
        "teacher_hamming": ~teacher_detour,
    }


def compute_detour_selectivity(
    eval_bundle: dict[str, Any],
    frames: list[StepFrame],
    roles: list[TransientSustainingEntry] | None = None,
) -> dict[str, Any]:
    """Compute per-component non-Hamming detour vs Hamming-greedy selectivity on ``val_ood``."""
    labels = label_detour_frames(frames)
    g_seq = eval_bundle["per_input_schedule"].numpy()  # [N, T, C_total]
    act_seq = eval_bundle["per_input_read_rms"].numpy()  # [N, T, C_total]
    keys: list[ComponentKey] = eval_bundle["keys"]

    n_passes = g_seq.shape[1]
    mid = max(1, n_passes // 2)

    g_mean = g_seq.mean(axis=1)  # [N, C]
    g_early = g_seq[:, :mid, :].mean(axis=1)
    g_late = g_seq[:, mid:, :].mean(axis=1)
    act_mean = act_seq.mean(axis=1)
    act_late = act_seq[:, mid:, :].mean(axis=1)

    role_map = {(r.module, r.component): r.role for r in (roles or [])}

    pure_det = labels["pure_detour"]
    pure_ham = labels["pure_hamming"]
    t_det = labels["teacher_detour"]
    t_ham = labels["teacher_hamming"]

    rows: list[dict[str, Any]] = []
    for idx_c, k in enumerate(keys):
        s_g = _rank_auroc_and_d(g_mean[pure_det, idx_c], g_mean[pure_ham, idx_c])
        s_g_early = _rank_auroc_and_d(g_early[pure_det, idx_c], g_early[pure_ham, idx_c])
        s_g_late = _rank_auroc_and_d(g_late[pure_det, idx_c], g_late[pure_ham, idx_c])
        s_g_teach = _rank_auroc_and_d(g_mean[t_det, idx_c], g_mean[t_ham, idx_c])
        s_act = _rank_auroc_and_d(act_mean[pure_det, idx_c], act_mean[pure_ham, idx_c])
        s_act_late = _rank_auroc_and_d(act_late[pure_det, idx_c], act_late[pure_ham, idx_c])
        rows.append(
            {
                "index": idx_c,
                "module": k.module,
                "component": k.component,
                "role": role_map.get((k.module, k.component), "unknown"),
                "pure_g_detour": s_g["mean_pos"],
                "pure_g_hamming": s_g["mean_neg"],
                "pure_delta_g": s_g["delta"],
                "pure_cohens_d_g": s_g["cohens_d"],
                "pure_auroc_g": s_g["auroc"],
                "pure_p_g": s_g["p_approx"],
                "early_cohens_d_g": s_g_early["cohens_d"],
                "late_cohens_d_g": s_g_late["cohens_d"],
                "late_auroc_g": s_g_late["auroc"],
                "teacher_delta_g": s_g_teach["delta"],
                "teacher_cohens_d_g": s_g_teach["cohens_d"],
                "teacher_auroc_g": s_g_teach["auroc"],
                "pure_act_detour": s_act["mean_pos"],
                "pure_act_hamming": s_act["mean_neg"],
                "pure_delta_act": s_act["delta"],
                "pure_cohens_d_act": s_act["cohens_d"],
                "pure_auroc_act": s_act["auroc"],
                "pure_p_act": s_act["p_approx"],
                "late_cohens_d_act": s_act_late["cohens_d"],
                "late_auroc_act": s_act_late["auroc"],
            }
        )

    top_detour_by_g = sorted(rows, key=lambda r: (r["pure_cohens_d_g"], r["pure_auroc_g"]), reverse=True)
    top_hamming_by_g = sorted(rows, key=lambda r: (r["pure_cohens_d_g"], r["pure_auroc_g"]))
    top_detour_by_act = sorted(rows, key=lambda r: (r["pure_cohens_d_act"], r["pure_auroc_act"]), reverse=True)
    top_hamming_by_act = sorted(rows, key=lambda r: (r["pure_cohens_d_act"], r["pure_auroc_act"]))

    return {
        "counts": {
            "total_frames": len(frames),
            "pure_detour_frames": int(pure_det.sum()),
            "pure_hamming_frames": int(pure_ham.sum()),
            "mixed_frames": int(labels["mixed"].sum()),
            "teacher_detour_frames": int(t_det.sum()),
            "teacher_hamming_frames": int(t_ham.sum()),
        },
        "all_components": rows,
        "top_detour_by_ci_g": top_detour_by_g[:10],
        "top_hamming_by_ci_g": top_hamming_by_g[:10],
        "top_detour_by_read_rms": top_detour_by_act[:10],
        "top_hamming_by_read_rms": top_hamming_by_act[:10],
        "n_sig_detour_ci_g_p01": sum(
            1 for r in rows if r["pure_cohens_d_g"] > 0.25 and r["pure_p_g"] < 0.01
        ),
        "n_sig_hamming_ci_g_p01": sum(
            1 for r in rows if r["pure_cohens_d_g"] < -0.25 and r["pure_p_g"] < 0.01
        ),
        "n_sig_detour_act_p01": sum(
            1 for r in rows if r["pure_cohens_d_act"] > 0.25 and r["pure_p_act"] < 0.01
        ),
        "n_sig_hamming_act_p01": sum(
            1 for r in rows if r["pure_cohens_d_act"] < -0.25 and r["pure_p_act"] < 0.01
        ),
    }


# ---------------------------------------------------------------------------
# 3. Pre-Adapter Radial Dial Mechanism (r = 1.0 vs r = 1.25)
# ---------------------------------------------------------------------------

def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3:
        return 0.0
    xs = x - x.mean()
    ys = y - y.mean()
    denom = float(np.linalg.norm(xs) * np.linalg.norm(ys))
    if denom < 1e-12:
        return 0.0
    return round(float(np.dot(xs, ys) / denom), 4)


def analyze_radial_dial(
    bpd_model: BPDModel,
    ci_net: TiedCINetwork,
    adapter: Arm1BBPDAdapter,
    tensors: dict[str, Tensor],
    roles: list[TransientSustainingEntry],
    detour_audit: dict[str, Any],
    *,
    n_passes: int = 8,
    r_base: float = 1.0,
    r_high: float = 1.25,
    batch_size: int = 24,
    extra_solved_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compare trained BPD CI schedules and read RMS under ``radial_scale=1.0`` vs ``1.25``."""
    ev_base = evaluate_bpd_over_split(
        bpd_model, ci_net, adapter, tensors, n_passes=n_passes, batch_size=batch_size, radial_scale=r_base
    )
    ev_high = evaluate_bpd_over_split(
        bpd_model, ci_net, adapter, tensors, n_passes=n_passes, batch_size=batch_size, radial_scale=r_high
    )

    g0 = ev_base["per_input_schedule"].numpy()  # [N, T, C]
    g1 = ev_high["per_input_schedule"].numpy()
    a0 = ev_base["per_input_read_rms"].numpy()
    a1 = ev_high["per_input_read_rms"].numpy()
    keys: list[ComponentKey] = ev_base["keys"]

    mid = max(1, n_passes // 2)
    role_map = {(r.module, r.component): r for r in roles}
    det_map = {(r["module"], r["component"]): r for r in detour_audit["all_components"]}

    comp_rows: list[dict[str, Any]] = []
    for idx_c, k in enumerate(keys):
        c0 = ev_base["per_component"][idx_c]
        c1 = ev_high["per_component"][idx_c]
        dg_all = float((g1[:, :, idx_c] - g0[:, :, idx_c]).mean())
        dg_early = float((g1[:, :mid, idx_c] - g0[:, :mid, idx_c]).mean())
        dg_late = float((g1[:, mid:, idx_c] - g0[:, mid:, idx_c]).mean())
        da_all = float((a1[:, :, idx_c] - a0[:, :, idx_c]).mean())
        da_rel = da_all / max(float(a0[:, :, idx_c].mean()), 1e-8)

        extra_dg = None
        extra_da_rel = None
        if extra_solved_mask is not None and bool(extra_solved_mask.any()):
            extra_dg = round(float((g1[extra_solved_mask, :, idx_c] - g0[extra_solved_mask, :, idx_c]).mean()), 6)
            base_ex = max(float(a0[extra_solved_mask, :, idx_c].mean()), 1e-8)
            extra_da_rel = round(
                float((a1[extra_solved_mask, :, idx_c] - a0[extra_solved_mask, :, idx_c]).mean()) / base_ex, 4
            )

        re = role_map.get((k.module, k.component))
        de = det_map.get((k.module, k.component), {})
        comp_rows.append(
            {
                "index": idx_c,
                "module": k.module,
                "component": k.component,
                "role": re.role if re is not None else "unknown",
                "sustain_amp": round(re.sustain_amplification, 4) if re is not None else 0.0,
                "net_all_pass_final": round(re.net_all_pass_final, 6) if re is not None else 0.0,
                "detour_cohens_d_g": de.get("pure_cohens_d_g", 0.0),
                "detour_cohens_d_act": de.get("pure_cohens_d_act", 0.0),
                "mean_g_r10": c0["mean_g"],
                "mean_g_r125": c1["mean_g"],
                "delta_g": round(dg_all, 6),
                "delta_g_early": round(dg_early, 6),
                "delta_g_late": round(dg_late, 6),
                "duty_r10": c0["duty_cycle"],
                "duty_r125": c1["duty_cycle"],
                "delta_duty": round(c1["duty_cycle"] - c0["duty_cycle"], 4),
                "switch_r10": c0["switch_rate"],
                "switch_r125": c1["switch_rate"],
                "delta_switch": round(c1["switch_rate"] - c0["switch_rate"], 5),
                "read_rms_r10": c0["mean_read_rms"],
                "read_rms_r125": c1["mean_read_rms"],
                "delta_read_rms": round(da_all, 5),
                "rel_delta_read_rms": round(da_rel, 4),
                "extra_solved_delta_g": extra_dg,
                "extra_solved_rel_delta_read_rms": extra_da_rel,
            }
        )

    dg_arr = np.array([r["delta_g"] for r in comp_rows], dtype=np.float64)
    da_rel_arr = np.array([r["rel_delta_read_rms"] for r in comp_rows], dtype=np.float64)
    det_g_arr = np.array([r["detour_cohens_d_g"] for r in comp_rows], dtype=np.float64)
    det_a_arr = np.array([r["detour_cohens_d_act"] for r in comp_rows], dtype=np.float64)
    net_imp_arr = np.array([r["net_all_pass_final"] for r in comp_rows], dtype=np.float64)

    by_role: dict[str, dict[str, Any]] = {}
    for rname in ("sustaining", "bottleneck", "transient", "inert"):
        sub = [r for r in comp_rows if r["role"] == rname]
        if sub:
            by_role[rname] = {
                "count": len(sub),
                "mean_delta_g": round(float(np.mean([r["delta_g"] for r in sub])), 6),
                "mean_delta_switch": round(float(np.mean([r["delta_switch"] for r in sub])), 6),
                "mean_rel_delta_read_rms": round(float(np.mean([r["rel_delta_read_rms"] for r in sub])), 4),
            }

    return {
        "n_passes": n_passes,
        "r_base": r_base,
        "r_high": r_high,
        "summary_r10": ev_base["metrics"],
        "summary_r125": ev_high["metrics"],
        "delta_mean_active_per_pass": round(
            ev_high["metrics"]["mean_active_per_pass"] - ev_base["metrics"]["mean_active_per_pass"], 4
        ),
        "delta_mean_switch_rate": round(
            ev_high["metrics"]["mean_switch_rate"] - ev_base["metrics"]["mean_switch_rate"], 5
        ),
        "correlations": {
            "pearson_delta_g_vs_detour_d_g": _safe_pearson(dg_arr, det_g_arr),
            "pearson_delta_g_vs_detour_d_act": _safe_pearson(dg_arr, det_a_arr),
            "pearson_rel_read_rms_vs_detour_d_act": _safe_pearson(da_rel_arr, det_a_arr),
            "pearson_delta_g_vs_net_importance": _safe_pearson(dg_arr, net_imp_arr),
        },
        "by_role": by_role,
        "top_increased_by_g": sorted(comp_rows, key=lambda r: r["delta_g"], reverse=True)[:8],
        "top_decreased_by_g": sorted(comp_rows, key=lambda r: r["delta_g"])[:8],
        "top_increased_by_switch": sorted(comp_rows, key=lambda r: r["delta_switch"], reverse=True)[:6],
        "top_increased_by_rel_read_rms": sorted(
            comp_rows, key=lambda r: r["rel_delta_read_rms"], reverse=True
        )[:8],
        "all_components": comp_rows,
    }


# ---------------------------------------------------------------------------
# 4. Transition Operator & Nonlinear Multi-Step Interventional Mediation
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_transition_and_mediation(
    bpd_model: BPDModel,
    adapter: Arm1BBPDAdapter,
    eval_tensors: dict[str, Tensor],
    roles: list[TransientSustainingEntry],
    detour_audit: dict[str, Any],
    *,
    n_passes: int = 8,
    max_nodes: int = 8,
) -> dict[str, Any]:
    """Run authentic ``compute_transition_operator`` and ``compose_interventional_path``."""
    # Select a diverse set of top sustaining + top detour-selective components across modules
    selected_pairs: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()

    def _add(mod: str, comp: int) -> None:
        if (mod, comp) not in seen and len(selected_pairs) < max_nodes:
            seen.add((mod, comp))
            selected_pairs.append((mod, comp))

    # 1) Top sustaining (sorted by net_all_pass_final)
    for r in sorted(
        [e for e in roles if e.role == "sustaining"],
        key=lambda e: e.net_all_pass_final,
        reverse=True,
    )[:4]:
        _add(r.module, r.component)

    # 2) Top detour-selective (by CI g and read RMS)
    for d in detour_audit["top_detour_by_ci_g"][:2]:
        _add(d["module"], d["component"])
    for d in detour_audit["top_detour_by_read_rms"][:2]:
        _add(d["module"], d["component"])

    # 3) Ensure every module has at least 1 active representative
    for mod in bpd_model.module_order:
        if not any(m == mod for m, _ in selected_pairs):
            best_m = max(
                [e for e in roles if e.module == mod],
                key=lambda e: e.raw_all_pass_final,
            )
            _add(best_m.module, best_m.component)

    # Fill up to max_nodes by highest raw_all_pass_final if still short
    for r in sorted(roles, key=lambda e: e.raw_all_pass_final, reverse=True):
        _add(r.module, r.component)

    comps_by_mod: dict[str, list[int]] = {}
    for mod, comp in selected_pairs:
        comps_by_mod.setdefault(mod, []).append(comp)
    for mod in comps_by_mod:
        comps_by_mod[mod] = sorted(comps_by_mod[mod])

    with bpd_model.target_capture(pass_offset=0, update_means=False, detach_inputs=True):
        ro, bs, vis, prm = adapter.rollout(eval_tensors, n_passes, 0, None)
    mod_in = bpd_model.collect_recorded_inputs(expected_passes=n_passes)
    clean_traj = RolloutTrajectory(
        readouts=ro,
        boundary_states=bs,
        module_inputs=mod_in,
        visible_states=vis,
        prompt_features=prm,
    )
    rec_fn = make_recording_rollout_fn(bpd_model, adapter, eval_tensors, n_passes)

    trans_op = compute_transition_operator(
        bpd_model,
        clean_traj,
        rec_fn,
        components_by_module=comps_by_mod,
        ablation_mode="ablate",
    )
    mat = trans_op.matrix.detach().cpu().numpy()
    t_keys = trans_op.keys
    n_k = len(t_keys)
    key_labels = [f"{k.module}:c{k.component}" for k in t_keys]

    # Top directed edges (i -> j)
    edges = []
    for i in range(n_k):
        for j in range(n_k):
            edges.append(
                {
                    "src": key_labels[i],
                    "dst": key_labels[j],
                    "rms_shift": round(float(mat[i, j]), 6),
                    "is_self_loop": i == j,
                }
            )
    edges.sort(key=lambda e: e["rms_shift"], reverse=True)

    # Build top multi-step paths for nonlinear interventional path composition:
    #   (a) strongest 2-step distinct cross-component chain i -> j -> k
    #   (b) strongest 2-step self-sustaining recurrence i -> i -> i
    #   (c) strongest 3-step chain i -> j -> k -> l (when n_passes >= 4)
    paths_to_eval: list[tuple[str, list[ComponentKey], int]] = []

    best_2step = None
    best_2step_score = -1.0
    for i in range(n_k):
        for j in range(n_k):
            if j == i:
                continue
            for k_idx in range(n_k):
                if k_idx == j:
                    continue
                sc = float(mat[i, j] * mat[j, k_idx])
                if sc > best_2step_score:
                    best_2step_score = sc
                    best_2step = [t_keys[i], t_keys[j], t_keys[k_idx]]
    if best_2step is not None and n_passes >= 3:
        paths_to_eval.append(("strongest_2step_cross_circuit_tau0", best_2step, 0))
        if n_passes >= 5:
            paths_to_eval.append(("strongest_2step_cross_circuit_tau2", best_2step, 2))

    # Strongest self-sustaining loop
    best_self = int(np.argmax(np.diag(mat)))
    if n_passes >= 3:
        paths_to_eval.append(
            (
                "strongest_2step_self_sustaining_tau0",
                [t_keys[best_self], t_keys[best_self], t_keys[best_self]],
                0,
            )
        )

    # Strongest 3-step chain
    if best_2step is not None and n_passes >= 4:
        last_idx = t_keys.index(best_2step[-1])
        next_idx = int(np.argmax(mat[last_idx]))
        paths_to_eval.append(
            ("strongest_3step_chain_tau0", best_2step + [t_keys[next_idx]], 0)
        )

    path_reports: list[dict[str, Any]] = []
    for pname, path_keys, s_pass in paths_to_eval:
        res = compose_interventional_path(
            bpd_model,
            clean_traj,
            rec_fn,
            trans_op,
            path_keys,
            start_pass=s_pass,
            ablation_mode="ablate",
        )
        rel_disc = res.transport_discrepancy / max(res.interventional_mediated_effect, 1e-8)
        path_reports.append(
            {
                "name": pname,
                "path": [f"{k.module}:c{k.component}" for k in res.path],
                "start_pass": res.start_pass,
                "direct_source_effect": round(res.direct_source_effect, 6),
                "interventional_mediated_effect": round(res.interventional_mediated_effect, 6),
                "first_order_chain_product": round(res.first_order_chain_product, 6),
                "transport_discrepancy": round(res.transport_discrepancy, 6),
                "relative_discrepancy": round(rel_disc, 4),
            }
        )

    return {
        "nodes": key_labels,
        "matrix": [[round(float(x), 6) for x in row] for row in mat.tolist()],
        "diagonal_mean": round(float(np.mean(np.diag(mat))), 6),
        "off_diagonal_mean": round(
            float((mat.sum() - np.trace(mat)) / max(1, n_k * (n_k - 1))), 6
        ),
        "top_edges": edges[:12],
        "interventional_paths": path_reports,
    }


# ---------------------------------------------------------------------------
# 5. Permanent Weight-Space Causal Component Ablations + Lean 4.19.0 Cert
# ---------------------------------------------------------------------------

def _make_ablation_specs(
    bpd_model: BPDModel,
    entries: list[tuple[str, int, float]],
) -> tuple[list[SustainingCheckpointDiff], float]:
    """Construct ``SustainingCheckpointDiff`` specs with ``coeff_gap=-1.0`` (``W <- W - u v^T``)."""
    specs: list[SustainingCheckpointDiff] = []
    sq_norm_sum = 0.0
    for mod, comp, imp in entries:
        w = bpd_model.wrappers[mod]
        u = w.U[comp, :].detach().float()
        v = w.V[:, comp].detach().float()
        frob = float(u.norm().item()) * float(v.norm().item())
        sq_norm_sum += frob * frob
        specs.append(
            SustainingCheckpointDiff(
                module=mod,
                component=comp,
                coeff_reference=0.0,
                coeff_target=1.0,
                coeff_gap=-1.0,
                net_sustaining_importance=float(imp),
                priority_score=abs(float(imp)),
            )
        )
    return specs, math.sqrt(sq_norm_sum)


def _component_frob_norm(bpd_model: BPDModel, mod: str, comp: int) -> float:
    w = bpd_model.wrappers[mod]
    return float(w.U[comp, :].detach().float().norm().item() * w.V[:, comp].detach().float().norm().item())


def _eval_offline_with_detour_split(
    model_cpu: nn.Module,
    val_ood_tensors: dict[str, Tensor],
    val_ood_frames: list[StepFrame],
    *,
    K: int = 16,
    radial_scale: float = 1.0,
) -> dict[str, Any]:
    off = evaluate_frames(model_cpu, val_ood_tensors, K=K, radial_scale=radial_scale)
    labels = label_detour_frames(val_ood_frames)
    ok = np.array(off["per_item_correct"], dtype=np.float64)
    det_acc = float(ok[labels["pure_detour"]].mean()) if labels["pure_detour"].any() else 0.0
    ham_acc = float(ok[labels["pure_hamming"]].mean()) if labels["pure_hamming"].any() else 0.0
    return {
        "val_ood_acc": off["move_top1_acc"],
        "val_ood_pure_detour_acc": round(det_acc, 4),
        "val_ood_pure_hamming_acc": round(ham_acc, 4),
        "val_ood_dist_mae": off["dist_mae"],
        "val_ood_detour_mae": off["detour_mae"],
        "val_ood_mean_margin": off["mean_margin"],
    }


def select_ablation_groups(
    bpd_model: BPDModel,
    roles: list[TransientSustainingEntry],
    detour_audit: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Select well-defined component sets for sustaining, transient, bottleneck, inert, detour."""
    sustaining = sorted(
        [r for r in roles if r.role == "sustaining"],
        key=lambda r: r.net_all_pass_final,
        reverse=True,
    )
    transient = sorted(
        [r for r in roles if r.role == "transient"],
        key=lambda r: r.raw_max_single_traj,
        reverse=True,
    )
    bottleneck = sorted(
        [r for r in roles if r.role == "bottleneck"],
        key=lambda r: r.raw_all_pass_final,
        reverse=True,
    )
    # For inert, sort by largest Frobenius norm first (most conservative null control!)
    inert = sorted(
        [r for r in roles if r.role == "inert"],
        key=lambda r: _component_frob_norm(bpd_model, r.module, r.component),
        reverse=True,
    )
    detour_ranked = detour_audit["top_detour_by_ci_g"]

    # Recovery fallback if strict transient < 4 (ranked by max_single_traj / max(all_pass_final, 1e-8))
    recovery_ranked = sorted(
        roles,
        key=lambda r: (r.role == "transient", r.raw_max_single_traj / max(r.raw_all_pass_final, 1e-8), r.raw_max_single_traj),
        reverse=True,
    )
    # Sustaining fallback if strict sustaining < 4 (ranked by sustain_amplification among net > 0)
    sustain_fallback = sorted(
        roles,
        key=lambda r: (r.role == "sustaining", r.net_all_pass_final > 0.0, r.sustain_amplification, r.net_all_pass_final),
        reverse=True,
    )

    def _pick(
        primary: list[TransientSustainingEntry],
        fallback: list[TransientSustainingEntry],
        k: int,
    ) -> tuple[list[tuple[str, int, float]], int]:
        out: list[tuple[str, int, float]] = []
        seen: set[tuple[str, int]] = set()
        n_strict = 0
        for r in primary:
            if len(out) >= k:
                break
            seen.add((r.module, r.component))
            out.append((r.module, r.component, r.net_all_pass_final))
            n_strict += 1
        for r in fallback:
            if len(out) >= k:
                break
            if (r.module, r.component) in seen:
                continue
            seen.add((r.module, r.component))
            out.append((r.module, r.component, r.net_all_pass_final))
        return out, n_strict

    groups: dict[str, dict[str, Any]] = {}
    for k in (2, 4):
        s_items, s_strict = _pick(sustaining, sustain_fallback, k)
        groups[f"sustaining_top{k}"] = {
            "entries": s_items,
            "strict_role_count": s_strict,
            "requested_k": k,
            "kind": "sustaining",
        }
        t_items, t_strict = _pick(transient, recovery_ranked, k)
        groups[f"transient_top{k}"] = {
            "entries": t_items,
            "strict_role_count": t_strict,
            "requested_k": k,
            "kind": "transient",
        }
        i_items, i_strict = _pick(inert, sorted(roles, key=lambda r: r.raw_all_pass_final), k)
        groups[f"inert_top{k}"] = {
            "entries": i_items,
            "strict_role_count": i_strict,
            "requested_k": k,
            "kind": "inert",
        }
        d_items = [
            (r["module"], int(r["component"]), float(r["pure_cohens_d_g"]))
            for r in detour_ranked[:k]
        ]
        groups[f"detour_selective_top{k}"] = {
            "entries": d_items,
            "strict_role_count": len(d_items),
            "requested_k": k,
            "kind": "detour_selective",
        }

    if len(bottleneck) >= 2:
        b_items, b_strict = _pick(bottleneck, bottleneck, 2)
        groups["bottleneck_top2"] = {
            "entries": b_items,
            "strict_role_count": b_strict,
            "requested_k": 2,
            "kind": "bottleneck",
        }

    # Role-filtered active (non-inert) detour-selective & Hamming-selective groups
    non_inert_keys = {(r.module, r.component) for r in roles if r.role != "inert"}
    active_detour = [
        r for r in detour_audit["all_components"]
        if (r["module"], int(r["component"])) in non_inert_keys
    ]
    active_detour_by_g = sorted(
        active_detour, key=lambda r: (r["pure_cohens_d_g"], r["pure_auroc_g"]), reverse=True
    )
    active_detour_attn = [r for r in active_detour_by_g if r["module"].startswith("core.attn.")]
    active_hamming = sorted(
        active_detour, key=lambda r: (r["pure_cohens_d_g"], r["pure_auroc_g"])
    )
    if len(active_detour_by_g) >= 4:
        groups["active_detour_top4"] = {
            "entries": [
                (r["module"], int(r["component"]), float(r["pure_cohens_d_g"]))
                for r in active_detour_by_g[:4]
            ],
            "strict_role_count": 4,
            "requested_k": 4,
            "kind": "active_detour",
        }
    if len(active_detour_attn) >= 4:
        groups["active_detour_attn_top4"] = {
            "entries": [
                (r["module"], int(r["component"]), float(r["pure_cohens_d_g"]))
                for r in active_detour_attn[:4]
            ],
            "strict_role_count": 4,
            "requested_k": 4,
            "kind": "active_detour_attn",
        }
    if len(active_hamming) >= 2:
        groups["hamming_selective_top2"] = {
            "entries": [
                (r["module"], int(r["component"]), float(r["pure_cohens_d_g"]))
                for r in active_hamming[:2]
            ],
            "strict_role_count": 2,
            "requested_k": 2,
            "kind": "hamming_selective",
        }
    return groups


def run_lean_certified_causal_ablations(
    bpd_model: BPDModel,
    clean_base_model_cpu: nn.Module,
    roles: list[TransientSustainingEntry],
    detour_audit: dict[str, Any],
    val_ood_cases: list[EqCase],
    val_ood_frames: list[StepFrame],
    val_ood_tensors: dict[str, Tensor],
    certifier: LeanBatchCertifier,
    *,
    K_search: int = 16,
    caps: tuple[int, ...] = (16, 32, 64),
    seed: int = 17,
    haar_transfer_model_cpu: nn.Module | None = None,
    haar_diffs: list[SustainingCheckpointDiff] | None = None,
) -> dict[str, Any]:
    """Run permanent rank-k ablations + matched shams in Residual-A* and certify with Lean 4.19.0."""
    groups = select_ablation_groups(bpd_model, roles, detour_audit)

    raw_records: dict[str, dict[int, list[dict]]] = {}
    meta_rows: dict[str, dict[str, Any]] = {}

    # 1) Clean baselines: r=1.0 and r=1.25
    for label, r_scale in (("baseline_r1.0", 1.0), ("baseline_r1.25", 1.25)):
        raw_records[label] = run_neural_suite_multi_cap(
            clean_base_model_cpu,
            val_ood_cases,
            caps,
            certifier=certifier,
            K=K_search,
            mode="residual_astar",
            radial_scale=r_scale,
        )
        meta_rows[label] = {
            "kind": "baseline",
            "radial_scale": r_scale,
            "components": [],
            "strict_role_count": 0,
            "edit_frob_norm": 0.0,
            "offline": _eval_offline_with_detour_split(
                clean_base_model_cpu, val_ood_tensors, val_ood_frames, K=K_search, radial_scale=r_scale
            ),
        }

    # 2) Permanent component ablations via real apply_sustaining_weight_edit (W <- W - u v^T)
    specs_by_group: dict[str, list[SustainingCheckpointDiff]] = {}
    for gname, ginfo in groups.items():
        specs, frob = _make_ablation_specs(bpd_model, ginfo["entries"])
        specs_by_group[gname] = specs
        edited = copy.deepcopy(clean_base_model_cpu).cpu().eval()
        apply_sustaining_weight_edit(edited, bpd_model, specs, interpolation=1.0)
        raw_records[gname] = run_neural_suite_multi_cap(
            edited,
            val_ood_cases,
            caps,
            certifier=certifier,
            K=K_search,
            mode="residual_astar",
            radial_scale=1.0,
        )
        meta_rows[gname] = {
            "kind": ginfo["kind"],
            "radial_scale": 1.0,
            "components": [f"{m}:c{c}" for m, c, _ in ginfo["entries"]],
            "strict_role_count": ginfo["strict_role_count"],
            "requested_k": ginfo["requested_k"],
            "edit_frob_norm": round(frob, 5),
            "offline": _eval_offline_with_detour_split(
                edited, val_ood_tensors, val_ood_frames, K=K_search, radial_scale=1.0
            ),
        }

    # 3) Norm-matched random-direction sham controls via apply_norm_matched_sham_weight_edit
    sham_targets = [
        ("sham_matched_sustaining_k2", "sustaining_top2"),
        ("sham_matched_sustaining_k4", "sustaining_top4"),
        ("sham_matched_detour_k4", "detour_selective_top4"),
    ]
    sham_seeds = (seed + 101, seed + 202, seed + 303)
    sham_seed_map: dict[str, list[str]] = {}
    for sham_group_name, ref_group in sham_targets:
        specs = specs_by_group[ref_group]
        ref_frob = meta_rows[ref_group]["edit_frob_norm"]
        sham_seed_map[sham_group_name] = []
        for s_idx, sh_seed in enumerate(sham_seeds):
            sub_key = f"{sham_group_name}_s{s_idx}"
            sham_seed_map[sham_group_name].append(sub_key)
            sham_m = copy.deepcopy(clean_base_model_cpu).cpu().eval()
            apply_norm_matched_sham_weight_edit(sham_m, bpd_model, specs, seed=sh_seed)
            raw_records[sub_key] = run_neural_suite_multi_cap(
                sham_m,
                val_ood_cases,
                caps,
                certifier=certifier,
                K=K_search,
                mode="residual_astar",
                radial_scale=1.0,
            )
            meta_rows[sub_key] = {
                "kind": "norm_matched_sham",
                "matched_to": ref_group,
                "sham_seed": sh_seed,
                "components": meta_rows[ref_group]["components"],
                "edit_frob_norm": ref_frob,
                "offline": _eval_offline_with_detour_split(
                    sham_m, val_ood_tensors, val_ood_frames, K=K_search, radial_scale=1.0
                ),
            }

    # 4) Optional Gate-B4 sustaining transfer edit on Haar-Loop (s17)
    haar_transfer_keys: list[str] = []
    if haar_transfer_model_cpu is not None and haar_diffs:
        top_h = haar_diffs[:4]
        for h_label, mode_tag in (
            ("haar_s17_unchanged", "base"),
            ("haar_s17_sustaining_transfer_k4", "transfer"),
            ("haar_s17_sustaining_sham_k4", "sham"),
        ):
            haar_transfer_keys.append(h_label)
            hm = copy.deepcopy(haar_transfer_model_cpu).cpu().eval()
            if mode_tag == "transfer":
                apply_sustaining_weight_edit(hm, bpd_model, top_h, interpolation=1.0)
            elif mode_tag == "sham":
                apply_norm_matched_sham_weight_edit(hm, bpd_model, top_h, seed=seed + 777)
            raw_records[h_label] = run_neural_suite_multi_cap(
                hm,
                val_ood_cases,
                caps,
                certifier=certifier,
                K=K_search,
                mode="residual_astar",
                radial_scale=1.0,
            )
            meta_rows[h_label] = {
                "kind": f"haar_transfer_{mode_tag}",
                "components": [f"{d.module}:c{d.component}" for d in top_h],
                "offline": _eval_offline_with_detour_split(
                    hm, val_ood_tensors, val_ood_frames, K=K_search, radial_scale=1.0
                ),
            }

    # 5) Single-subprocess native Lean 4.19.0 certification of EVERY unique found proof!
    lean_receipt = certifier.certify_all_standalone(filename="bpd_arm1b_causal_cert.lean", timeout=300)
    # Normalize portable path string inside receipt to point to bpd_arm1b
    lean_receipt["lean_file"] = "$LCGRT_V3_RUN_ROOT/bpd_arm1b/lean_cert/bpd_arm1b_causal_cert.lean"
    lean_receipt["log_file"] = "$LCGRT_V3_RUN_ROOT/bpd_arm1b/lean_cert/bpd_arm1b_causal_cert.log"

    results_by_condition: dict[str, dict[str, Any]] = {}
    for cond, cap_recs in raw_records.items():
        cert_by_cap = {str(c): summarize_certified_records(recs, certifier) for c, recs in cap_recs.items()}
        solved_roots_64 = sorted(
            r["root"]
            for r in cap_recs[64]
            if r["found"] and r["cert_key"] and certifier.is_verified(r["cert_key"])
        )
        results_by_condition[cond] = {
            **meta_rows[cond],
            "val_ood_search": cert_by_cap,
            "solved_roots_64": solved_roots_64,
        }

    # Aggregate 3-seed sham controls cleanly
    sham_aggregates: dict[str, dict[str, Any]] = {}
    for sham_group_name, sub_keys in sham_seed_map.items():
        c64 = [results_by_condition[sk]["val_ood_search"]["64"]["certified_closures"] for sk in sub_keys]
        c32 = [results_by_condition[sk]["val_ood_search"]["32"]["certified_closures"] for sk in sub_keys]
        accs = [results_by_condition[sk]["offline"]["val_ood_acc"] for sk in sub_keys]
        det_accs = [results_by_condition[sk]["offline"]["val_ood_pure_detour_acc"] for sk in sub_keys]
        ham_accs = [results_by_condition[sk]["offline"]["val_ood_pure_hamming_acc"] for sk in sub_keys]
        maes = [results_by_condition[sk]["offline"]["val_ood_dist_mae"] for sk in sub_keys]
        sham_aggregates[sham_group_name] = {
            "matched_to": meta_rows[sub_keys[0]]["matched_to"],
            "edit_frob_norm": meta_rows[sub_keys[0]]["edit_frob_norm"],
            "n_seeds": len(sub_keys),
            "per_seed_cert_64": c64,
            "mean_cert_64": round(float(np.mean(c64)), 2),
            "mean_cert_32": round(float(np.mean(c32)), 2),
            "mean_val_ood_acc": round(float(np.mean(accs)), 4),
            "mean_val_ood_pure_detour_acc": round(float(np.mean(det_accs)), 4),
            "mean_val_ood_pure_hamming_acc": round(float(np.mean(ham_accs)), 4),
            "mean_val_ood_dist_mae": round(float(np.mean(maes)), 4),
        }

    r10_set = set(results_by_condition["baseline_r1.0"]["solved_roots_64"])
    r125_set = set(results_by_condition["baseline_r1.25"]["solved_roots_64"])
    extra_solved_by_r125 = sorted(r125_set - r10_set)
    lost_by_r125 = sorted(r10_set - r125_set)

    return {
        "K_search": K_search,
        "lean_certification": lean_receipt,
        "conditions": results_by_condition,
        "sham_aggregates": sham_aggregates,
        "radial_dial_theorem_diff": {
            "r10_certified_64": len(r10_set),
            "r125_certified_64": len(r125_set),
            "gained_roots": extra_solved_by_r125,
            "lost_roots": lost_by_r125,
        },
        "haar_transfer_keys": haar_transfer_keys,
    }


# ---------------------------------------------------------------------------
# 6. Sustaining Checkpoint Diffs (Cross-Seed & Identity-vs-Haar)
# ---------------------------------------------------------------------------

def run_checkpoint_diff_analysis(
    bpd_ref: BPDModel,
    roles_ref: list[TransientSustainingEntry],
    target_model: nn.Module,
    label: str,
) -> tuple[list[SustainingCheckpointDiff], dict[str, Any]]:
    """Run authentic ``rank_sustaining_checkpoint_diffs`` and compute alignment stats."""
    diffs = rank_sustaining_checkpoint_diffs(bpd_ref, target_model, roles_ref)
    if not diffs:
        return diffs, {
            "label": label,
            "n_sustaining": 0,
            "mean_abs_coeff_gap": 0.0,
            "coeff_cosine": 0.0,
            "same_sign_fraction": 0.0,
            "top_diffs": [],
        }

    refs = np.array([d.coeff_reference for d in diffs], dtype=np.float64)
    tgts = np.array([d.coeff_target for d in diffs], dtype=np.float64)
    gaps = np.array([abs(d.coeff_gap) for d in diffs], dtype=np.float64)
    denom = float(np.linalg.norm(refs) * np.linalg.norm(tgts))
    cos = float(np.dot(refs, tgts) / denom) if denom > 1e-12 else 0.0
    same_sign = float(np.mean(np.sign(refs) == np.sign(tgts)))

    return diffs, {
        "label": label,
        "n_sustaining": len(diffs),
        "mean_coeff_ref": round(float(refs.mean()), 4),
        "mean_coeff_tgt": round(float(tgts.mean()), 4),
        "mean_abs_coeff_gap": round(float(gaps.mean()), 4),
        "max_abs_coeff_gap": round(float(gaps.max()), 4),
        "coeff_cosine": round(cos, 4),
        "same_sign_fraction": round(same_sign, 4),
        "top_diffs": [
            {
                "module": d.module,
                "component": d.component,
                "coeff_reference": round(d.coeff_reference, 4),
                "coeff_target": round(d.coeff_target, 4),
                "coeff_gap": round(d.coeff_gap, 4),
                "net_sustaining_importance": round(d.net_sustaining_importance, 6),
                "priority_score": round(d.priority_score, 6),
            }
            for d in diffs[:10]
        ],
    }

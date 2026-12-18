"""Authentic BPD Mechanistic Interpretability Analysis Suite for Arm 3B (Mathlib).

Uses real `mechinterp.bpd` primitives throughout:
  - `BPDModel`, `BPDTrainer`, `train_ci_heads_on_frozen_components`
  - `evaluate_pgd_stability_curve`, `evaluate_component_null_report`
  - `extract_schedule`, `classify_transient_sustaining`
  - `compute_transition_operator`, `compose_interventional_path`
  - `rank_sustaining_checkpoint_diffs`, `apply_sustaining_weight_edit`,
    `apply_norm_matched_sham_weight_edit`
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import replace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from lcgrt_v3.arm3b_mathlib_local_v2.data_graph import (
    CAND_SRC_GLOBAL,
    CAND_SRC_INFILE,
    CAND_SRC_LOCAL,
    FAM_TO_ID,
    GraphBatchArrays,
    NODE_TYPE_GLOBAL,
    NODE_TYPE_HYP,
    NODE_TYPE_INFILE,
    NODE_TYPE_INST,
    NODE_TYPE_PAD,
    NODE_TYPE_TARGET,
    NUM_FAMILIES,
    TACTIC_FAMILIES,
)
from lcgrt_v3.arm3b_mathlib_local_v2.models import LCGRTv3LoopReasoner
from lcgrt_v3.arm3b_mathlib_local_v2.steering import compute_eval_metrics, predict_dataset
from .adapter import (
    Arm3BBPDAdapter,
    Arm3BBatch,
    batch_from_dataset,
    calibrate_ood_pass_means,
    default_arm3b_c_per_module,
    ensure_bpd_on_path,
)

PROVENANCE_FEATURES: tuple[str, ...] = (
    "local_hyp_pos",
    "infile_pos",
    "global_pos",
    "hard_multihop",
    "infile_vs_local",
    "global_vs_local",
)
TARGET_TACTIC_FAMILIES: tuple[str, ...] = (
    "simp_auto",
    "simp_prem",
    "rw",
    "exact_apply",
    "arith_alg",
    "instance_prop",
    "structural",
)


# ---------------------------------------------------------------------------
# Statistical Helpers (Exact AUROC, Cohen's d, Spearman Rank Correlation)
# ---------------------------------------------------------------------------

def cohens_d(pos_vals: np.ndarray, neg_vals: np.ndarray, eps: float = 1e-8) -> float:
    p = np.asarray(pos_vals, dtype=np.float64)
    n = np.asarray(neg_vals, dtype=np.float64)
    if p.size < 2 or n.size < 2:
        return 0.0
    vp = float(np.var(p, ddof=1))
    vn = float(np.var(n, ddof=1))
    pooled = math.sqrt(((p.size - 1) * vp + (n.size - 1) * vn) / max(1, p.size + n.size - 2))
    if pooled < eps:
        return 0.0
    return float((np.mean(p) - np.mean(n)) / pooled)


def exact_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact Mann-Whitney U AUROC with tie-averaged ranks."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty_like(s_sorted, dtype=np.float64)
    i = 0
    m = s_sorted.size
    while i < m:
        j = i + 1
        while j < m and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_r
        i = j
    inv = np.empty_like(ranks)
    inv[order] = ranks
    sum_pos = float(inv[y].sum())
    u = sum_pos - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if x.size < 3 or y.size != x.size:
        return 0.0

    def _rank(v: np.ndarray) -> np.ndarray:
        ord_i = np.argsort(v, kind="mergesort")
        vs = v[ord_i]
        r = np.empty_like(vs)
        i = 0
        m = vs.size
        while i < m:
            j = i + 1
            while j < m and vs[j] == vs[i]:
                j += 1
            r[i:j] = 0.5 * (i + 1 + j)
            i = j
        out = np.empty_like(r)
        out[ord_i] = r
        return out

    rx, ry = _rank(x), _rank(y)
    rx -= rx.mean()
    ry -= ry.mean()
    den = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float(np.dot(rx, ry) / den) if den > 1e-12 else 0.0


# ---------------------------------------------------------------------------
# Extended Evaluation Metrics (with Local-Hyp and Global Premise Breakdown)
# ---------------------------------------------------------------------------

def compute_extended_eval_metrics(
    fam_logits: np.ndarray,
    prem_logits: np.ndarray,
    ds: GraphBatchArrays,
    *,
    orig_auto_correct: np.ndarray | None = None,
    orig_all_correct: np.ndarray | None = None,
    orig_prem_r1_correct: np.ndarray | None = None,
) -> dict[str, Any]:
    """Arm 3B metrics extended with dedicated Local-Hyp and Global premise R@1/R@4/MRR."""
    base = compute_eval_metrics(
        fam_logits,
        prem_logits,
        ds,
        orig_auto_correct=orig_auto_correct,
        orig_all_correct=orig_all_correct,
        orig_prem_r1_correct=orig_prem_r1_correct,
    )
    n = len(ds)
    loc_r1, loc_r4, loc_mrr = [], [], []
    glb_r1, glb_r4, glb_mrr = [], [], []
    for i in range(n):
        valid_idx = np.flatnonzero(ds.cand_mask[i])
        if valid_idx.size == 0:
            continue
        sc = prem_logits[i, valid_idx]
        order = valid_idx[np.argsort(-sc)]

        pos_loc = set(np.flatnonzero((ds.y_prem[i] > 0.5) & (ds.cand_source[i] == CAND_SRC_LOCAL)).tolist())
        if pos_loc:
            loc_r1.append(float(order[0] in pos_loc))
            loc_r4.append(float(any(int(x) in pos_loc for x in order[:4])))
            rr = 0.0
            for rank, idx in enumerate(order, start=1):
                if int(idx) in pos_loc:
                    rr = 1.0 / rank
                    break
            loc_mrr.append(rr)

        pos_glb = set(np.flatnonzero((ds.y_prem[i] > 0.5) & (ds.cand_source[i] == CAND_SRC_GLOBAL)).tolist())
        if pos_glb:
            glb_r1.append(float(order[0] in pos_glb))
            glb_r4.append(float(any(int(x) in pos_glb for x in order[:4])))
            rr = 0.0
            for rank, idx in enumerate(order, start=1):
                if int(idx) in pos_glb:
                    rr = 1.0 / rank
                    break
            glb_mrr.append(rr)

    base["local_hyp_prem"] = {
        "n": len(loc_r1),
        "prem_r1": round(float(np.mean(loc_r1)), 4) if loc_r1 else 0.0,
        "prem_r4": round(float(np.mean(loc_r4)), 4) if loc_r4 else 0.0,
        "prem_mrr": round(float(np.mean(loc_mrr)), 4) if loc_mrr else 0.0,
    }
    base["global_prem"] = {
        "n": len(glb_r1),
        "prem_r1": round(float(np.mean(glb_r1)), 4) if glb_r1 else 0.0,
        "prem_r4": round(float(np.mean(glb_r4)), 4) if glb_r4 else 0.0,
        "prem_mrr": round(float(np.mean(glb_mrr)), 4) if glb_mrr else 0.0,
    }
    return base


# ---------------------------------------------------------------------------
# Batched CI Schedule Collection (Full-Dataset & Node-Type Breakdown)
# ---------------------------------------------------------------------------

@torch.no_grad()
def collect_dataset_ci_schedules(
    bpd_model,
    ci_net,
    adapter: Arm3BBPDAdapter,
    ds: GraphBatchArrays,
    *,
    n_passes: int = 6,
    batch_size: int = 64,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Collect pass-indexed CI activations `g_{b, tau, p, c}` across an entire dataset in small chunks."""
    ensure_bpd_on_path()
    from mechinterp.bpd.analysis import extract_schedule
    from mechinterp.bpd.ci import CIOutputs
    from mechinterp.bpd.components import RolloutTrajectory

    dev = torch.device(device)
    n_total = len(ds)
    mod_order = list(bpd_model.module_order)

    lower_chunks: dict[str, list[Tensor]] = {m: [] for m in mod_order}
    valid_pool_chunks: list[Tensor] = []
    node_type_pools: dict[str, list[Tensor]] = {
        k: [] for k in ("target", "hyp", "inst", "infile", "global")
    }
    node_type_has: dict[str, list[np.ndarray]] = {
        k: [] for k in ("target", "hyp", "inst", "infile", "global")
    }
    nt_map = {
        "target": NODE_TYPE_TARGET,
        "hyp": NODE_TYPE_HYP,
        "inst": NODE_TYPE_INST,
        "infile": NODE_TYPE_INFILE,
        "global": NODE_TYPE_GLOBAL,
    }

    for start in range(0, n_total, batch_size):
        end = min(n_total, start + batch_size)
        idx = np.arange(start, end)
        batch = batch_from_dataset(ds, idx, device=dev)
        with bpd_model.target_capture(pass_offset=0, update_means=False, detach_inputs=True):
            ro, bs, vis, prm = adapter.rollout(batch, n_passes, 0, None)
        mod_in = bpd_model.collect_recorded_inputs(expected_passes=n_passes)
        traj = RolloutTrajectory(
            readouts=ro,
            boundary_states=bs,
            module_inputs=mod_in,
            visible_states=vis,
            prompt_features=prm,
        )
        ci_out = ci_net.forward_trajectory(traj, pass_offset=0)
        cat_g = torch.cat([ci_out.lower_leaky[m].detach().float().cpu() for m in mod_order], dim=-1)
        # cat_g: [b, T, P, C_total]
        for m in mod_order:
            lower_chunks[m].append(ci_out.lower_leaky[m].detach().float().cpu())

        nt_cpu = batch.node_types.detach().cpu()  # [b, P]
        valid_mask = (nt_cpu != NODE_TYPE_PAD).float()  # [b, P]
        vm = valid_mask[:, None, :, None]
        valid_mean = (cat_g * vm).sum(dim=2) / vm.sum(dim=2).clamp(min=1.0)  # [b, T, C_total]
        valid_pool_chunks.append(valid_mean)

        for nt_name, nt_code in nt_map.items():
            m_nt = (nt_cpu == nt_code)  # [b, P]
            has = m_nt.any(dim=1).numpy()
            m_f = m_nt.float()[:, None, :, None]
            pooled = (cat_g * m_f).sum(dim=2) / m_f.sum(dim=2).clamp(min=1.0)
            node_type_pools[nt_name].append(pooled)
            node_type_has[nt_name].append(has)

    full_lower = {m: torch.cat(lower_chunks[m], dim=0) for m in mod_order}
    dummy_ci = CIOutputs(lower_leaky=full_lower, upper_leaky=full_lower, pre_sigmoid=full_lower)
    sched_report = extract_schedule(dummy_ci, position_pool="mean")

    return {
        "sched_report": sched_report,
        "per_input_valid": torch.cat(valid_pool_chunks, dim=0).numpy(),  # [M, T, C_total]
        "node_type_pools": {k: torch.cat(v, dim=0).numpy() for k, v in node_type_pools.items()},
        "node_type_has": {k: np.concatenate(v, axis=0) for k, v in node_type_has.items()},
    }


@torch.no_grad()
def evaluate_ci_net_on_batch(
    bpd_model,
    ci_net,
    adapter: Arm3BBPDAdapter,
    eval_batch: Arm3BBatch,
    *,
    n_passes: int,
    pass_tolerances: dict[int, float] | None = None,
    state_boundary_weight: float = 1.0,
    readout_policy: str = "readout_only",
) -> dict[str, float]:
    """Evaluate a `TiedCINetwork` deterministically on `eval_batch` at arbitrary `n_passes`."""
    ensure_bpd_on_path()
    from mechinterp.bpd.ci import active_component_budget
    from mechinterp.bpd.components import RolloutTrajectory
    from mechinterp.bpd.losses import (
        deterministic_ci_schedules,
        kl_divergence_logits,
        trajectory_recon_loss,
    )

    with bpd_model.target_capture(pass_offset=0, detach_inputs=True):
        e_ro, e_bs, e_vis, e_prm = adapter.rollout(eval_batch, n_passes, 0, None)
    e_in = bpd_model.collect_recorded_inputs(expected_passes=n_passes)
    e_clean = RolloutTrajectory(
        readouts=e_ro,
        boundary_states=e_bs,
        module_inputs=e_in,
        visible_states=e_vis,
        prompt_features=e_prm,
    )
    e_ci = ci_net.forward_trajectory(e_clean, pass_offset=0)
    e_sched = deterministic_ci_schedules(e_ci.lower_leaky, delta_value=0.0)
    with bpd_model.masked_components(e_sched, pass_offset=0):
        m_ro, m_bs, m_vis, m_prm = adapter.rollout(eval_batch, n_passes, 0, None)
    e_pred = RolloutTrajectory(
        readouts=m_ro,
        boundary_states=m_bs,
        module_inputs={},
        visible_states=m_vis,
        prompt_features=m_prm,
    )
    e_rec, per_pass = trajectory_recon_loss(
        e_pred,
        e_clean,
        pass_tolerances=pass_tolerances,
        state_boundary_weight=state_boundary_weight,
        readout_policy=readout_policy,  # type: ignore[arg-type]
    )
    f_tau = max(e_clean.readouts.keys())
    final_kl = float(kl_divergence_logits(e_pred.readouts[f_tau], e_clean.readouts[f_tau]).item())
    # Split final KL into family vs premise components explicitly
    fam_kl = float(
        kl_divergence_logits(
            e_pred.readouts[f_tau][:, 0:1, :NUM_FAMILIES],
            e_clean.readouts[f_tau][:, 0:1, :NUM_FAMILIES],
        ).item()
    )
    prem_kl = float(
        kl_divergence_logits(
            e_pred.readouts[f_tau][:, 1:2, :],
            e_clean.readouts[f_tau][:, 1:2, :],
        ).item()
    )
    bud = active_component_budget(e_ci)
    out = {
        "recon_loss": float(e_rec.item()),
        "final_kl": final_kl,
        "final_fam_kl": fam_kl,
        "final_prem_kl": prem_kl,
        **bud,
    }
    for tau, val in per_pass.items():
        out[f"pass_{tau}_loss"] = float(val)
    return out


# ---------------------------------------------------------------------------
# Role Threshold Sensitivity Helper (Exact Formula from mechinterp.bpd.analysis)
# ---------------------------------------------------------------------------

def summarize_roles_at_thresholds(
    roles,
    *,
    n_passes: int,
    n_rotations: int,
    min_effect: float,
    sustain_ratio: float,
    recovery_ratio: float = 0.35,
) -> dict[str, int]:
    """Re-evaluate exact `classify_transient_sustaining` decision rule at alternative thresholds."""
    counts = {"transient": 0, "sustaining": 0, "bottleneck": 0, "inert": 0}
    for e in roles:
        is_transient = (
            n_passes > 1
            and e.raw_max_single_traj >= min_effect
            and e.raw_max_single_final <= max(min_effect, recovery_ratio * e.raw_max_single_traj)
            and e.raw_all_pass_final <= max(min_effect, recovery_ratio * e.raw_max_single_traj)
        )
        is_sustaining = (
            n_passes > 1
            and e.raw_all_pass_final >= min_effect
            and e.sustain_amplification >= sustain_ratio
            and (n_rotations == 0 or e.net_all_pass_final > 0.0)
        )
        if is_transient:
            counts["transient"] += 1
        elif is_sustaining:
            counts["sustaining"] += 1
        elif e.raw_max_single_final >= min_effect or e.raw_all_pass_final >= min_effect:
            counts["bottleneck"] += 1
        else:
            counts["inert"] += 1
    return counts


# ---------------------------------------------------------------------------
# Step 2 + 3A: Authentic BPD Training, CI Gaps, OOD Generalization, Taxonomy
# ---------------------------------------------------------------------------

def train_and_audit_bpd_model(
    model: LCGRTv3LoopReasoner,
    train_ds: GraphBatchArrays,
    val_ds: GraphBatchArrays,
    *,
    label: str,
    n_passes: int = 6,
    ood_passes: int = 12,
    c_per_mod: int = 16,
    n_steps: int = 160,
    ci_head_steps: int = 100,
    batch_size: int = 24,
    eval_val_n: int = 96,
    coeff_level: float = 1e-3,
    coeff_switch: float = 3e-4,
    n_rotations_classify: int = 4,
    n_rotations_null_audit: int = 31,
    min_effect: float = 1e-3,
    sustain_ratio: float = 1.5,
    recovery_ratio: float = 0.35,
    device: str = "cpu",
    seed: int = 17,
) -> dict[str, Any]:
    """Run authentic `BPDTrainer` + CI variants (Clock/Visible Gaps) + OOD `n_passes=12` + Taxonomy."""
    ensure_bpd_on_path()
    from mechinterp.bpd.adversary import evaluate_pgd_stability_curve
    from mechinterp.bpd.analysis import classify_transient_sustaining
    from mechinterp.bpd.ci import compute_ci_variant_gaps
    from mechinterp.bpd.components import BPDModel, RolloutTrajectory
    from mechinterp.bpd.config import (
        AblationConfig,
        AdversaryConfig,
        BPDConfig,
        CIConfig,
        MinimalityConfig,
        NullCalibrationConfig,
    )
    from mechinterp.bpd.losses import trajectory_recon_loss
    from mechinterp.bpd.nulls import evaluate_component_null_report
    from mechinterp.bpd.trainer import BPDTrainer, train_ci_heads_on_frozen_components

    t0 = time.time()
    dev = torch.device(device)
    model_copy = copy.deepcopy(model).to(dev).eval()
    adapter = Arm3BBPDAdapter(model_copy)
    c_map = default_arm3b_c_per_module(model_copy, c=c_per_mod)

    cfg = BPDConfig(
        c_per_module=c_map,
        n_passes=n_passes,
        n_steps=n_steps,
        batch_size=batch_size,
        seq_len=28,
        seed=seed,
        faithfulness_warmup_steps=40,
        faithfulness_warmup_lr=2e-3,
        main_lr=2e-3,
        coeff_faith=1e3,
        coeff_stoch=0.5,
        coeff_adv=0.5,
        readout_policy="readout_only",
        rollout_mode="hybrid",
        window_steps=min(2, max(n_passes - 1, 1)),
        closed_loop_prob=0.5,
        ci=CIConfig(
            variant="state_only",
            d_model=64,
            n_blocks=1,
            n_heads=4,
            mlp_hidden=128,
            max_passes=n_passes,
            max_seq_len=32,
            clock_dim=32,
        ),
        ablation=AblationConfig(mode="pass_mean", sphere_rescale=True),
        minimality=MinimalityConfig(
            pool_mode="max",
            coeff_level=coeff_level,
            coeff_switch=coeff_switch,
        ),
        adversary=AdversaryConfig(
            scope="shared_batch_and_pass",
            inner_steps=1,
            eval_steps_grid=(0, 2, 5, 20, 80),
        ),
        null_calibration=NullCalibrationConfig(
            use_tolerance_weights=True,
            n_rotations_train=2,
            calibrate_every=max(n_steps // 2, 20),
        ),
    )

    bpd_model = BPDModel(
        model_copy,
        c_map,
        max_passes=max(ood_passes, n_passes),
        ablation=cfg.ablation,
        init_svd=True,
    )
    trainer = BPDTrainer(
        bpd_model,
        cfg,
        adapter.rollout,
        clean_window_state_fn=adapter.sample_clean_window_state,
        visible_dim=adapter.visible_dim,
        prompt_dim=adapter.prompt_dim,
        device=dev,
    )

    rng = np.random.default_rng(seed)
    n_tr = len(train_ds)
    n_va = len(val_ds)

    # Deterministic stratified/seeded val eval batch (for closed-loop BPD eval & interventions)
    val_eval_idx = rng.choice(n_va, size=min(eval_val_n, n_va), replace=False)
    val_eval_idx.sort()
    val_eval_batch = adapter.make_batch_with_clean_cache(
        batch_from_dataset(val_ds, val_eval_idx, device=dev), n_passes
    )

    cal_tr_idx = rng.choice(n_tr, size=min(64, n_tr), replace=False)
    cal_tr_batch = adapter.make_batch_with_clean_cache(
        batch_from_dataset(train_ds, cal_tr_idx, device=dev), n_passes
    )

    warm_faith = trainer.run_faithfulness_warmup()
    pass_tolerances = trainer.calibrate_baselines(cal_tr_batch)
    print(
        f"[BPD | {label}] warmup faith={warm_faith:.3e}, "
        f"pass_tols={[round(pass_tolerances[t], 5) for t in range(n_passes)]}",
        flush=True,
    )

    mode_counts = {"closed_loop": 0, "clean_window": 0}
    train_log: list[dict[str, Any]] = []
    for step in range(n_steps):
        b_idx = rng.integers(0, n_tr, size=batch_size)
        b_raw = batch_from_dataset(train_ds, b_idx, device=dev)
        b_cached = adapter.make_batch_with_clean_cache(b_raw, n_passes)
        sm = trainer.train_step(b_cached, step)
        mode_counts[sm.mode] = mode_counts.get(sm.mode, 0) + 1
        if step in {0, n_steps // 4, n_steps // 2, (3 * n_steps) // 4, n_steps - 1}:
            entry = {
                "step": step,
                "mode": sm.mode,
                "total_loss": round(sm.total_loss, 5),
                "faith_loss": round(sm.faith_loss, 6),
                "min_loss": round(sm.min_loss, 5),
                "switch_loss": round(sm.switch_loss, 5),
                "stoch_loss": round(sm.stoch_loss, 5),
                "adv_loss": round(sm.adv_loss, 5),
                "active_per_pass": round(sm.active_per_pass, 2),
            }
            train_log.append(entry)
            print(
                f"[BPD | {label} | step {step:3d}/{n_steps}] "
                f"tot={sm.total_loss:.4f} faith={sm.faith_loss:.2e} stoch={sm.stoch_loss:.4f} "
                f"adv={sm.adv_loss:.4f} active={sm.active_per_pass:.1f}/64",
                flush=True,
            )

    eval_t6_metrics, ci_out_eval, clean_traj_eval = trainer.evaluate(val_eval_batch, n_passes=n_passes)
    eval_t6_detail = evaluate_ci_net_on_batch(
        bpd_model,
        trainer.ci_net,
        adapter,
        val_eval_batch,
        n_passes=n_passes,
        pass_tolerances=trainer.pass_tolerances,
        state_boundary_weight=cfg.state_boundary_weight,
        readout_policy=cfg.readout_policy,
    )

    # PGD adversary stability audit (shared_batch_and_pass vs per_pass)
    def _eval_sched_loss(sched):
        tr = trainer.run_masked_rollout(val_eval_batch, sched, n_passes=n_passes)
        l_rec, _ = trajectory_recon_loss(
            tr,
            clean_traj_eval,
            pass_tolerances=trainer.pass_tolerances,
            state_boundary_weight=cfg.state_boundary_weight,
            readout_policy=cfg.readout_policy,
        )
        return l_rec

    pgd_shared = evaluate_pgd_stability_curve(
        ci_out_eval.lower_leaky,
        c_map,
        _eval_sched_loss,
        scope="shared_batch_and_pass",
        steps_grid=(0, 2, 5, 20, 80),
        seed=seed,
    )
    pgd_per_pass = evaluate_pgd_stability_curve(
        ci_out_eval.lower_leaky,
        c_map,
        _eval_sched_loss,
        scope="per_pass",
        steps_grid=(0, 2, 5, 20, 80),
        seed=seed,
    )

    # Train 3 frozen-component CI variants (`state_only`, `state_plus_clock`, `visible_only`)
    ci_cfg = BPDConfig(
        c_per_module=c_map,
        n_passes=n_passes,
        n_steps=ci_head_steps,
        batch_size=batch_size,
        seq_len=28,
        seed=seed,
        main_lr=2e-3,
        readout_policy="readout_only",
        ci=cfg.ci,
        ablation=cfg.ablation,
        minimality=cfg.minimality,
    )
    ci_rng = np.random.default_rng(seed + 4242)

    def _ci_batch_fn(_step_idx: int) -> Arm3BBatch:
        b_idx = ci_rng.integers(0, n_tr, size=batch_size)
        return batch_from_dataset(train_ds, b_idx, device=dev)

    trained_ci_variants, ci_variant_metrics_t6, ci_gaps_t6 = train_ci_heads_on_frozen_components(
        bpd_model,
        ci_cfg,
        adapter.rollout,
        _ci_batch_fn,
        val_eval_batch,
        visible_dim=adapter.visible_dim,
        prompt_dim=adapter.prompt_dim,
        pass_tolerances=trainer.pass_tolerances,
        device=dev,
    )
    # Enrich T=6 variant metrics with fam/prem final KL
    ci_variant_metrics_t6_rich: dict[str, dict[str, float]] = {}
    for vname, vnet in trained_ci_variants.items():
        ci_variant_metrics_t6_rich[vname] = evaluate_ci_net_on_batch(
            bpd_model,
            vnet,
            adapter,
            val_eval_batch,
            n_passes=n_passes,
            pass_tolerances=trainer.pass_tolerances,
            state_boundary_weight=cfg.state_boundary_weight,
            readout_policy=cfg.readout_policy,
        )
    ci_gaps_t6_rich = compute_ci_variant_gaps(ci_variant_metrics_t6_rich)
    print(
        f"[BPD | {label} | T={n_passes}] ClockGap={ci_gaps_t6['clock_gap_recon']:+.5f}, "
        f"VisibleGap={ci_gaps_t6['visible_gap_recon']:+.5f} "
        f"(st={ci_variant_metrics_t6['state_only']['recon_loss']:.5f}, "
        f"clk={ci_variant_metrics_t6['state_plus_clock']['recon_loss']:.5f}, "
        f"vis={ci_variant_metrics_t6['visible_only']['recon_loss']:.5f})",
        flush=True,
    )

    # Zero-shot OOD pass generalization at `ood_passes=12` (calibrating unseen pass means on train!)
    ood_cal_batch = batch_from_dataset(train_ds, cal_tr_idx, device=dev)
    calibrate_ood_pass_means(
        bpd_model,
        adapter,
        ood_cal_batch,
        n_passes_train=n_passes,
        n_passes_ood=ood_passes,
    )
    eval_ood_main = evaluate_ci_net_on_batch(
        bpd_model,
        trainer.ci_net,
        adapter,
        val_eval_batch,
        n_passes=ood_passes,
        pass_tolerances=None,
        state_boundary_weight=cfg.state_boundary_weight,
        readout_policy=cfg.readout_policy,
    )
    ci_variant_metrics_ood: dict[str, dict[str, float]] = {}
    for vname, vnet in trained_ci_variants.items():
        ci_variant_metrics_ood[vname] = evaluate_ci_net_on_batch(
            bpd_model,
            vnet,
            adapter,
            val_eval_batch,
            n_passes=ood_passes,
            pass_tolerances=None,
            state_boundary_weight=cfg.state_boundary_weight,
            readout_policy=cfg.readout_policy,
        )
    ci_gaps_ood = compute_ci_variant_gaps(ci_variant_metrics_ood)
    print(
        f"[BPD | {label} | OOD T={ood_passes}] main recon={eval_ood_main['recon_loss']:.5f} "
        f"final_kl={eval_ood_main['final_kl']:.5f} active={eval_ood_main['mean_active_per_pass']:.1f} | "
        f"OOD ClockGap={ci_gaps_ood['clock_gap_recon']:+.5f}, "
        f"OOD VisibleGap={ci_gaps_ood['visible_gap_recon']:+.5f}",
        flush=True,
    )

    # Full-dataset temporal schedules on file-disjoint `val` (n=1200)
    val_sched_bundle = collect_dataset_ci_schedules(
        bpd_model,
        trainer.ci_net,
        adapter,
        val_ds,
        n_passes=n_passes,
        batch_size=64,
        device=dev,
    )
    sched_rep = val_sched_bundle["sched_report"]

    # Transient vs. Sustaining classification across ALL 64 components (`n_rotations=4`)
    def _plain_rollout_t6() -> RolloutTrajectory:
        ro, bs, vis, prm = adapter.rollout(val_eval_batch, n_passes, 0, None)
        return RolloutTrajectory(
            readouts=ro,
            boundary_states=bs,
            module_inputs=clean_traj_eval.module_inputs,
            visible_states=vis,
            prompt_features=prm,
        )

    roles = classify_transient_sustaining(
        bpd_model,
        clean_traj_eval,
        _plain_rollout_t6,
        components_by_module=None,  # ALL 4 * 16 = 64 components
        min_effect=min_effect,
        sustain_ratio=sustain_ratio,
        recovery_ratio=recovery_ratio,
        n_rotations=n_rotations_classify,
        ablation_mode="ablate",
        seed=seed,
    )
    role_counts_primary = {
        r: sum(1 for e in roles if e.role == r)
        for r in ("transient", "sustaining", "bottleneck", "inert")
    }
    role_counts_strict = summarize_roles_at_thresholds(
        roles,
        n_passes=n_passes,
        n_rotations=n_rotations_classify,
        min_effect=1e-2,
        sustain_ratio=2.0,
        recovery_ratio=0.35,
    )
    role_counts_sensitive = summarize_roles_at_thresholds(
        roles,
        n_passes=n_passes,
        n_rotations=n_rotations_classify,
        min_effect=1e-4,
        sustain_ratio=1.25,
        recovery_ratio=0.35,
    )
    print(
        f"[BPD | {label} | Roles (min_eff={min_effect}, ratio={sustain_ratio})] "
        f"{role_counts_primary} | strict(1e-2,2.0)={role_counts_strict} | sens(1e-4,1.25)={role_counts_sensitive}",
        flush=True,
    )

    # Detailed Holm-corrected Haar rotation null audit on top-2 components per module
    top2_by_mod: dict[str, list[int]] = {}
    for mod in bpd_model.module_order:
        mod_entries = [e for e in roles if e.module == mod]
        mod_entries.sort(key=lambda e: -e.raw_all_pass_final)
        top2_by_mod[mod] = [e.component for e in mod_entries[:2]]

    null_report = evaluate_component_null_report(
        bpd_model,
        clean_traj_eval,
        _plain_rollout_t6,
        components_by_module=top2_by_mod,
        passes=[0, n_passes - 1],
        include_all_pass=True,
        n_rotations=n_rotations_null_audit,
        seed=seed,
    )

    # Serialize per-component schedule + role table
    role_map = {(e.module, e.component): e for e in roles}
    comp_table: list[dict[str, Any]] = []
    for idx_k, key in enumerate(sched_rep.keys):
        re_ent = role_map[(key.module, key.component)]
        w_wrap = bpd_model.wrappers[key.module]
        frob_norm = float(
            (w_wrap.V[:, key.component].detach().float().norm()
             * w_wrap.U[key.component, :].detach().float().norm()).item()
        )
        comp_table.append({
            "global_idx": idx_k,
            "module": key.module,
            "component": key.component,
            "role": re_ent.role,
            "duty_cycle": round(float(sched_rep.duty_cycle[idx_k].item()), 4),
            "center_of_mass_pass": round(float(sched_rep.center_of_mass_pass[idx_k].item()), 4),
            "temporal_entropy": round(float(sched_rep.temporal_entropy[idx_k].item()), 4),
            "switch_rate": round(float(sched_rep.switch_rate[idx_k].item()), 4),
            "is_stationary": bool(sched_rep.is_stationary[idx_k].item()),
            "mean_pass_profile": [
                round(float(sched_rep.mean_schedule[t, idx_k].item()), 4) for t in range(n_passes)
            ],
            "rank1_frob_norm": round(frob_norm, 4),
            "raw_max_single_traj": round(float(re_ent.raw_max_single_traj), 6),
            "raw_max_single_final": round(float(re_ent.raw_max_single_final), 6),
            "raw_all_pass_final": round(float(re_ent.raw_all_pass_final), 6),
            "null_all_pass_final": round(float(re_ent.null_all_pass_final), 6),
            "net_all_pass_final": round(float(re_ent.net_all_pass_final), 6),
            "sustain_amplification": round(float(re_ent.sustain_amplification), 4),
        })

    sust_entries = [e for e in roles if e.role == "sustaining"]
    summary_dict: dict[str, Any] = {
        "label": label,
        "spectral_audit": model.adapter.spectral_audit(),
        "n_passes_train": n_passes,
        "n_passes_ood": ood_passes,
        "c_per_mod": c_per_mod,
        "total_components": int(bpd_model.total_components()),
        "n_steps": n_steps,
        "ci_head_steps": ci_head_steps,
        "batch_size": batch_size,
        "eval_val_n": int(val_eval_idx.size),
        "coeff_level": coeff_level,
        "coeff_switch": coeff_switch,
        "elapsed_seconds": round(time.time() - t0, 2),
        "warmup_faith_loss": round(float(warm_faith), 6),
        "rollout_mode_counts": mode_counts,
        "pass_tolerances": {str(k): round(float(v), 6) for k, v in pass_tolerances.items()},
        "train_log": train_log,
        "eval_t6": {k: round(float(v), 6) for k, v in eval_t6_detail.items()},
        "eval_t6_trainer": {k: round(float(v), 6) for k, v in eval_t6_metrics.items()},
        "eval_ood_t12_main": {k: round(float(v), 6) for k, v in eval_ood_main.items()},
        "ci_variants_t6": {
            vn: {k: round(float(v), 6) for k, v in vm.items()}
            for vn, vm in ci_variant_metrics_t6_rich.items()
        },
        "ci_gaps_t6": {k: round(float(v), 6) for k, v in ci_gaps_t6_rich.items()},
        "ci_variants_ood_t12": {
            vn: {k: round(float(v), 6) for k, v in vm.items()}
            for vn, vm in ci_variant_metrics_ood.items()
        },
        "ci_gaps_ood_t12": {k: round(float(v), 6) for k, v in ci_gaps_ood.items()},
        "pgd_stability": {
            "shared_batch_and_pass": {str(k): round(float(v), 6) for k, v in pgd_shared.loss_by_steps.items()},
            "shared_amplification": round(float(pgd_shared.amplification_ratio), 4),
            "per_pass_resonant": {str(k): round(float(v), 6) for k, v in pgd_per_pass.loss_by_steps.items()},
            "per_pass_amplification": round(float(pgd_per_pass.amplification_ratio), 4),
        },
        "schedule_summary_val1200": {
            "mean_duty_cycle": round(float(sched_rep.duty_cycle.mean().item()), 4),
            "active_gt_0p1_count": int((sched_rep.duty_cycle > 0.1).sum().item()),
            "active_gt_0p5_count": int((sched_rep.duty_cycle > 0.5).sum().item()),
            "stationary_count": int(sched_rep.is_stationary.sum().item()),
            "stationary_fraction": round(float(sched_rep.is_stationary.float().mean().item()), 4),
            "mean_center_of_mass_pass": round(float(sched_rep.center_of_mass_pass.mean().item()), 4),
            "mean_temporal_entropy": round(float(sched_rep.temporal_entropy.mean().item()), 4),
            "mean_switch_rate": round(float(sched_rep.switch_rate.mean().item()), 4),
            "by_module_mean_duty": {
                m: round(
                    float(
                        np.mean([
                            c["duty_cycle"] for c in comp_table if c["module"] == m
                        ])
                    ),
                    4,
                )
                for m in bpd_model.module_order
            },
        },
        "taxonomy": {
            "primary_thresholds": {
                "min_effect": min_effect,
                "sustain_ratio": sustain_ratio,
                "recovery_ratio": recovery_ratio,
                "n_rotations": n_rotations_classify,
            },
            "role_counts": role_counts_primary,
            "role_counts_strict_1e2_2p0": role_counts_strict,
            "role_counts_sensitive_1e4_1p25": role_counts_sensitive,
            "sustaining_mean_amplification": round(
                float(np.mean([e.sustain_amplification for e in sust_entries])), 4
            ) if sust_entries else 0.0,
            "sustaining_mean_net_all_pass": round(
                float(np.mean([e.net_all_pass_final for e in sust_entries])), 6
            ) if sust_entries else 0.0,
            "all_components": comp_table,
        },
        "haar_null_audit_top2_per_mod": null_report.to_dicts(),
    }

    return {
        "summary": summary_dict,
        "bpd_model": bpd_model,
        "trainer": trainer,
        "adapter": adapter,
        "roles": roles,
        "val_eval_batch": val_eval_batch,
        "clean_traj_eval": clean_traj_eval,
        "val_sched_bundle": val_sched_bundle,
    }


# ---------------------------------------------------------------------------
# Step 3B: Mathlib Functional Specialization Atlas
# ---------------------------------------------------------------------------

def _extract_feature_masks(ds: GraphBatchArrays) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return dict feature_name -> `(pos_mask, valid_universe_mask)` on `ds`."""
    n = len(ds)
    all_u = np.ones(n, dtype=bool)
    loc_pos = np.any((ds.y_prem > 0.5) & (ds.cand_source == CAND_SRC_LOCAL), axis=1)
    inf_pos = ds.has_vis_infile.astype(bool)
    glb_pos = np.any((ds.y_prem > 0.5) & (ds.cand_source == CAND_SRC_GLOBAL), axis=1)
    hard_mh = ds.is_hard_multihop.astype(bool)

    masks: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "local_hyp_pos": (loc_pos, all_u),
        "infile_pos": (inf_pos, all_u),
        "global_pos": (glb_pos, all_u),
        "hard_multihop": (hard_mh, all_u),
        "infile_vs_local": (inf_pos & (~loc_pos), (inf_pos ^ loc_pos)),
        "global_vs_local": (glb_pos & (~loc_pos), (glb_pos ^ loc_pos)),
    }
    for fam in TACTIC_FAMILIES:
        fid = FAM_TO_ID[fam]
        masks[f"fam:{fam}"] = (ds.y_fam == fid, all_u)
    return masks


def build_mathlib_specialization_atlas(
    bpd_model,
    ci_net,
    adapter: Arm3BBPDAdapter,
    val_ds: GraphBatchArrays,
    val_sched_bundle: dict[str, Any],
    roles,
    *,
    train_ds: GraphBatchArrays | None = None,
    n_passes: int = 6,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Correlate every BPD component's per-input & node-slot activation with Mathlib proof features."""
    sched_rep = val_sched_bundle["sched_report"]
    keys = sched_rep.keys
    val_g_pass = val_sched_bundle["per_input_valid"]  # [N_val, T, C]
    val_g_mean = val_g_pass.mean(axis=1)              # [N_val, C]
    n_comp = val_g_mean.shape[1]

    role_by_key = {(e.module, e.component): e for e in roles}
    val_masks = _extract_feature_masks(val_ds)

    train_g_mean: np.ndarray | None = None
    train_masks: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
    if train_ds is not None:
        tr_bundle = collect_dataset_ci_schedules(
            bpd_model,
            ci_net,
            adapter,
            train_ds,
            n_passes=n_passes,
            batch_size=64,
            device=device,
        )
        train_g_mean = tr_bundle["per_input_valid"].mean(axis=1)  # [N_tr, C]
        train_masks = _extract_feature_masks(train_ds)

    feature_atlas: dict[str, Any] = {}
    train_d_matrix: dict[str, np.ndarray] = {}
    val_d_matrix: dict[str, np.ndarray] = {}

    for fname, (pos_m, univ_m) in val_masks.items():
        idx_u = np.flatnonzero(univ_m)
        y_u = pos_m[idx_u]
        n_pos = int(y_u.sum())
        n_neg = int((~y_u).sum())
        d_val_vec = np.zeros(n_comp, dtype=np.float64)
        auc_val_vec = np.full(n_comp, 0.5, dtype=np.float64)
        d_tr_vec = np.zeros(n_comp, dtype=np.float64)
        auc_tr_vec = np.full(n_comp, 0.5, dtype=np.float64)

        comp_entries: list[dict[str, Any]] = []
        for c in range(n_comp):
            sc = val_g_mean[idx_u, c]
            dv = cohens_d(sc[y_u], sc[~y_u])
            av = exact_auroc(sc, y_u)
            d_val_vec[c] = dv
            auc_val_vec[c] = av

            dt = 0.0
            at = 0.5
            if train_g_mean is not None and train_masks is not None:
                tp, tu = train_masks[fname]
                tu_idx = np.flatnonzero(tu)
                ty = tp[tu_idx]
                tsc = train_g_mean[tu_idx, c]
                dt = cohens_d(tsc[ty], tsc[~ty])
                at = exact_auroc(tsc, ty)
                d_tr_vec[c] = dt
                auc_tr_vec[c] = at

            # Per-pass AUROC trajectory for this component
            per_pass_auc = [
                round(exact_auroc(val_g_pass[idx_u, t, c], y_u), 4)
                for t in range(n_passes)
            ]
            k_obj = keys[c]
            re_obj = role_by_key[(k_obj.module, k_obj.component)]
            comp_entries.append({
                "global_idx": c,
                "module": k_obj.module,
                "component": k_obj.component,
                "role": re_obj.role,
                "val_cohens_d": round(dv, 4),
                "val_auroc": round(av, 4),
                "train_cohens_d": round(dt, 4),
                "train_auroc": round(at, 4),
                "val_mean_pos": round(float(sc[y_u].mean()), 4) if n_pos else 0.0,
                "val_mean_neg": round(float(sc[~y_u].mean()), 4) if n_neg else 0.0,
                "duty_cycle": round(float(sched_rep.duty_cycle[c].item()), 4),
                "center_of_mass_pass": round(float(sched_rep.center_of_mass_pass[c].item()), 4),
                "per_pass_auroc": per_pass_auc,
                "peak_pass": int(np.argmax(per_pass_auc)),
            })

        val_d_matrix[fname] = d_val_vec
        train_d_matrix[fname] = d_tr_vec
        by_pos = sorted(comp_entries, key=lambda x: (-x["val_auroc"], -x["val_cohens_d"]))
        by_abs = sorted(comp_entries, key=lambda x: (-abs(x["val_cohens_d"]), -abs(x["val_auroc"] - 0.5)))

        cross_r = spearman_corr(d_tr_vec, d_val_vec) if train_g_mean is not None else None
        top5 = by_pos[:5]
        feature_atlas[fname] = {
            "val_n_pos": n_pos,
            "val_n_neg": n_neg,
            "train_val_cohens_d_spearman": round(cross_r, 4) if cross_r is not None else None,
            "best_val_auroc": top5[0]["val_auroc"] if top5 else 0.5,
            "best_val_cohens_d": top5[0]["val_cohens_d"] if top5 else 0.0,
            "top5_mean_com_pass": round(float(np.mean([x["center_of_mass_pass"] for x in top5])), 4) if top5 else 0.0,
            "top5_positive": top5,
            "top5_abs_effect": by_abs[:5],
        }

    # Node-type spatial specialization across valid nodes (`TARGET` vs `HYP` vs `INFILE` vs `GLOBAL`)
    nt_pools = val_sched_bundle["node_type_pools"]
    nt_has = val_sched_bundle["node_type_has"]
    node_slot_atlas: dict[str, Any] = {}
    for pair_name, a_nt, b_nt in (
        ("infile_minus_hyp_nodes", "infile", "hyp"),
        ("global_minus_hyp_nodes", "global", "hyp"),
        ("infile_minus_global_nodes", "infile", "global"),
        ("target_minus_hyp_nodes", "target", "hyp"),
    ):
        both = nt_has[a_nt] & nt_has[b_nt]
        ga = nt_pools[a_nt][both].mean(axis=1)  # [M_both, C]
        gb = nt_pools[b_nt][both].mean(axis=1)  # [M_both, C]
        entries_nt = []
        for c in range(n_comp):
            d_sp = cohens_d(ga[:, c], gb[:, c])
            diff_m = float((ga[:, c] - gb[:, c]).mean())
            k_obj = keys[c]
            entries_nt.append({
                "global_idx": c,
                "module": k_obj.module,
                "component": k_obj.component,
                "role": role_by_key[(k_obj.module, k_obj.component)].role,
                "cohens_d": round(d_sp, 4),
                "mean_diff": round(diff_m, 4),
                "mean_a": round(float(ga[:, c].mean()), 4),
                "mean_b": round(float(gb[:, c].mean()), 4),
                "center_of_mass_pass": round(float(sched_rep.center_of_mass_pass[c].item()), 4),
            })
        entries_nt.sort(key=lambda x: -x["cohens_d"])
        node_slot_atlas[pair_name] = {
            "n_graphs_with_both": int(both.sum()),
            "top5_positive": entries_nt[:5],
            "top5_negative": list(reversed(entries_nt[-5:])),
        }

    # Separation diagnostics: top-5 overlap (Jaccard) and Cohen's d correlation between key roles
    key_feats = [
        "local_hyp_pos",
        "infile_pos",
        "global_pos",
        "hard_multihop",
        "fam:simp_auto",
        "fam:simp_prem",
        "fam:rw",
        "fam:exact_apply",
        "fam:arith_alg",
        "fam:instance_prop",
        "fam:structural",
    ]
    top5_sets = {
        f: {x["global_idx"] for x in feature_atlas[f]["top5_positive"]}
        for f in key_feats
    }
    pairwise_jaccard: dict[str, float] = {}
    pairwise_spearman: dict[str, float] = {}
    for i, f1 in enumerate(key_feats):
        for f2 in key_feats[i + 1 :]:
            inter = len(top5_sets[f1] & top5_sets[f2])
            union = max(1, len(top5_sets[f1] | top5_sets[f2]))
            pairwise_jaccard[f"{f1}__vs__{f2}"] = round(inter / union, 4)
            pairwise_spearman[f"{f1}__vs__{f2}"] = round(
                spearman_corr(val_d_matrix[f1], val_d_matrix[f2]), 4
            )

    # Train-only active component selection for zero-peeking double-dissociation ablation!
    # Require mean train activation >= 0.05 so we don't pick dead components.
    train_active_mean = (
        train_g_mean.mean(axis=0) if train_g_mean is not None else val_g_mean.mean(axis=0)
    )
    active_cands = [c for c in range(n_comp) if train_active_mean[c] >= 0.05]
    if len(active_cands) < 8:
        active_cands = list(range(n_comp))

    src_d_inf = train_d_matrix["infile_vs_local"] if train_g_mean is not None else val_d_matrix["infile_vs_local"]
    src_d_loc = -src_d_inf  # Exact opposite contrast: local_only vs infile_only!
    # Also break ties / blend with overall `infile_pos` and `local_hyp_pos`
    src_d_inf_all = train_d_matrix["infile_pos"] if train_g_mean is not None else val_d_matrix["infile_pos"]
    src_d_loc_all = train_d_matrix["local_hyp_pos"] if train_g_mean is not None else val_d_matrix["local_hyp_pos"]

    inf_rank = sorted(
        active_cands,
        key=lambda c: -(0.6 * src_d_inf[c] + 0.4 * src_d_inf_all[c]),
    )
    loc_rank = sorted(
        active_cands,
        key=lambda c: -(0.6 * src_d_loc[c] + 0.4 * src_d_loc_all[c]),
    )

    return {
        "feature_atlas": feature_atlas,
        "node_slot_atlas": node_slot_atlas,
        "separation_summary": {
            "provenance_mean_com_pass": {
                f: feature_atlas[f]["top5_mean_com_pass"]
                for f in ("local_hyp_pos", "infile_pos", "global_pos", "hard_multihop")
            },
            "tactic_family_mean_com_pass": {
                f: feature_atlas[f"fam:{f}"]["top5_mean_com_pass"]
                for f in TARGET_TACTIC_FAMILIES
            },
            "key_provenance_jaccards": {
                k: pairwise_jaccard[k]
                for k in (
                    "local_hyp_pos__vs__infile_pos",
                    "local_hyp_pos__vs__global_pos",
                    "infile_pos__vs__global_pos",
                    "infile_pos__vs__hard_multihop",
                    "local_hyp_pos__vs__hard_multihop",
                )
            },
            "key_provenance_spearmans": {
                k: pairwise_spearman[k]
                for k in (
                    "local_hyp_pos__vs__infile_pos",
                    "local_hyp_pos__vs__global_pos",
                    "infile_pos__vs__global_pos",
                    "infile_pos__vs__hard_multihop",
                    "local_hyp_pos__vs__hard_multihop",
                )
            },
        },
        "train_selected_specialized_indices": {
            "infile_selective": [
                {"global_idx": int(c), "module": keys[c].module, "component": int(keys[c].component),
                 "train_d_infile_vs_local": round(float(src_d_inf[c]), 4),
                 "train_d_infile_pos": round(float(src_d_inf_all[c]), 4),
                 "val_d_infile_vs_local": round(float(val_d_matrix["infile_vs_local"][c]), 4),
                 "val_auroc_infile_pos": round(float(exact_auroc(val_g_mean[:, c], val_masks["infile_pos"][0])), 4)}
                for c in inf_rank[:8]
            ],
            "local_hyp_selective": [
                {"global_idx": int(c), "module": keys[c].module, "component": int(keys[c].component),
                 "train_d_local_vs_infile": round(float(src_d_loc[c]), 4),
                 "train_d_local_hyp_pos": round(float(src_d_loc_all[c]), 4),
                 "val_d_local_vs_infile": round(float(-val_d_matrix["infile_vs_local"][c]), 4),
                 "val_auroc_local_hyp_pos": round(float(exact_auroc(val_g_mean[:, c], val_masks["local_hyp_pos"][0])), 4)}
                for c in loc_rank[:8]
            ],
        },
    }


# ---------------------------------------------------------------------------
# Step 3C: Transition Operator & Interventional Path Composition
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_transition_and_mediation_circuit(
    bpd_model,
    adapter: Arm3BBPDAdapter,
    eval_batch: Arm3BBatch,
    clean_traj,
    roles,
    atlas: dict[str, Any],
    *,
    n_passes: int = 6,
) -> dict[str, Any]:
    """Run `compute_transition_operator` + `compose_interventional_path` with exact perturbed input capture."""
    ensure_bpd_on_path()
    from mechinterp.bpd.analysis import (
        ComponentKey,
        compose_interventional_path,
        compute_transition_operator,
    )
    from mechinterp.bpd.components import RolloutTrajectory

    # Select top-2 components per module by raw_all_pass_final + top-1 infile & local_hyp selective
    selected_by_mod: dict[str, list[int]] = {m: [] for m in bpd_model.module_order}
    for m in bpd_model.module_order:
        mod_r = [e for e in roles if e.module == m]
        mod_r.sort(key=lambda e: (-int(e.role == "sustaining"), -e.net_all_pass_final, -e.raw_all_pass_final))
        for e in mod_r[:2]:
            if e.component not in selected_by_mod[m]:
                selected_by_mod[m].append(e.component)

    for tag in ("infile_selective", "local_hyp_selective"):
        for item in atlas["train_selected_specialized_indices"][tag][:2]:
            m, c = item["module"], int(item["component"])
            if c not in selected_by_mod[m]:
                selected_by_mod[m].append(c)

    for m in selected_by_mod:
        selected_by_mod[m].sort()

    def _run_with_inputs() -> RolloutTrajectory:
        for w in bpd_model.wrappers.values():
            w.record_inputs = True
            w.recorded_inputs = []
        ro, bs, vis, prm = adapter.rollout(eval_batch, n_passes, 0, None)
        ins = bpd_model.collect_recorded_inputs(expected_passes=n_passes)
        for w in bpd_model.wrappers.values():
            w.record_inputs = False
        return RolloutTrajectory(
            readouts=ro,
            boundary_states=bs,
            module_inputs=ins,
            visible_states=vis,
            prompt_features=prm,
        )

    trans_op = compute_transition_operator(
        bpd_model,
        clean_traj,
        _run_with_inputs,
        components_by_module=selected_by_mod,
        ablation_mode="ablate",
    )

    mat = trans_op.matrix.detach().cpu().numpy()  # [K, K]
    keys = trans_op.keys
    key_labels = [f"{k.module}:{k.component}" for k in keys]
    role_map = {(e.module, e.component): e.role for e in roles}

    # Top directed 1-step edges (including self-loops and cross-module edges)
    edges = []
    for i in range(len(keys)):
        for j in range(len(keys)):
            edges.append({
                "src": key_labels[i],
                "src_role": role_map[(keys[i].module, keys[i].component)],
                "dst": key_labels[j],
                "dst_role": role_map[(keys[j].module, keys[j].component)],
                "same_component": bool(i == j),
                "pooled_rms_shift": round(float(mat[i, j]), 5),
                "per_pass_shifts": [
                    round(float(trans_op.per_pass_matrices[t, i, j].item()), 5)
                    for t in range(n_passes - 1)
                ],
            })
    edges.sort(key=lambda x: -x["pooled_rms_shift"])

    # Build 4 canonical interventional paths
    paths_to_test: list[tuple[str, list[ComponentKey], int]] = []
    # 1. Top sustaining (or top impact) self-loop (2-step, pass 0->1->2 and late pass 2->3->4)
    sust_keys = [
        k for k in keys if role_map[(k.module, k.component)] == "sustaining"
    ]
    if not sust_keys:
        # Fallback to highest self-loop / highest transition hub
        hub_i = int(np.argmax(mat.sum(axis=1)))
        top_s = keys[hub_i]
    else:
        sust_keys.sort(key=lambda k: -float(mat[keys.index(k), keys.index(k)]))
        top_s = sust_keys[0]
    paths_to_test.append(("sustaining_self_loop_early", [top_s, top_s, top_s], 0))
    if n_passes >= 5:
        paths_to_test.append(("sustaining_self_loop_late", [top_s, top_s, top_s], 2))

    # 2. Strongest cross-component 2-step chain (i -> j -> k with i != j)
    best_chain_score = -1.0
    best_chain: list[ComponentKey] | None = None
    for i in range(len(keys)):
        for j in range(len(keys)):
            if i == j:
                continue
            for k_idx in range(len(keys)):
                if k_idx == j:
                    continue
                sc = float(mat[i, j] * mat[j, k_idx])
                if sc > best_chain_score:
                    best_chain_score = sc
                    best_chain = [keys[i], keys[j], keys[k_idx]]
    if best_chain is not None:
        paths_to_test.append(("strongest_2step_cross_chain", best_chain, 0))
        # Extend to 3-step chain if n_passes >= 4
        if n_passes >= 4:
            j_last = keys.index(best_chain[-1])
            nxt_idx = int(np.argmax(mat[j_last]))
            paths_to_test.append(("strongest_3step_chain", [*best_chain, keys[nxt_idx]], 0))

    # 3. Premise-binding path starting from top infile-selective component -> strongest relay -> top sustaining
    inf_item = atlas["train_selected_specialized_indices"]["infile_selective"][0]
    inf_key = ComponentKey(inf_item["module"], int(inf_item["component"]))
    if inf_key in keys:
        i_inf = keys.index(inf_key)
        j_mid = int(np.argmax(mat[i_inf]))
        paths_to_test.append(("infile_to_sustaining_relay", [inf_key, keys[j_mid], top_s], 0))

    path_results: list[dict[str, Any]] = []
    for pname, pkeys, start_p in paths_to_test:
        if start_p + len(pkeys) - 1 >= n_passes:
            continue
        res = compose_interventional_path(
            bpd_model,
            clean_traj,
            _run_with_inputs,
            trans_op,
            pkeys,
            start_pass=start_p,
            ablation_mode="ablate",
        )
        path_results.append({
            "name": pname,
            "start_pass": start_p,
            "path": [f"{k.module}:{k.component}" for k in pkeys],
            "path_roles": [role_map[(k.module, k.component)] for k in pkeys],
            "direct_source_effect": round(float(res.direct_source_effect), 5),
            "interventional_mediated_effect": round(float(res.interventional_mediated_effect), 5),
            "first_order_chain_product": round(float(res.first_order_chain_product), 5),
            "transport_discrepancy": round(float(res.transport_discrepancy), 5),
            "discrepancy_ratio": round(
                float(res.transport_discrepancy / max(res.interventional_mediated_effect, 1e-6)), 4
            ),
        })

    return {
        "selected_components": selected_by_mod,
        "key_labels": key_labels,
        "mean_transition_rms": round(float(mat.mean()), 5),
        "max_transition_rms": round(float(mat.max()), 5),
        "mean_self_loop_rms": round(float(np.diag(mat).mean()), 5),
        "mean_offdiag_rms": round(
            float((mat.sum() - np.trace(mat)) / max(1, mat.size - len(keys))), 5
        ),
        "top_12_edges": edges[:12],
        "interventional_paths": path_results,
    }


# ---------------------------------------------------------------------------
# Step 4A: Offline Causal Component Ablations + Double Dissociation + Lean Beams
# ---------------------------------------------------------------------------

def _make_ablation_diffs(bpd_model, comp_list: list[tuple[str, int]]):
    """Build exact rank-1 permanent subtraction diffs (`coeff_gap = -1.0` -> `W <- W - u_c v_c^T`)."""
    ensure_bpd_on_path()
    from mechinterp.bpd.analysis import SustainingCheckpointDiff

    diffs = []
    for mod, comp in comp_list:
        diffs.append(
            SustainingCheckpointDiff(
                module=mod,
                component=int(comp),
                coeff_reference=1.0,
                coeff_target=0.0,
                coeff_gap=-1.0,
                net_sustaining_importance=1.0,
                priority_score=1.0,
            )
        )
    return diffs


def _total_edit_frob_norm(model_before: LCGRTv3LoopReasoner, model_after: LCGRTv3LoopReasoner, modules: list[str]) -> float:
    sq = 0.0
    for m in modules:
        wb = model_before.get_submodule(m).weight.detach().float().cpu()
        wa = model_after.get_submodule(m).weight.detach().float().cpu()
        sq += float((wa - wb).pow(2).sum().item())
    return math.sqrt(sq)


def run_causal_component_ablations(
    base_model: LCGRTv3LoopReasoner,
    bpd_model,
    roles,
    atlas: dict[str, Any],
    val_ds: GraphBatchArrays,
    *,
    K: int = 6,
    ks: tuple[int, ...] = (2, 4),
    sham_seeds: tuple[int, ...] = (101, 202, 303),
    seed: int = 17,
) -> tuple[dict[str, Any], dict[str, LCGRTv3LoopReasoner]]:
    """Permanently ablate top-k sustaining, transient, inert, infile-selective, local-hyp-selective,
    and norm-matched random sham directions on `LCGRT-v3B-Loop` (seed 17) and evaluate on `val`.
    """
    ensure_bpd_on_path()
    from mechinterp.bpd.analysis import (
        apply_norm_matched_sham_weight_edit,
        apply_sustaining_weight_edit,
    )

    base_cpu = copy.deepcopy(base_model).to("cpu").eval()
    base_pred = predict_dataset(base_cpu, val_ds, K=K, batch_size=128)
    orig_auto_ok = (base_pred["fam_logits"].argmax(axis=1) == val_ds.y_fam) & val_ds.is_plain_auto
    orig_all_ok = (base_pred["fam_logits"].argmax(axis=1) == val_ds.y_fam)
    # Track baseline prem R@1 correct for collateral
    orig_prem_ok = np.zeros(len(val_ds), dtype=bool)
    for i in range(len(val_ds)):
        if val_ds.has_vis_prem[i]:
            v_idx = np.flatnonzero(val_ds.cand_mask[i])
            if v_idx.size > 0:
                best_slot = int(v_idx[np.argmax(base_pred["prem_logits"][i, v_idx])])
                orig_prem_ok[i] = bool(val_ds.y_prem[i, best_slot] > 0.5)

    base_metrics = compute_extended_eval_metrics(
        base_pred["fam_logits"],
        base_pred["prem_logits"],
        val_ds,
        orig_auto_correct=orig_auto_ok,
        orig_all_correct=orig_all_ok,
        orig_prem_r1_correct=orig_prem_ok,
    )

    # Order component pools transparently
    sust_exact = sorted(
        [e for e in roles if e.role == "sustaining"],
        key=lambda e: (-e.net_all_pass_final, -e.raw_all_pass_final),
    )
    # Fallback pool if exact sustaining < max(ks): highest net_all_pass_final among sustaining/bottleneck
    sust_pool = list(sust_exact) + sorted(
        [e for e in roles if e.role != "sustaining"],
        key=lambda e: (-e.net_all_pass_final, -e.raw_all_pass_final),
    )

    trans_exact = sorted(
        [e for e in roles if e.role == "transient"],
        key=lambda e: -e.raw_max_single_traj,
    )
    # Transparent fallback pool: highest transient_ratio = max_single_traj / max(all_pass_final, 1e-6)
    trans_pool = list(trans_exact) + sorted(
        [e for e in roles if e.role != "transient"],
        key=lambda e: -(e.raw_max_single_traj / max(e.raw_all_pass_final, 1e-6)),
    )

    inert_exact = sorted(
        [e for e in roles if e.role == "inert"],
        key=lambda e: e.raw_all_pass_final,
    )
    inert_pool = list(inert_exact) + sorted(
        [e for e in roles if e.role != "inert"],
        key=lambda e: e.raw_all_pass_final,
    )

    infile_sel_pool = [
        (x["module"], int(x["component"]))
        for x in atlas["train_selected_specialized_indices"]["infile_selective"]
    ]
    local_sel_pool_raw = [
        (x["module"], int(x["component"]))
        for x in atlas["train_selected_specialized_indices"]["local_hyp_selective"]
    ]
    # Keep local_hyp_selective strictly disjoint from top-4 infile_selective for clean double dissociation
    top_inf_set = set(infile_sel_pool[: max(ks)])
    local_sel_pool = [p for p in local_sel_pool_raw if p not in top_inf_set]
    if len(local_sel_pool) < max(ks):
        local_sel_pool = local_sel_pool_raw

    def _eval_edited(edited_m: LCGRTv3LoopReasoner) -> dict[str, Any]:
        pr = predict_dataset(edited_m, val_ds, K=K, batch_size=128)
        m = compute_extended_eval_metrics(
            pr["fam_logits"],
            pr["prem_logits"],
            val_ds,
            orig_auto_correct=orig_auto_ok,
            orig_all_correct=orig_all_ok,
            orig_prem_r1_correct=orig_prem_ok,
        )
        m["delta_vs_baseline"] = {
            "fam_acc": round(m["fam_acc"] - base_metrics["fam_acc"], 4),
            "macro_f1": round(m["macro_f1"] - base_metrics["macro_f1"], 4),
            "non_simp_prem_r1": round(
                m["non_simp_prem"]["prem_r1"] - base_metrics["non_simp_prem"]["prem_r1"], 4
            ),
            "non_simp_prem_mrr": round(
                m["non_simp_prem"]["prem_mrr"] - base_metrics["non_simp_prem"]["prem_mrr"], 4
            ),
            "infile_prem_r1": round(
                m["infile_prem"]["prem_r1"] - base_metrics["infile_prem"]["prem_r1"], 4
            ),
            "infile_prem_mrr": round(
                m["infile_prem"]["prem_mrr"] - base_metrics["infile_prem"]["prem_mrr"], 4
            ),
            "local_hyp_prem_r1": round(
                m["local_hyp_prem"]["prem_r1"] - base_metrics["local_hyp_prem"]["prem_r1"], 4
            ),
            "local_hyp_prem_mrr": round(
                m["local_hyp_prem"]["prem_mrr"] - base_metrics["local_hyp_prem"]["prem_mrr"], 4
            ),
            "global_prem_r1": round(
                m["global_prem"]["prem_r1"] - base_metrics["global_prem"]["prem_r1"], 4
            ),
            "global_prem_mrr": round(
                m["global_prem"]["prem_mrr"] - base_metrics["global_prem"]["prem_mrr"], 4
            ),
            "hard_multihop_r1": round(
                m["hard_multihop"]["prem_r1"] - base_metrics["hard_multihop"]["prem_r1"], 4
            ),
            "hard_multihop_mrr": round(
                m["hard_multihop"]["prem_mrr"] - base_metrics["hard_multihop"]["prem_mrr"], 4
            ),
        }
        return m

    results_by_k: dict[str, dict[str, Any]] = {}
    lean_models: dict[str, LCGRTv3LoopReasoner] = {"baseline": base_cpu}

    for k in ks:
        k_key = f"k{k}"
        group_specs: dict[str, tuple[list[tuple[str, int]], int]] = {
            "sustaining": ([(e.module, e.component) for e in sust_pool[:k]], min(k, len(sust_exact))),
            "transient": ([(e.module, e.component) for e in trans_pool[:k]], min(k, len(trans_exact))),
            "inert": ([(e.module, e.component) for e in inert_pool[:k]], min(k, len(inert_exact))),
            "infile_selective": (infile_sel_pool[:k], k),
            "local_hyp_selective": (local_sel_pool[:k], k),
        }
        k_res: dict[str, Any] = {}
        sust_diffs = _make_ablation_diffs(bpd_model, group_specs["sustaining"][0])
        inf_diffs = _make_ablation_diffs(bpd_model, group_specs["infile_selective"][0])

        for gname, (comp_list, exact_n) in group_specs.items():
            diffs = _make_ablation_diffs(bpd_model, comp_list)
            edited = copy.deepcopy(base_cpu)
            apply_sustaining_weight_edit(edited, bpd_model, diffs, interpolation=1.0)
            frob_delta = _total_edit_frob_norm(base_cpu, edited, bpd_model.module_order)
            met = _eval_edited(edited)
            k_res[gname] = {
                "components": [f"{m}:{c}" for m, c in comp_list],
                "exact_role_count_in_selection": exact_n,
                "edit_frob_norm": round(frob_delta, 5),
                "metrics": met,
            }
            if k == max(ks) and gname in ("sustaining", "inert", "infile_selective", "local_hyp_selective"):
                lean_models[f"ablate_{gname}_k{k}"] = edited

        # Norm-matched random-direction sham matched to `sustaining` (3-seed mean ± std)
        for sham_label, ref_diffs in (
            ("sham_matched_sustaining", sust_diffs),
            ("sham_matched_infile", inf_diffs),
        ):
            sham_runs = []
            sham_frobs = []
            for s_idx, s_val in enumerate(sham_seeds):
                sham_m = copy.deepcopy(base_cpu)
                apply_norm_matched_sham_weight_edit(sham_m, bpd_model, ref_diffs, seed=seed + s_val)
                sham_frobs.append(_total_edit_frob_norm(base_cpu, sham_m, bpd_model.module_order))
                sham_runs.append(_eval_edited(sham_m))
                if k == max(ks) and sham_label == "sham_matched_sustaining" and s_idx == 0:
                    lean_models[f"ablate_sham_k{k}"] = sham_m

            mean_deltas = {
                dk: round(float(np.mean([r["delta_vs_baseline"][dk] for r in sham_runs])), 4)
                for dk in sham_runs[0]["delta_vs_baseline"]
            }
            std_deltas = {
                dk: round(float(np.std([r["delta_vs_baseline"][dk] for r in sham_runs])), 4)
                for dk in sham_runs[0]["delta_vs_baseline"]
            }
            k_res[sham_label] = {
                "matched_modules": [d.module for d in ref_diffs],
                "n_seeds": len(sham_seeds),
                "mean_edit_frob_norm": round(float(np.mean(sham_frobs)), 5),
                "mean_fam_acc": round(float(np.mean([r["fam_acc"] for r in sham_runs])), 4),
                "mean_non_simp_r1": round(float(np.mean([r["non_simp_prem"]["prem_r1"] for r in sham_runs])), 4),
                "mean_non_simp_mrr": round(float(np.mean([r["non_simp_prem"]["prem_mrr"] for r in sham_runs])), 4),
                "mean_infile_r1": round(float(np.mean([r["infile_prem"]["prem_r1"] for r in sham_runs])), 4),
                "mean_infile_mrr": round(float(np.mean([r["infile_prem"]["prem_mrr"] for r in sham_runs])), 4),
                "mean_local_hyp_r1": round(float(np.mean([r["local_hyp_prem"]["prem_r1"] for r in sham_runs])), 4),
                "mean_local_hyp_mrr": round(float(np.mean([r["local_hyp_prem"]["prem_mrr"] for r in sham_runs])), 4),
                "mean_hard_r1": round(float(np.mean([r["hard_multihop"]["prem_r1"] for r in sham_runs])), 4),
                "mean_hard_mrr": round(float(np.mean([r["hard_multihop"]["prem_mrr"] for r in sham_runs])), 4),
                "mean_delta_vs_baseline": mean_deltas,
                "std_delta_vs_baseline": std_deltas,
                "seed0_metrics": sham_runs[0],
            }

        results_by_k[k_key] = k_res

    return {
        "K": K,
        "exact_role_pool_sizes": {
            "sustaining": len(sust_exact),
            "transient": len(trans_exact),
            "inert": len(inert_exact),
        },
        "baseline": base_metrics,
        "by_k": results_by_k,
    }, lean_models


# ---------------------------------------------------------------------------
# Step 4B: Cross-Seed & Identity-vs-Haar Sustaining Checkpoint Diffs
# ---------------------------------------------------------------------------

def run_cross_checkpoint_sustaining_diffs(
    bpd_ref,
    roles_ref,
    targets: dict[str, LCGRTv3LoopReasoner],
) -> dict[str, Any]:
    """Run `rank_sustaining_checkpoint_diffs` against cross-seed and Haar checkpoints."""
    ensure_bpd_on_path()
    from mechinterp.bpd.analysis import rank_sustaining_checkpoint_diffs

    out: dict[str, Any] = {}
    for tname, tmodel in targets.items():
        diffs = rank_sustaining_checkpoint_diffs(bpd_ref, tmodel, roles_ref)
        if diffs:
            refs = np.array([d.coeff_reference for d in diffs], dtype=np.float64)
            tgts = np.array([d.coeff_target for d in diffs], dtype=np.float64)
            gaps = np.array([abs(d.coeff_gap) for d in diffs], dtype=np.float64)
            cos = float(np.dot(refs, tgts) / max(1e-12, float(np.linalg.norm(refs) * np.linalg.norm(tgts))))
            out[tname] = {
                "n_sustaining_compared": len(diffs),
                "mean_coeff_ref": round(float(refs.mean()), 4),
                "mean_coeff_target": round(float(tgts.mean()), 4),
                "mean_abs_coeff_gap": round(float(gaps.mean()), 4),
                "median_abs_coeff_gap": round(float(np.median(gaps)), 4),
                "max_abs_coeff_gap": round(float(gaps.max()), 4),
                "coeff_vector_cosine": round(cos, 4),
                "coeff_spearman": round(spearman_corr(refs, tgts), 4),
                "top10_diffs": [
                    {
                        "module": d.module,
                        "component": d.component,
                        "coeff_reference": round(float(d.coeff_reference), 4),
                        "coeff_target": round(float(d.coeff_target), 4),
                        "coeff_gap": round(float(d.coeff_gap), 4),
                        "net_sustaining_importance": round(float(d.net_sustaining_importance), 6),
                        "priority_score": round(float(d.priority_score), 6),
                    }
                    for d in diffs[:10]
                ],
            }
        else:
            out[tname] = {
                "n_sustaining_compared": 0,
                "mean_coeff_ref": 0.0,
                "mean_coeff_target": 0.0,
                "mean_abs_coeff_gap": 0.0,
                "median_abs_coeff_gap": 0.0,
                "max_abs_coeff_gap": 0.0,
                "coeff_vector_cosine": 0.0,
                "coeff_spearman": 0.0,
                "top10_diffs": [],
            }
    return out

"""Authentic Behavioral Parameter Decomposition (BPD) study engine for Arm 2 checkpoints.

Implements the complete mechanistic interpretability protocol using real `mechinterp.bpd` primitives:
  1. `train_and_audit_checkpoint`: `BPDTrainer` (hybrid clean-window + closed-loop +
     `PassSharedPersistentPGD` + Haar rotation null tolerance calibration), OOD zero-shot pass
     generalization (`n_passes = 8 -> 16, 24`), `train_ci_heads_on_frozen_components` (Clock Gap
     and Visible Gap on ID, OOD depth, OOD passes, and POMDP carry), and PGD stability audit.
  2. `analyze_taxonomy_carry_and_circuits`: `extract_schedule`, `classify_transient_sustaining`
     on `val_deep_ood` and `val_backtrack`, POMDP carry-vs-depth component localization,
     `compute_transition_operator`, and `compose_interventional_path` nonlinear mediation.
  3. `run_gate_b4_and_double_dissociation`: causal ablations (`sustaining` vs `transient` vs
     `inert` vs `carry_selective` vs `norm_matched_sham`) on `LCGRT-v3-Carry_seed17` (both permanent
     rank-k weight ablation and online pass-mean+sphere-rescaled `intervene`), `Seed 17 -> Seed 29`
     `rank_sustaining_checkpoint_diffs` + `apply_sustaining_weight_edit` + sign-reversed + sham
     controls, plus Orthogonal Procrustes cross-seed gauge alignment audit.
"""
from __future__ import annotations

import copy
from dataclasses import replace
import math
import random
import time
from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch import Tensor, nn

from lcgrt_v3.bpd_mechinterp.arm2.adapter import (
    ARM2_CORE_MODULES,
    Arm2BPDAdapter,
    Arm2BPDBatch,
    ResettingBPDModelProxy,
    build_arm2_bpd_model,
    build_carry_probe_batches,
    default_arm2_c_per_module,
    ensure_bpd_on_path,
    evaluate_pure_carry_audit,
)

ensure_bpd_on_path()

from mechinterp.bpd.adversary import evaluate_pgd_stability_curve  # noqa: E402
from mechinterp.bpd.analysis import (  # noqa: E402
    ComponentKey,
    SustainingCheckpointDiff,
    TransientSustainingEntry,
    apply_norm_matched_sham_weight_edit,
    apply_sustaining_weight_edit,
    classify_transient_sustaining,
    compose_interventional_path,
    compute_transition_operator,
    extract_schedule,
    rank_sustaining_checkpoint_diffs,
)
from mechinterp.bpd.ci import TiedCINetwork, active_component_budget, compute_ci_variant_gaps  # noqa: E402
from mechinterp.bpd.components import BPDModel, RolloutTrajectory  # noqa: E402
from mechinterp.bpd.config import (  # noqa: E402
    AblationConfig,
    AdversaryConfig,
    BPDConfig,
    CIConfig,
    MinimalityConfig,
    NullCalibrationConfig,
)
from mechinterp.bpd.losses import (  # noqa: E402
    deterministic_ci_schedules,
    kl_divergence_logits,
    trajectory_recon_loss,
)
from mechinterp.bpd.trainer import BPDTrainer, train_ci_heads_on_frozen_components  # noqa: E402

from lcgrt_v3.arm2_cross_step_cgrt.models import Arm2Example, LCGRTv3CarryNet, collate_arm2  # noqa: E402
from lcgrt_v3.arm2_cross_step_cgrt.train_eval import BacktrackEpisode, evaluate_split  # noqa: E402


# ---------------------------------------------------------------------------
# Batch Sampling & Recording Rollout Utilities
# ---------------------------------------------------------------------------

def sample_stratified_examples(
    mirror_exs: Sequence[Arm2Example],
    other_exs: Sequence[Arm2Example],
    batch_size: int,
    rng: random.Random,
) -> list[Arm2Example]:
    """Stratified 75% mirror-deep / 25% sym-hub sampling matching Arm 2 training."""
    if mirror_exs and other_exs:
        n_m = max(1, (batch_size * 3) // 4)
        n_o = max(0, batch_size - n_m)
        return [rng.choice(mirror_exs) for _ in range(n_m)] + [rng.choice(other_exs) for _ in range(n_o)]
    pool = list(mirror_exs) if mirror_exs else list(other_exs)
    return [rng.choice(pool) for _ in range(batch_size)]


def select_decision_examples(exs: Sequence[Arm2Example], max_n: int = 32, *, seed: int = 0) -> list[Arm2Example]:
    """Select balanced multi-choice decision states (prioritizing root/deep decision states)."""
    multi = [e for e in exs if int(e.legal.sum()) > 1]
    pool = multi if len(multi) >= max_n else list(exs)
    if len(pool) <= max_n:
        return list(pool)
    # Deterministic evenly strided selection across theorems/depths
    idx = np.linspace(0, len(pool) - 1, max_n, dtype=int)
    return [pool[int(i)] for i in idx]


def make_recording_rollout_fn(
    bpd_model: BPDModel,
    adapter: Arm2BPDAdapter,
    batch: Arm2BPDBatch,
    n_passes: int,
) -> Callable[[], RolloutTrajectory]:
    """Build a rollout closure that records true perturbed pre-weight inputs under `intervene` or `masked_components`.

    Crucial for `compute_transition_operator` and `compose_interventional_path` so that
    `pert_traj.module_inputs` reflects the real downstream effect of ablations on pass `tau+1`.
    """
    def _run() -> RolloutTrajectory:
        prev_flags: dict[str, tuple[bool, bool]] = {}
        for name, w in bpd_model.wrappers.items():
            prev_flags[name] = (w.record_inputs, w.detach_recorded_inputs)
            w.record_inputs = True
            w.detach_recorded_inputs = True
            w.reset_pass_state(pass_offset=0)
        try:
            ro, bs, vis, prm = adapter.rollout(batch, n_passes, 0, None)
            mod_in = bpd_model.collect_recorded_inputs(expected_passes=n_passes)
        finally:
            for name, w in bpd_model.wrappers.items():
                w.record_inputs, w.detach_recorded_inputs = prev_flags[name]
        return RolloutTrajectory(
            readouts=ro,
            boundary_states=bs,
            module_inputs=mod_in,
            visible_states=vis,
            prompt_features=prm,
        )

    return _run


@torch.no_grad()
def _top1_agreement_and_acc(
    pred_logits: Tensor,
    clean_logits: Tensor,
    batch: Arm2BPDBatch,
) -> dict[str, float]:
    """Measure exact top-1 policy agreement and optimal-tactic accuracy on multi-choice states."""
    # logits: [B, 1, N] -> [B, N]
    p_lg = pred_logits.squeeze(1)
    c_lg = clean_logits.squeeze(1)
    legal = batch.batch_dict["legal"].to(p_lg.device)
    optimal = batch.batch_dict["optimal"].to(p_lg.device)

    agree = 0
    pred_opt = 0
    clean_opt = 0
    total = 0
    for i in range(p_lg.shape[0]):
        if int(legal[i].sum().item()) <= 1:
            continue
        p_idx = int(p_lg[i].argmax().item())
        c_idx = int(c_lg[i].argmax().item())
        agree += int(p_idx == c_idx)
        if optimal[i].any():
            pred_opt += int(bool(optimal[i, p_idx].item()))
            clean_opt += int(bool(optimal[i, c_idx].item()))
        total += 1
    denom = max(1, total)
    return {
        "n_decision": total,
        "top1_agreement": round(agree / denom, 4),
        "pred_opt_acc": round(pred_opt / denom, 4),
        "clean_opt_acc": round(clean_opt / denom, 4),
    }


@torch.no_grad()
def evaluate_ci_net_on_batch(
    bpd_model: BPDModel,
    adapter: Arm2BPDAdapter,
    ci_net: TiedCINetwork,
    batch: Arm2BPDBatch,
    *,
    n_passes: int,
    pass_tolerances: dict[int, float] | None = None,
    delta_value: float = 0.0,
) -> tuple[dict[str, float], Any, RolloutTrajectory]:
    """Evaluate any trained `TiedCINetwork` on `batch` at arbitrary `n_passes` (including OOD `K=16, 24`)."""
    with bpd_model.target_capture(pass_offset=0, detach_inputs=True):
        c_ro, c_bs, c_vis, c_prm = adapter.rollout(batch, n_passes, 0, None)
    c_in = bpd_model.collect_recorded_inputs(expected_passes=n_passes)
    clean_traj = RolloutTrajectory(
        readouts=c_ro,
        boundary_states=c_bs,
        module_inputs=c_in,
        visible_states=c_vis,
        prompt_features=c_prm,
    )
    ci_out = ci_net.forward_trajectory(clean_traj, pass_offset=0)
    sched = deterministic_ci_schedules(ci_out.lower_leaky, delta_value=delta_value)
    with bpd_model.masked_components(sched, pass_offset=0):
        p_ro, p_bs, p_vis, p_prm = adapter.rollout(batch, n_passes, 0, None)
    pred_traj = RolloutTrajectory(
        readouts=p_ro,
        boundary_states=p_bs,
        module_inputs={},
        visible_states=p_vis,
        prompt_features=p_prm,
    )
    use_tol = pass_tolerances if (pass_tolerances is not None and len(pass_tolerances) == n_passes) else None
    rec_loss, _ = trajectory_recon_loss(
        pred_traj,
        clean_traj,
        pass_tolerances=use_tol,
        readout_policy="readout_only",
    )
    f_tau = max(clean_traj.readouts.keys())
    final_kl = float(kl_divergence_logits(pred_traj.readouts[f_tau], clean_traj.readouts[f_tau]).item())
    agree_stats = _top1_agreement_and_acc(pred_traj.readouts[f_tau], clean_traj.readouts[f_tau], batch)
    budget = active_component_budget(ci_out)
    metrics = {
        "recon_loss": round(float(rec_loss.item()), 6),
        "final_kl": round(final_kl, 6),
        **{k: round(float(v), 4) for k, v in budget.items()},
        **agree_stats,
    }
    return metrics, ci_out, clean_traj


# ---------------------------------------------------------------------------
# Phase 1: Authentic BPD Training + OOD Pass Generalization + Clock/Visible Gaps
# ---------------------------------------------------------------------------

def train_and_audit_checkpoint(
    model: nn.Module,
    *,
    label: str,
    train_single_exs: Sequence[Arm2Example],
    train_bt_episodes: Sequence[BacktrackEpisode],
    val_id_exs: Sequence[Arm2Example],
    val_deep_exs: Sequence[Arm2Example],
    val_bt_episodes: Sequence[BacktrackEpisode],
    n_passes: int = 8,
    ood_passes: tuple[int, ...] = (16, 24),
    c_per_mod: int = 16,
    n_steps: int = 160,
    ci_head_steps: int = 100,
    batch_size: int = 16,
    ci_d_model: int = 64,
    ci_n_blocks: int = 2,
    pgd_steps_grid: tuple[int, ...] = (0, 2, 5, 20, 80),
    device: str = "cpu",
    seed: int = 17,
) -> dict[str, Any]:
    """Train authentic `BPDTrainer` + frozen-`(V, U)` CI variants (Clock & Visible Gaps) on one checkpoint."""
    t0 = time.perf_counter()
    dev = torch.device(device)
    model = model.to(dev).eval()
    rng = random.Random(seed)
    torch.manual_seed(seed)

    adapter = Arm2BPDAdapter(model)
    max_eval_p = max([n_passes, *ood_passes])
    c_map = default_arm2_c_per_module(model, c=c_per_mod)

    mirror_exs = [e for e in train_single_exs if "_m_" in e.tid]
    other_exs = [e for e in train_single_exs if "_m_" not in e.tid]

    # Pre-roll train_dev backtrack carry batches (for carry-capable models) strictly from train_dev
    has_carry_mech = isinstance(model, LCGRTv3CarryNet) or bool(getattr(model, "warm_start", False))
    train_carry_batches: list[Arm2BPDBatch] = []
    if has_carry_mech and train_bt_episodes:
        n_ep_pool = min(len(train_bt_episodes), 48)
        for start in range(0, n_ep_pool, batch_size):
            chunk = train_bt_episodes[start : start + batch_size]
            if len(chunk) >= 4:
                bw, _ = build_carry_probe_batches(
                    model, chunk, K_roll=n_passes, max_episodes=len(chunk),
                    zero_transient_at_probe=True, device=dev,
                )
                train_carry_batches.append(bw)

    # Build deterministic validation probe batches (never used for training!)
    eval_id_exs = select_decision_examples(val_id_exs, max_n=batch_size, seed=seed)
    eval_deep_exs = select_decision_examples(val_deep_exs, max_n=batch_size, seed=seed)
    eval_id_batch = Arm2BPDBatch(batch_dict=collate_arm2(eval_id_exs, device=str(dev)))
    eval_deep_batch = Arm2BPDBatch(batch_dict=collate_arm2(eval_deep_exs, device=str(dev)))
    val_bt_with, val_bt_zero = build_carry_probe_batches(
        model, val_bt_episodes, K_roll=n_passes, max_episodes=batch_size,
        zero_transient_at_probe=True, device=dev,
    )

    cfg = BPDConfig(
        c_per_module=c_map,
        n_passes=n_passes,
        n_steps=n_steps,
        batch_size=batch_size,
        seq_len=max(eval_deep_batch.batch_dict["x"].shape[1], 64),
        seed=seed,
        faithfulness_warmup_steps=20,
        faithfulness_warmup_lr=1e-3,
        main_lr=2e-3,
        main_lr_final_frac=0.1,
        grad_clip_components=1.0,
        coeff_faith=1e3,
        coeff_stoch=0.5,
        coeff_adv=0.5,
        readout_policy="readout_only",
        rollout_mode="hybrid",
        window_steps=min(2, max(n_passes - 1, 1)),
        closed_loop_prob=0.5,
        ci=CIConfig(
            variant="state_only",
            d_model=ci_d_model,
            n_blocks=ci_n_blocks,
            n_heads=4,
            mlp_hidden=2 * ci_d_model,
            max_passes=max(max_eval_p + 8, 32),
            max_seq_len=256,
        ),
        ablation=AblationConfig(mode="pass_mean", sphere_rescale=True),
        minimality=MinimalityConfig(pool_mode="max", coeff_level=2e-4, coeff_switch=2e-4),
        adversary=AdversaryConfig(
            scope="shared_batch_and_pass",
            inner_steps=1,
            eval_steps_grid=pgd_steps_grid,
        ),
        null_calibration=NullCalibrationConfig(
            use_tolerance_weights=True,
            n_rotations_train=2,
            calibrate_every=max(n_steps // 2, 20),
        ),
    )

    bpd_model = build_arm2_bpd_model(
        model, c_per_mod=c_per_mod, max_passes=max_eval_p, ablation=cfg.ablation, init_svd=True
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

    # Faithfulness warmup + initial pass-mean & Haar rotation null calibration (strictly on train_dev!)
    warmup_faith = trainer.run_faithfulness_warmup()
    cal_exs = sample_stratified_examples(mirror_exs, other_exs, batch_size, rng)
    cal_batch = adapter.make_batch_with_clean_cache(cal_exs, n_passes)
    tolerances = trainer.calibrate_baselines(cal_batch)

    # Joint BPD training (hybrid clean-window + closed-loop + PassSharedPersistentPGD)
    mode_counts = {"closed_loop": 0, "clean_window": 0}
    last_metrics = None
    for step in range(n_steps):
        if train_carry_batches and (step % 4 == 3):
            base_c = train_carry_batches[(step // 4) % len(train_carry_batches)]
            batch = adapter.make_batch_with_clean_cache(base_c, n_passes)
        else:
            exs = sample_stratified_examples(mirror_exs, other_exs, batch_size, rng)
            batch = adapter.make_batch_with_clean_cache(exs, n_passes)
        sm = trainer.train_step(batch, step)
        mode_counts[sm.mode] = mode_counts.get(sm.mode, 0) + 1
        last_metrics = sm

    # 1. Evaluate trained BPD at trained pass count (K=8) on val_id, val_deep_ood, val_backtrack
    eval_k8_id, _, _ = evaluate_ci_net_on_batch(
        bpd_model, adapter, trainer.ci_net, eval_id_batch, n_passes=n_passes, pass_tolerances=tolerances
    )
    eval_k8_deep, ci_deep_k8, clean_deep_k8 = evaluate_ci_net_on_batch(
        bpd_model, adapter, trainer.ci_net, eval_deep_batch, n_passes=n_passes, pass_tolerances=tolerances
    )
    eval_k8_bt_carry, _, _ = evaluate_ci_net_on_batch(
        bpd_model, adapter, trainer.ci_net, val_bt_with, n_passes=n_passes, pass_tolerances=tolerances
    )

    # 2. Raw zero-shot OOD pass generalization (before extending pass-mean calibration to K=24)
    ood_raw: dict[str, dict[str, float]] = {}
    for kp in ood_passes:
        m_raw, _, _ = evaluate_ci_net_on_batch(
            bpd_model, adapter, trainer.ci_net, eval_deep_batch, n_passes=kp
        )
        ood_raw[str(kp)] = m_raw

    # 3. Calibrate pass-conditional means up to max_eval_p strictly on train_dev (zero val leakage!)
    #    keeping (V, U) and ci_net 100% frozen for true zero-shot pass extrapolation!
    for _ in range(4):
        c_exs = sample_stratified_examples(mirror_exs, other_exs, batch_size, rng)
        c_b = Arm2BPDBatch(batch_dict=collate_arm2(c_exs, device=str(dev)))
        trainer.run_clean_rollout(c_b, n_passes=max_eval_p, pass_offset=0, update_means=True)

    ood_calibrated: dict[str, dict[str, float]] = {}
    for kp in (n_passes, *ood_passes):
        m_cal, _, _ = evaluate_ci_net_on_batch(
            bpd_model, adapter, trainer.ci_net, eval_deep_batch, n_passes=kp
        )
        ood_calibrated[str(kp)] = m_cal

    # 4. PGD stability curve on val_deep_ood (shared_batch_and_pass vs pass-resonant per_pass)
    def _eval_sched_loss(sched):
        tr = trainer.run_masked_rollout(eval_deep_batch, sched, n_passes=n_passes)
        l_rec, _ = trajectory_recon_loss(
            tr,
            clean_deep_k8,
            pass_tolerances=tolerances,
            readout_policy="readout_only",
        )
        return l_rec

    pgd_shared = evaluate_pgd_stability_curve(
        ci_deep_k8.lower_leaky, c_map, _eval_sched_loss,
        scope="shared_batch_and_pass", steps_grid=pgd_steps_grid, seed=seed,
    )
    pgd_per_pass = evaluate_pgd_stability_curve(
        ci_deep_k8.lower_leaky, c_map, _eval_sched_loss,
        scope="per_pass", steps_grid=pgd_steps_grid, seed=seed,
    )

    # 5. Train all 3 pass-tied CI variants (`state_only`, `state_plus_clock`, `visible_only`)
    #    on FROZEN (V, U) to isolate exact Clock Gap & Visible Gap!
    ci_head_cfg = BPDConfig(
        c_per_module=c_map,
        n_passes=n_passes,
        n_steps=ci_head_steps,
        batch_size=batch_size,
        seq_len=cfg.seq_len,
        seed=seed + 100,
        main_lr=2e-3,
        readout_policy="readout_only",
        ci=cfg.ci,
        ablation=cfg.ablation,
        minimality=cfg.minimality,
    )
    ci_rng = random.Random(seed + 777)

    def _ci_batch_fn(step_idx: int) -> Arm2BPDBatch:
        if train_carry_batches and (step_idx % 4 == 3):
            return train_carry_batches[(step_idx // 4) % len(train_carry_batches)]
        exs = sample_stratified_examples(mirror_exs, other_exs, batch_size, ci_rng)
        return Arm2BPDBatch(batch_dict=collate_arm2(exs, device=str(dev)))

    trained_ci_nets, ci_metrics_deep_k8, gaps_deep_k8 = train_ci_heads_on_frozen_components(
        bpd_model,
        ci_head_cfg,
        adapter.rollout,
        _ci_batch_fn,
        eval_deep_batch,
        visible_dim=adapter.visible_dim,
        prompt_dim=adapter.prompt_dim,
        pass_tolerances=tolerances,
        device=dev,
    )

    # Evaluate the exact same 3 frozen-(V, U) CI heads across val_id (K=8), val_deep_ood (K=8, 16, 24),
    # and val_backtrack carry (K=8) to measure Clock Gap & Visible Gap across regimes!
    ci_regimes: dict[str, dict[str, Any]] = {}
    regime_specs = [
        (f"val_id_K{n_passes}", eval_id_batch, n_passes, tolerances),
        (f"val_deep_ood_K{n_passes}", eval_deep_batch, n_passes, tolerances),
        *[(f"val_deep_ood_K{kp}", eval_deep_batch, kp, None) for kp in ood_passes],
        (f"val_backtrack_carry_K{n_passes}", val_bt_with, n_passes, tolerances),
    ]
    for reg_name, reg_batch, reg_k, reg_tol in regime_specs:
        var_m: dict[str, dict[str, float]] = {}
        for var_name in ("state_only", "state_plus_clock", "visible_only"):
            vm, _, _ = evaluate_ci_net_on_batch(
                bpd_model, adapter, trained_ci_nets[var_name], reg_batch,
                n_passes=reg_k, pass_tolerances=reg_tol,
            )
            var_m[var_name] = vm
        gaps_reg = compute_ci_variant_gaps(var_m)
        ci_regimes[reg_name] = {
            "variants": var_m,
            "gaps": {k: round(float(v), 6) for k, v in gaps_reg.items()},
            "clock_gap_final_kl": round(
                var_m["state_only"]["final_kl"] - var_m["state_plus_clock"]["final_kl"], 6
            ),
            "visible_gap_final_kl": round(
                var_m["visible_only"]["final_kl"] - var_m["state_only"]["final_kl"], 6
            ),
        }

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "label": label,
        "bpd_model": bpd_model,
        "adapter": adapter,
        "trainer": trainer,
        "trained_ci_nets": trained_ci_nets,
        "eval_batches": {
            "val_id": eval_id_batch,
            "val_deep_ood": eval_deep_batch,
            "val_bt_with": val_bt_with,
            "val_bt_zero": val_bt_zero,
        },
        "report": {
            "label": label,
            "n_passes_train": n_passes,
            "c_per_mod": c_per_mod,
            "total_components": bpd_model.total_components(),
            "n_steps": n_steps,
            "ci_head_steps": ci_head_steps,
            "train_seconds": elapsed,
            "warmup_faith_loss": round(warmup_faith, 6),
            "final_train_step": {
                "faith_loss": round(last_metrics.faith_loss, 6) if last_metrics else 0.0,
                "stoch_loss": round(last_metrics.stoch_loss, 6) if last_metrics else 0.0,
                "adv_loss": round(last_metrics.adv_loss, 6) if last_metrics else 0.0,
                "active_per_pass": round(last_metrics.active_per_pass, 3) if last_metrics else 0.0,
                "mode_counts": mode_counts,
            },
            "pass_tolerances": {str(k): round(float(v), 6) for k, v in tolerances.items()},
            "eval_k8": {
                "val_id": eval_k8_id,
                "val_deep_ood": eval_k8_deep,
                "val_backtrack_carry": eval_k8_bt_carry,
            },
            "ood_pass_generalization_raw": ood_raw,
            "ood_pass_generalization_calibrated": ood_calibrated,
            "pgd_stability": {
                "shared_batch_and_pass": {str(k): round(v, 5) for k, v in pgd_shared.loss_by_steps.items()},
                "shared_amplification": round(pgd_shared.amplification_ratio, 3),
                "per_pass_resonant": {str(k): round(v, 5) for k, v in pgd_per_pass.loss_by_steps.items()},
                "per_pass_amplification": round(pgd_per_pass.amplification_ratio, 3),
            },
            "frozen_ci_deep_k8_trainer_api": {
                "variants": {k: {mk: round(float(mv), 6) for mk, mv in v.items()} for k, v in ci_metrics_deep_k8.items()},
                "gaps": {k: round(float(v), 6) for k, v in gaps_deep_k8.items()},
            },
            "ci_gaps_by_regime": ci_regimes,
        },
    }


# ---------------------------------------------------------------------------
# Phase 2: Taxonomy, POMDP Carry Localization, & Transition/Mediation Circuits
# ---------------------------------------------------------------------------

def _rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Pure-NumPy Spearman rank correlation."""
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1])


def _reclassify_roles(
    entries: Sequence[TransientSustainingEntry],
    *,
    min_effect: float,
    sustain_ratio: float,
    recovery_ratio: float = 0.35,
) -> dict[str, int]:
    """Recompute role counts from raw/net metrics at an alternative threshold for sensitivity reporting."""
    counts = {"sustaining": 0, "transient": 0, "bottleneck": 0, "inert": 0}
    for e in entries:
        is_t = (
            e.raw_max_single_traj >= min_effect
            and e.raw_max_single_final <= max(min_effect, recovery_ratio * e.raw_max_single_traj)
            and e.raw_all_pass_final <= max(min_effect, recovery_ratio * e.raw_max_single_traj)
        )
        is_s = (
            e.raw_all_pass_final >= min_effect
            and e.sustain_amplification >= sustain_ratio
            and e.net_all_pass_final > 0.0
        )
        if is_t:
            counts["transient"] += 1
        elif is_s:
            counts["sustaining"] += 1
        elif e.raw_max_single_final >= min_effect or e.raw_all_pass_final >= min_effect:
            counts["bottleneck"] += 1
        else:
            counts["inert"] += 1
    return counts


def _entry_to_dict(e: TransientSustainingEntry) -> dict[str, Any]:
    return {
        "module": e.module,
        "component": int(e.component),
        "role": e.role,
        "raw_max_single_traj": round(float(e.raw_max_single_traj), 6),
        "raw_max_single_final": round(float(e.raw_max_single_final), 6),
        "raw_all_pass_final": round(float(e.raw_all_pass_final), 6),
        "null_all_pass_final": round(float(e.null_all_pass_final), 6),
        "net_all_pass_final": round(float(e.net_all_pass_final), 6),
        "sustain_amplification": round(float(e.sustain_amplification), 3),
    }


def analyze_taxonomy_carry_and_circuits(
    bundle: dict[str, Any],
    *,
    k_deep: int = 16,
    k_bt: int = 8,
    n_rotations: int = 4,
    min_effect: float = 1e-2,
    sustain_ratio: float = 2.0,
    top_k_per_mod_transition: int = 2,
    seed: int = 17,
) -> dict[str, Any]:
    """Run schedule extraction, transient/sustaining taxonomy, POMDP carry localization,
    and 1-step transition operator + nonlinear multi-step `compose_interventional_path`."""
    t0 = time.perf_counter()
    bpd_model: BPDModel = bundle["bpd_model"]
    adapter: Arm2BPDAdapter = bundle["adapter"]
    ci_net: TiedCINetwork = bundle["trainer"].ci_net
    eval_deep: Arm2BPDBatch = bundle["eval_batches"]["val_deep_ood"]
    bt_with: Arm2BPDBatch = bundle["eval_batches"]["val_bt_with"]
    bt_zero: Arm2BPDBatch = bundle["eval_batches"]["val_bt_zero"]

    # 1. Extract schedules on val_deep_ood (K=8 & K=k_deep) and val_backtrack (carry vs zero-carry)
    _, ci_deep_k8, clean_deep_k8 = evaluate_ci_net_on_batch(
        bpd_model, adapter, ci_net, eval_deep, n_passes=k_bt
    )
    _, ci_deep_k16, clean_deep_k16 = evaluate_ci_net_on_batch(
        bpd_model, adapter, ci_net, eval_deep, n_passes=k_deep
    )
    _, ci_bt_with, clean_bt_with = evaluate_ci_net_on_batch(
        bpd_model, adapter, ci_net, bt_with, n_passes=k_bt
    )
    _, ci_bt_zero, clean_bt_zero = evaluate_ci_net_on_batch(
        bpd_model, adapter, ci_net, bt_zero, n_passes=k_bt
    )

    sched_deep_k8 = extract_schedule(ci_deep_k8, position_pool="mean")
    sched_deep_k16 = extract_schedule(ci_deep_k16, position_pool="mean")
    sched_bt_with = extract_schedule(ci_bt_with, position_pool="mean")
    sched_bt_zero = extract_schedule(ci_bt_zero, position_pool="mean")

    # 2. Classify all 64 components on val_deep_ood (K=k_deep AND K=8) and val_backtrack (carry, K=8)
    roll_deep_k16 = make_recording_rollout_fn(bpd_model, adapter, eval_deep, k_deep)
    roll_deep_k8 = make_recording_rollout_fn(bpd_model, adapter, eval_deep, k_bt)
    roll_bt_with = make_recording_rollout_fn(bpd_model, adapter, bt_with, k_bt)

    roles_deep_k16 = classify_transient_sustaining(
        bpd_model,
        clean_deep_k16,
        roll_deep_k16,
        min_effect=min_effect,
        sustain_ratio=sustain_ratio,
        n_rotations=n_rotations,
        seed=seed,
    )
    roles_deep_k8 = classify_transient_sustaining(
        bpd_model,
        clean_deep_k8,
        roll_deep_k8,
        min_effect=min_effect,
        sustain_ratio=sustain_ratio,
        n_rotations=n_rotations,
        seed=seed + 1,
    )
    roles_bt_k8 = classify_transient_sustaining(
        bpd_model,
        clean_bt_with,
        roll_bt_with,
        min_effect=min_effect,
        sustain_ratio=sustain_ratio,
        n_rotations=n_rotations,
        seed=seed + 2,
    )

    # 3. POMDP Carry vs Deep-Wave Component Localization across all 64 components
    role_deep_map = {(e.module, e.component): e for e in roles_deep_k16}
    role_bt_map = {(e.module, e.component): e for e in roles_bt_k8}

    comp_table: list[dict[str, Any]] = []
    key_idx = 0
    for mod_name in bpd_model.module_order:
        w = bpd_model.wrappers[mod_name]
        g_with = ci_bt_with.lower_leaky[mod_name].detach().float()  # [B, T, N, C]
        g_zero = ci_bt_zero.lower_leaky[mod_name].detach().float()
        x_with = clean_bt_with.module_inputs[mod_name].detach().float()  # [B, T, N, d_in]
        x_zero = clean_bt_zero.module_inputs[mod_name].detach().float()
        a_with = x_with @ w.V.detach().float()  # [B, T, N, C]
        a_zero = x_zero @ w.V.detach().float()
        v_norms = w.V.detach().float().norm(dim=0)
        u_norms = w.U.detach().float().norm(dim=1)

        for c in range(w.C):
            g_diff = (g_with[..., c] - g_zero[..., c]).abs()
            a_diff_rms = float((a_with[..., c] - a_zero[..., c]).pow(2).mean().sqrt().item())
            rd = role_deep_map[(mod_name, c)]
            rb = role_bt_map[(mod_name, c)]
            comp_table.append(
                {
                    "module": mod_name,
                    "component": c,
                    "uv_frob": round(float((v_norms[c] * u_norms[c]).item()), 5),
                    "deep_role_k16": rd.role,
                    "deep_duty_k16": round(float(sched_deep_k16.duty_cycle[key_idx].item()), 4),
                    "deep_com_k16": round(float(sched_deep_k16.center_of_mass_pass[key_idx].item()), 3),
                    "deep_switch_k16": round(float(sched_deep_k16.switch_rate[key_idx].item()), 4),
                    "deep_stationary_k16": bool(sched_deep_k16.is_stationary[key_idx].item()),
                    "deep_raw_all_kl_k16": round(float(rd.raw_all_pass_final), 6),
                    "deep_net_all_kl_k16": round(float(rd.net_all_pass_final), 6),
                    "deep_sustain_amp_k16": round(float(rd.sustain_amplification), 3),
                    "deep_raw_single_traj_k16": round(float(rd.raw_max_single_traj), 6),
                    "deep_raw_single_final_k16": round(float(rd.raw_max_single_final), 6),
                    "carry_role_k8": rb.role,
                    "carry_gate_shift_l1": round(float(g_diff.mean().item()), 6),
                    "carry_gate_shift_max": round(float(g_diff.max().item()), 6),
                    "carry_act_shift_rms": round(a_diff_rms, 6),
                    "carry_ablation_raw_kl": round(float(rb.raw_all_pass_final), 6),
                    "carry_ablation_net_kl": round(float(rb.net_all_pass_final), 6),
                }
            )
            key_idx += 1

    # Compute carry-vs-deep selectivity scores & cross-component correlations
    deep_kl_arr = np.array([r["deep_raw_all_kl_k16"] for r in comp_table], dtype=np.float64)
    carry_kl_arr = np.array([r["carry_ablation_raw_kl"] for r in comp_table], dtype=np.float64)
    carry_g_arr = np.array([r["carry_gate_shift_l1"] for r in comp_table], dtype=np.float64)
    carry_a_arr = np.array([r["carry_act_shift_rms"] for r in comp_table], dtype=np.float64)
    deep_duty_arr = np.array([r["deep_duty_k16"] for r in comp_table], dtype=np.float64)

    def _z(arr: np.ndarray) -> np.ndarray:
        s = float(np.std(arr))
        return (arr - float(np.mean(arr))) / (s if s > 1e-12 else 1.0)

    z_carry = _z(carry_kl_arr) + 0.5 * _z(carry_a_arr) + 0.5 * _z(carry_g_arr)
    z_deep = _z(deep_kl_arr)
    for i, r in enumerate(comp_table):
        r["carry_selectivity"] = round(float(z_carry[i] - z_deep[i]), 4)
        r["carry_to_deep_ratio"] = round(
            float((r["carry_ablation_raw_kl"] + 1e-5) / (r["deep_raw_all_kl_k16"] + 1e-3)), 4
        )

    corr_stats = {
        "spearman_deep_kl_vs_carry_kl": round(_rank_corr(deep_kl_arr, carry_kl_arr), 4),
        "spearman_deep_kl_vs_carry_act_shift": round(_rank_corr(deep_kl_arr, carry_a_arr), 4),
        "spearman_deep_duty_vs_carry_gate_shift": round(_rank_corr(deep_duty_arr, carry_g_arr), 4),
        "pearson_deep_kl_vs_carry_kl": round(
            float(np.corrcoef(deep_kl_arr, carry_kl_arr)[0, 1])
            if (np.std(deep_kl_arr) > 1e-12 and np.std(carry_kl_arr) > 1e-12)
            else 0.0,
            4,
        ),
    }

    # 4. Transition Operator & Nonlinear Multi-Step Interventional Path Composition
    #    Pick top-`top_k_per_mod_transition` components per module ranked by deep `net_all_pass_final` (K=k_deep)
    top_comps_by_mod: dict[str, list[int]] = {}
    for mod_name in bpd_model.module_order:
        mod_entries = [e for e in roles_deep_k16 if e.module == mod_name]
        mod_entries.sort(key=lambda e: (e.net_all_pass_final, e.raw_all_pass_final), reverse=True)
        top_comps_by_mod[mod_name] = [e.component for e in mod_entries[:top_k_per_mod_transition]]

    trans_op = compute_transition_operator(
        bpd_model,
        clean_deep_k8,
        roll_deep_k8,
        components_by_module=top_comps_by_mod,
        ablation_mode="ablate",
    )

    M = trans_op.matrix.detach().cpu().numpy()  # [C_sub, C_sub]
    t_keys = trans_op.keys
    n_k = len(t_keys)

    # Top directed 1-step edges
    edge_list = []
    for i in range(n_k):
        for j in range(n_k):
            edge_list.append((float(M[i, j]), i, j))
    edge_list.sort(reverse=True)
    top_edges = [
        {
            "src": f"{t_keys[i].module}[{t_keys[i].component}]",
            "dst": f"{t_keys[j].module}[{t_keys[j].component}]",
            "rms_shift": round(val, 6),
        }
        for val, i, j in edge_list[:12]
    ]

    # Select strongest 2-step (3-node) and 3-step (4-node) paths with non-trivial transition weights
    best_2step = None
    best_2step_score = -1.0
    for i in range(n_k):
        for j in range(n_k):
            if t_keys[j].module == t_keys[i].module:
                continue
            for k in range(n_k):
                if t_keys[k].module == t_keys[j].module:
                    continue
                sc = float(M[i, j] * M[j, k])
                if sc > best_2step_score:
                    best_2step_score = sc
                    best_2step = [t_keys[i], t_keys[j], t_keys[k]]

    # Also build a canonical cross-sublayer attention->MLP->attention 3-step loop if available
    mod_first: dict[str, ComponentKey] = {}
    for k_obj in t_keys:
        if k_obj.module not in mod_first:
            mod_first[k_obj.module] = k_obj
    loop_3step = [
        mod_first["core.attn.qkv"],
        mod_first["core.attn.o"],
        mod_first["core.mlp.w12"],
        mod_first["core.mlp.w3"],
    ]

    path_results: list[dict[str, Any]] = []
    candidate_paths: list[tuple[str, list[ComponentKey], int]] = []
    if best_2step is not None:
        candidate_paths.append(("top_2step_early_tau0", best_2step, 0))
        if k_bt >= 6:
            candidate_paths.append(("top_2step_mid_tau3", best_2step, 3))
    candidate_paths.append(("cross_sublayer_3step_tau0", loop_3step, 0))

    for pname, p_chain, s_pass in candidate_paths:
        if s_pass + len(p_chain) - 1 >= k_bt:
            continue
        pres = compose_interventional_path(
            bpd_model, clean_deep_k8, roll_deep_k8, trans_op, p_chain, start_pass=s_pass
        )
        path_results.append(
            {
                "name": pname,
                "path": [f"{k.module}[{k.component}]" for k in pres.path],
                "start_pass": pres.start_pass,
                "direct_source_effect": round(float(pres.direct_source_effect), 6),
                "interventional_mediated_effect": round(float(pres.interventional_mediated_effect), 6),
                "first_order_chain_product": round(float(pres.first_order_chain_product), 6),
                "transport_discrepancy": round(float(pres.transport_discrepancy), 6),
                "mediation_to_first_order_ratio": round(
                    float(pres.interventional_mediated_effect / max(pres.first_order_chain_product, 1e-8)), 4
                ),
            }
        )

    role_counts_k16 = {
        r: sum(1 for e in roles_deep_k16 if e.role == r)
        for r in ("sustaining", "transient", "bottleneck", "inert")
    }
    role_counts_k8 = {
        r: sum(1 for e in roles_deep_k8 if e.role == r)
        for r in ("sustaining", "transient", "bottleneck", "inert")
    }
    role_counts_bt = {
        r: sum(1 for e in roles_bt_k8 if e.role == r)
        for r in ("sustaining", "transient", "bottleneck", "inert")
    }

    top_deep_sorted = sorted(comp_table, key=lambda r: r["deep_net_all_kl_k16"], reverse=True)
    top_carry_gate = sorted(comp_table, key=lambda r: r["carry_gate_shift_l1"], reverse=True)
    top_carry_kl = sorted(comp_table, key=lambda r: r["carry_ablation_raw_kl"], reverse=True)
    top_carry_selective = sorted(comp_table, key=lambda r: r["carry_selectivity"], reverse=True)

    return {
        "roles_deep_k16": roles_deep_k16,
        "roles_deep_k8": roles_deep_k8,
        "roles_bt_k8": roles_bt_k8,
        "comp_table": comp_table,
        "transition_op": trans_op,
        "report": {
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "schedule_summary": {
                "val_deep_ood_K8": {
                    "stationary_fraction": round(float(sched_deep_k8.is_stationary.float().mean().item()), 4),
                    "mean_duty_cycle": round(float(sched_deep_k8.duty_cycle.mean().item()), 4),
                    "mean_switch_rate": round(float(sched_deep_k8.switch_rate.mean().item()), 4),
                    "mean_temporal_entropy": round(float(sched_deep_k8.temporal_entropy.mean().item()), 4),
                },
                "val_deep_ood_K16": {
                    "stationary_fraction": round(float(sched_deep_k16.is_stationary.float().mean().item()), 4),
                    "mean_duty_cycle": round(float(sched_deep_k16.duty_cycle.mean().item()), 4),
                    "mean_switch_rate": round(float(sched_deep_k16.switch_rate.mean().item()), 4),
                    "mean_temporal_entropy": round(float(sched_deep_k16.temporal_entropy.mean().item()), 4),
                },
                "val_backtrack_with_carry_K8": {
                    "stationary_fraction": round(float(sched_bt_with.is_stationary.float().mean().item()), 4),
                    "mean_duty_cycle": round(float(sched_bt_with.duty_cycle.mean().item()), 4),
                    "mean_switch_rate": round(float(sched_bt_with.switch_rate.mean().item()), 4),
                },
                "val_backtrack_zero_carry_K8": {
                    "stationary_fraction": round(float(sched_bt_zero.is_stationary.float().mean().item()), 4),
                    "mean_duty_cycle": round(float(sched_bt_zero.duty_cycle.mean().item()), 4),
                    "mean_switch_rate": round(float(sched_bt_zero.switch_rate.mean().item()), 4),
                },
            },
            "role_counts_canonical_1e2": {
                "val_deep_ood_K16": role_counts_k16,
                "val_deep_ood_K8": role_counts_k8,
                "val_backtrack_carry_K8": role_counts_bt,
            },
            "role_counts_sensitivity_1e3_r1.5": {
                "val_deep_ood_K16": _reclassify_roles(roles_deep_k16, min_effect=1e-3, sustain_ratio=1.5),
                "val_deep_ood_K8": _reclassify_roles(roles_deep_k8, min_effect=1e-3, sustain_ratio=1.5),
                "val_backtrack_carry_K8": _reclassify_roles(roles_bt_k8, min_effect=1e-3, sustain_ratio=1.5),
            },
            "top_deep_components_k16": top_deep_sorted[:10],
            "top_carry_gate_shift_components": top_carry_gate[:8],
            "top_carry_ablation_kl_components": top_carry_kl[:8],
            "top_carry_selective_components": top_carry_selective[:8],
            "carry_vs_deep_correlations": corr_stats,
            "transition_circuit": {
                "inspected_components": [f"{k.module}[{k.component}]" for k in t_keys],
                "matrix_mean": round(float(M.mean()), 6),
                "matrix_max": round(float(M.max()), 6),
                "top_1step_edges": top_edges,
                "interventional_paths": path_results,
            },
            "all_roles_deep_k16": [_entry_to_dict(e) for e in roles_deep_k16],
        },
    }


# ---------------------------------------------------------------------------
# Phase 3: Gate B4 Causal Ablations, Double Dissociation, Sustaining Edit,
#          and Orthogonal Procrustes Cross-Seed Gauge Alignment
# ---------------------------------------------------------------------------

def _make_self_ablation_diffs(
    bpd_model: BPDModel,
    selected: Sequence[tuple[str, int]],
    *,
    eps: float = 1e-8,
) -> list[SustainingCheckpointDiff]:
    """Build exact rank-1 self-removal diffs `coeff_gap = -alpha(W_target)` so
    `apply_sustaining_weight_edit` permanently removes each component's exact projection in `W_target`,
    directly norm-matched for `apply_norm_matched_sham_weight_edit`."""
    diffs: list[SustainingCheckpointDiff] = []
    for mod_name, c in selected:
        w = bpd_model.wrappers[mod_name]
        v_c = w.V[:, c].detach().float()
        u_c = w.U[c, :].detach().float()
        denom = float((v_c.pow(2).sum() * u_c.pow(2).sum()).clamp_min(eps).item())
        w_ref = w.W_target.detach().float()
        alpha = float((u_c @ (w_ref @ v_c)).item()) / denom
        diffs.append(
            SustainingCheckpointDiff(
                module=mod_name,
                component=int(c),
                coeff_reference=0.0,
                coeff_target=alpha,
                coeff_gap=-alpha,
                net_sustaining_importance=1.0,
                priority_score=abs(alpha),
            )
        )
    return diffs


def _strip_rows(eval_res: dict) -> dict:
    return {k: v for k, v in eval_res.items() if k != "rows"}


def _record_scripts(eval_res: dict, pool: dict, thm_by_tid: dict) -> None:
    for r in eval_res.get("rows", []):
        if r.get("success") and r.get("script"):
            key = (r["tid"], tuple(r["script"]))
            if key not in pool:
                pool[key] = (r["tid"], thm_by_tid[r["tid"]], r["script"])


def _select_role_groups(
    comp_table: list[dict[str, Any]],
    k: int,
) -> dict[str, list[tuple[str, int]]]:
    """Select top-k component groups for causal ablation & double dissociation."""
    # 1. Sustaining (strict role == "sustaining" first; if < k, top sustain_amp >= 1.5 with positive net KL)
    sust_strict = [r for r in comp_table if r["deep_role_k16"] == "sustaining"]
    sust_strict.sort(key=lambda r: r["deep_net_all_kl_k16"], reverse=True)
    if len(sust_strict) < k:
        seen = {(r["module"], r["component"]) for r in sust_strict}
        extra = [
            r for r in comp_table
            if (r["module"], r["component"]) not in seen
            and r["deep_sustain_amp_k16"] >= 1.5
            and r["deep_net_all_kl_k16"] > 0.0
        ]
        extra.sort(key=lambda r: r["deep_net_all_kl_k16"], reverse=True)
        sust_strict = sust_strict + extra
    if len(sust_strict) < k:
        seen = {(r["module"], r["component"]) for r in sust_strict}
        extra2 = [r for r in comp_table if (r["module"], r["component"]) not in seen]
        extra2.sort(key=lambda r: r["deep_net_all_kl_k16"], reverse=True)
        sust_strict = sust_strict + extra2

    # 2. Transient (strict role == "transient" first; if < k, highest recovery ratio = single_traj / (all_final + 1e-4))
    trans_strict = [r for r in comp_table if r["deep_role_k16"] == "transient"]
    trans_strict.sort(key=lambda r: r["deep_raw_single_traj_k16"], reverse=True)
    if len(trans_strict) < k:
        seen = {(r["module"], r["component"]) for r in trans_strict}
        extra = [
            r for r in comp_table
            if (r["module"], r["component"]) not in seen and r["deep_role_k16"] != "sustaining"
        ]
        extra.sort(
            key=lambda r: (r["deep_raw_single_traj_k16"] / (r["deep_raw_all_kl_k16"] + 1e-4)),
            reverse=True,
        )
        trans_strict = trans_strict + extra

    # 3. Inert (strict role == "inert", lowest combined deep + carry ablation KL)
    inert_list = [r for r in comp_table if r["deep_role_k16"] == "inert"]
    if len(inert_list) < k:
        inert_list = list(comp_table)
    inert_list.sort(key=lambda r: (r["deep_raw_all_kl_k16"] + r["carry_ablation_raw_kl"]))

    # 4. Carry-selective (highest carry_selectivity = z(carry) - z(deep), preferring low deep_raw_all_kl_k16!)
    carry_sel = sorted(
        comp_table,
        key=lambda r: (r["carry_selectivity"], r["carry_ablation_raw_kl"]),
        reverse=True,
    )

    # 5. Carry-top (highest raw carry_ablation_raw_kl regardless of deep overlap)
    carry_top = sorted(
        comp_table,
        key=lambda r: (r["carry_ablation_raw_kl"], r["carry_act_shift_rms"]),
        reverse=True,
    )

    def _to_pairs(rows: list[dict[str, Any]]) -> list[tuple[str, int]]:
        return [(r["module"], int(r["component"])) for r in rows[:k]]

    return {
        "sustaining": _to_pairs(sust_strict),
        "transient": _to_pairs(trans_strict),
        "inert": _to_pairs(inert_list),
        "carry_selective": _to_pairs(carry_sel),
        "carry_top": _to_pairs(carry_top),
    }


def run_seed17_causal_ablations(
    model_seed17_clean: nn.Module,
    bpd_seed17: BPDModel,
    comp_table_seed17: list[dict[str, Any]],
    val_deep_recs: list[dict],
    val_bt_recs: list[dict],
    val_bt_episodes: Sequence[BacktrackEpisode],
    thm_by_tid: dict,
    certified_pool: dict,
    *,
    ks_ablate: tuple[int, ...] = (2, 4),
    eval_K_list: tuple[int, ...] = (16, 24),
    sham_seeds: tuple[int, ...] = (101, 202, 303),
    device: str = "cpu",
) -> dict[str, Any]:
    """Causal ablations & double dissociation (`sustaining` vs `transient` vs `inert` vs
    `carry_selective` vs `norm_matched_sham`) on `LCGRT-v3-Carry_seed17`."""
    dev = torch.device(device)
    clean_m = copy.deepcopy(model_seed17_clean).to(dev).eval()

    def _eval_model(m: nn.Module) -> dict[str, Any]:
        out_deep: dict[str, Any] = {}
        for K in eval_K_list:
            r = evaluate_split(val_deep_recs, "dfs", m, K=K, seed=1700, device=str(dev))
            _record_scripts(r, certified_pool, thm_by_tid)
            out_deep[str(K)] = _strip_rows(r)
        pure_carry = evaluate_pure_carry_audit(
            m, val_bt_episodes, ks=eval_K_list, max_episodes=40, device=dev
        )
        r_bt24 = evaluate_split(val_bt_recs, "dfs", m, K=max(eval_K_list), obs_radius=0, seed=1700, device=str(dev))
        _record_scripts(r_bt24, certified_pool, thm_by_tid)
        return {
            "val_deep_ood": out_deep,
            "val_backtrack_pure_carry": pure_carry,
            "val_backtrack_dfs_Kmax": _strip_rows(r_bt24),
        }

    baseline = _eval_model(clean_m)
    comp_lookup = {(r["module"], int(r["component"])): r for r in comp_table_seed17}

    by_k: dict[str, Any] = {}
    for k in ks_ablate:
        groups = _select_role_groups(comp_table_seed17, k)
        k_res: dict[str, Any] = {}

        # Permanent rank-k weight removal for each group (directly matched to apply_norm_matched_sham_weight_edit)
        sust_diffs = _make_self_ablation_diffs(bpd_seed17, groups["sustaining"])
        for gname, pairs in groups.items():
            diffs = _make_self_ablation_diffs(bpd_seed17, pairs)
            clone = copy.deepcopy(clean_m)
            apply_sustaining_weight_edit(clone, bpd_seed17, diffs, interpolation=1.0)
            res_g = _eval_model(clone)
            # Compute total Frobenius norm of removed rank-k edit
            frob_sum = 0.0
            for d in diffs:
                w = bpd_seed17.wrappers[d.module]
                frob_sum += abs(d.coeff_gap) * float(w.U[d.component].norm().item() * w.V[:, d.component].norm().item())
            k_res[gname] = {
                "components": [f"{m}[{c}]" for m, c in pairs],
                "component_roles_deep_k16": [comp_lookup[(m, c)]["deep_role_k16"] for m, c in pairs],
                "component_carry_selectivity": [comp_lookup[(m, c)]["carry_selectivity"] for m, c in pairs],
                "sum_rank1_frob": round(frob_sum, 5),
                "eval": res_g,
            }

        # Norm-matched random-direction sham matched to `sustaining` top-k (averaged over sham_seeds)
        sham_runs = []
        for s_sd in sham_seeds:
            clone = copy.deepcopy(clean_m)
            apply_norm_matched_sham_weight_edit(clone, bpd_seed17, sust_diffs, seed=s_sd)
            sham_runs.append(_eval_model(clone))

        # Aggregate sham runs cleanly
        sham_agg: dict[str, Any] = {"val_deep_ood": {}, "val_backtrack_pure_carry": {}}
        for K in eval_K_list:
            ks_str = str(K)
            sham_agg["val_deep_ood"][ks_str] = {
                "b1_mean": round(float(np.mean([sr["val_deep_ood"][ks_str]["b1"] for sr in sham_runs])), 4),
                "b2_mean": round(float(np.mean([sr["val_deep_ood"][ks_str]["b2"] for sr in sham_runs])), 4),
                "b1_seeds": [sr["val_deep_ood"][ks_str]["b1"] for sr in sham_runs],
                "b2_seeds": [sr["val_deep_ood"][ks_str]["b2"] for sr in sham_runs],
            }
            sham_agg["val_backtrack_pure_carry"][ks_str] = {
                "true_hub_recall_mean": round(
                    float(np.mean([sr["val_backtrack_pure_carry"][ks_str]["true_hub_recall"] for sr in sham_runs])), 4
                ),
                "dead_hub_avoid_mean": round(
                    float(np.mean([sr["val_backtrack_pure_carry"][ks_str]["dead_hub_avoid"] for sr in sham_runs])), 4
                ),
            }
        sham_agg["val_backtrack_dfs_Kmax_b2_mean"] = round(
            float(np.mean([sr["val_backtrack_dfs_Kmax"]["b2"] for sr in sham_runs])), 4
        )
        k_res["norm_matched_sham"] = {
            "matched_to": "sustaining",
            "n_seeds": len(sham_seeds),
            "agg": sham_agg,
        }

        # Online pass-mean + sphere-rescaled `bpd_model.intervene` check on `sustaining`, `inert`, `carry_selective`
        if k == max(ks_ablate):
            online_res: dict[str, Any] = {}
            proxy = ResettingBPDModelProxy(bpd_seed17)
            for gname in ("sustaining", "inert", "carry_selective"):
                pairs = groups[gname]
                by_mod: dict[str, list[int]] = {}
                for m_name, c_idx in pairs:
                    by_mod.setdefault(m_name, []).append(c_idx)
                # Install multi-module pass-mean + sphere-rescaled intervention cleanly
                from contextlib import ExitStack

                with ExitStack() as stack:
                    for m_name, c_list in by_mod.items():
                        stack.enter_context(
                            bpd_seed17.intervene(m_name, c_list, passes=None, mode="ablate")
                        )
                    online_res[gname] = _eval_model(proxy)
            k_res["online_pass_mean_sphere_ablation"] = online_res

        by_k[str(k)] = k_res

    return {
        "checkpoint": "LCGRT-v3-Carry_seed17",
        "baseline": baseline,
        "by_k": by_k,
    }


@torch.no_grad()
def _collect_module_io_matrices(
    model: nn.Module,
    exs: Sequence[Arm2Example],
    *,
    K: int = 8,
    device: torch.device,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    """Collect exact per-module input/output activations across `ARM2_CORE_MODULES` plus final state `S`."""
    model.eval()
    in_bufs: dict[str, list[np.ndarray]] = {m: [] for m in ARM2_CORE_MODULES}
    out_bufs: dict[str, list[np.ndarray]] = {m: [] for m in ARM2_CORE_MODULES}
    s_buf: list[np.ndarray] = []

    for i in range(0, len(exs), 16):
        b = collate_arm2(list(exs[i : i + 16]), device=str(device))
        tm = b["tok_mask"].cpu().numpy()
        batch_ins: dict[str, list[Tensor]] = {m: [] for m in ARM2_CORE_MODULES}
        batch_outs: dict[str, list[Tensor]] = {m: [] for m in ARM2_CORE_MODULES}
        hooks = []
        for m_name in ARM2_CORE_MODULES:
            mod = model.get_submodule(m_name)

            def _make_hook(name: str):
                def _hook(_mod, inp, out):
                    batch_ins[name].append(inp[0].detach().float())
                    batch_outs[name].append(out.detach().float())
                return _hook

            hooks.append(mod.register_forward_hook(_make_hook(m_name)))
        try:
            res = model(b, K=K)
        finally:
            for hk in hooks:
                hk.remove()

        # Use final pass activations (K-1) on valid non-padding tokens
        s_buf.append(res["state"].detach().float().cpu().numpy()[tm])
        for m_name in ARM2_CORE_MODULES:
            in_bufs[m_name].append(batch_ins[m_name][-1].cpu().numpy()[tm])
            out_bufs[m_name].append(batch_outs[m_name][-1].cpu().numpy()[tm])

    in_mats = {m: np.concatenate(in_bufs[m], axis=0).astype(np.float64) for m in ARM2_CORE_MODULES}
    out_mats = {m: np.concatenate(out_bufs[m], axis=0).astype(np.float64) for m in ARM2_CORE_MODULES}
    s_mat = np.concatenate(s_buf, axis=0).astype(np.float64)
    return in_mats, out_mats, s_mat


def _orthogonal_procrustes(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Solve `min_{R in O(d)} ||A R - B||_F` and return `(R, r2_aligned, r2_unaligned)`."""
    ss_tot = float(np.sum((B - B.mean(axis=0, keepdims=True)) ** 2))
    r2_unaligned = 1.0 - float(np.sum((B - A) ** 2)) / max(ss_tot, 1e-12)
    M = A.T @ B
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    R = U @ Vt
    pred = A @ R
    ss_res = float(np.sum((B - pred) ** 2))
    r2_aligned = 1.0 - ss_res / max(ss_tot, 1e-12)
    return R, r2_aligned, r2_unaligned


def _subspace_overlap(A: np.ndarray, B: np.ndarray) -> float:
    """Mean squared singular value overlap between column spaces of A [d, k1] and B [d, k2]."""
    if A.size == 0 or B.size == 0:
        return 0.0
    qa, _ = np.linalg.qr(A)
    qb, _ = np.linalg.qr(B)
    k = min(qa.shape[1], qb.shape[1])
    if k == 0:
        return 0.0
    return float(np.sum((qa.T @ qb) ** 2) / k)


def run_seed17_to_seed29_gate_b4(
    model_seed17_clean: nn.Module,
    model_seed29_clean: nn.Module,
    bpd_seed17: BPDModel,
    bpd_seed29: BPDModel,
    roles_seed17: list[TransientSustainingEntry],
    roles_seed29: list[TransientSustainingEntry],
    train_exs: Sequence[Arm2Example],
    val_id_recs: list[dict],
    val_deep_recs: list[dict],
    thm_by_tid: dict,
    certified_pool: dict,
    *,
    sham_seeds: tuple[int, ...] = (101, 202, 303),
    device: str = "cpu",
) -> dict[str, Any]:
    """Gate B4 sustaining checkpoint diff & weight edit (`Seed 17 -> Seed 29`) + controls
    + Orthogonal Procrustes cross-seed gauge alignment test."""
    dev = torch.device(device)
    m17 = copy.deepcopy(model_seed17_clean).to(dev).eval()
    m29 = copy.deepcopy(model_seed29_clean).to(dev).eval()

    def _eval_s29(m: nn.Module) -> dict[str, Any]:
        r_id = evaluate_split(val_id_recs, "dfs", m, K=8, seed=2900, device=str(dev))
        r16 = evaluate_split(val_deep_recs, "dfs", m, K=16, seed=2900, device=str(dev))
        r24 = evaluate_split(val_deep_recs, "dfs", m, K=24, seed=2900, device=str(dev))
        _record_scripts(r_id, certified_pool, thm_by_tid)
        _record_scripts(r16, certified_pool, thm_by_tid)
        _record_scripts(r24, certified_pool, thm_by_tid)
        return {
            "val_id_K8": _strip_rows(r_id),
            "val_deep_ood_K16": _strip_rows(r16),
            "val_deep_ood_K24": _strip_rows(r24),
        }

    baseline_s29 = _eval_s29(m29)

    # 1. Rank sustaining checkpoint diffs using real `rank_sustaining_checkpoint_diffs`
    diffs = rank_sustaining_checkpoint_diffs(bpd_seed17, m29, roles_seed17)
    # If strict sustaining list is empty/tiny, note transparently and also check broader net-positive sustaining
    strict_sustaining_count = len(diffs)
    if strict_sustaining_count < 4:
        # Promote top net-positive amplified entries ONLY as secondary fallback while preserving strict count
        relaxed_roles = [
            replace(e, role="sustaining")
            if (e.sustain_amplification >= 1.5 and e.net_all_pass_final > 0.0)
            else e
            for e in roles_seed17
        ]
        diffs = rank_sustaining_checkpoint_diffs(bpd_seed17, m29, relaxed_roles)

    edit_grid: dict[str, Any] = {}
    for k, alpha in ((2, 1.0), (4, 0.5), (4, 1.0), (8, 0.5), (8, 1.0)):
        sel = diffs[: min(k, len(diffs))]
        if not sel:
            continue
        clone = copy.deepcopy(m29)
        counts = apply_sustaining_weight_edit(clone, bpd_seed17, sel, interpolation=alpha)
        edit_grid[f"direct_k{len(sel)}_a{alpha}"] = {
            "k": len(sel),
            "alpha": alpha,
            "edited_module_counts": counts,
            "eval": _eval_s29(clone),
        }

    # Sign-reversed & norm-matched sham controls at k=4, alpha=1.0
    sel4 = diffs[: min(4, len(diffs))]
    rev_res = None
    sham_agg = None
    if sel4:
        rev_clone = copy.deepcopy(m29)
        apply_sustaining_weight_edit(rev_clone, bpd_seed17, sel4, interpolation=-1.0)
        rev_res = _eval_s29(rev_clone)

        sham_runs = []
        for s_sd in sham_seeds:
            sh_clone = copy.deepcopy(m29)
            apply_norm_matched_sham_weight_edit(sh_clone, bpd_seed17, sel4, seed=s_sd)
            sham_runs.append(_eval_s29(sh_clone))
        sham_agg = {}
        for sp_k in ("val_id_K8", "val_deep_ood_K16", "val_deep_ood_K24"):
            sham_agg[sp_k] = {
                "b1_mean": round(float(np.mean([sr[sp_k]["b1"] for sr in sham_runs])), 4),
                "b2_mean": round(float(np.mean([sr[sp_k]["b2"] for sr in sham_runs])), 4),
                "b1_seeds": [sr[sp_k]["b1"] for sr in sham_runs],
                "b2_seeds": [sr[sp_k]["b2"] for sr in sham_runs],
            }

    # 2. Orthogonal Procrustes Cross-Seed Gauge Alignment Analysis (`Seed 17 -> Seed 29`)
    probe_tr = select_decision_examples(train_exs, max_n=64, seed=17)
    in17, out17, S17 = _collect_module_io_matrices(m17, probe_tr, K=8, device=dev)
    in29, out29, S29 = _collect_module_io_matrices(m29, probe_tr, K=8, device=dev)
    _, r2_state, r2_state_unaligned = _orthogonal_procrustes(S17, S29)

    R_in_by_mod: dict[str, np.ndarray] = {}
    R_out_by_mod: dict[str, np.ndarray] = {}
    io_r2_by_mod: dict[str, dict[str, float]] = {}
    subspace_by_mod: dict[str, dict[str, float]] = {}

    for mod_name in bpd_seed17.module_order:
        r_in, r2_in_al, r2_in_un = _orthogonal_procrustes(in17[mod_name], in29[mod_name])
        r_out, r2_out_al, r2_out_un = _orthogonal_procrustes(out17[mod_name], out29[mod_name])
        R_in_by_mod[mod_name] = r_in
        R_out_by_mod[mod_name] = r_out
        io_r2_by_mod[mod_name] = {
            "input_r2_unaligned": round(r2_in_un, 4),
            "input_r2_procrustes": round(r2_in_al, 4),
            "output_r2_unaligned": round(r2_out_un, 4),
            "output_r2_procrustes": round(r2_out_al, 4),
        }

        r17_m = sorted([e for e in roles_seed17 if e.module == mod_name], key=lambda e: e.net_all_pass_final, reverse=True)
        r29_m = sorted([e for e in roles_seed29 if e.module == mod_name], key=lambda e: e.net_all_pass_final, reverse=True)
        idx17 = [e.component for e in r17_m[:4]]
        idx29 = [e.component for e in r29_m[:4]]
        v17 = bpd_seed17.wrappers[mod_name].V[:, idx17].detach().float().cpu().numpy()  # [d_in, 4]
        v29 = bpd_seed29.wrappers[mod_name].V[:, idx29].detach().float().cpu().numpy()
        u17 = bpd_seed17.wrappers[mod_name].U[idx17, :].detach().float().cpu().numpy().T  # [d_out, 4]
        u29 = bpd_seed29.wrappers[mod_name].U[idx29, :].detach().float().cpu().numpy().T

        subspace_by_mod[mod_name] = {
            "raw_read_V_overlap": round(_subspace_overlap(v17, v29), 4),
            "procrustes_read_V_overlap": round(_subspace_overlap(r_in.T @ v17, v29), 4),
            "raw_write_U_overlap": round(_subspace_overlap(u17, u29), 4),
            "procrustes_write_U_overlap": round(_subspace_overlap(r_out.T @ u17, u29), 4),
        }

    # 3. Test Procrustes-Gauge-Aligned Sustaining Weight Edit across top-4 sustaining diffs
    procrustes_edit_res: dict[str, Any] = {}
    if sel4:
        for alpha_p in (0.5, 1.0):
            proc_clone = copy.deepcopy(m29)
            for d in sel4:
                w17 = bpd_seed17.wrappers[d.module]
                v_c = w17.V[:, d.component].detach().float().cpu().numpy()
                u_c = w17.U[d.component, :].detach().float().cpu().numpy()
                v_rot = R_in_by_mod[d.module].T @ v_c
                u_rot = R_out_by_mod[d.module].T @ u_c
                denom = max(float(np.dot(v_rot, v_rot) * np.dot(u_rot, u_rot)), 1e-8)
                w_ref = w17.W_target.detach().float().cpu().numpy()
                alpha_ref = float(u_c @ (w_ref @ v_c)) / denom
                tgt_mod = proc_clone.get_submodule(d.module)
                w_tgt = tgt_mod.weight.detach().float().cpu().numpy()
                alpha_tgt = float(u_rot @ (w_tgt @ v_rot)) / denom
                delta_rot = alpha_p * (alpha_ref - alpha_tgt) * np.outer(u_rot, v_rot)
                tgt_mod.weight.data.copy_(
                    torch.from_numpy((w_tgt + delta_rot).astype(np.float32)).to(tgt_mod.weight.device)
                )
            procrustes_edit_res[f"procrustes_k{len(sel4)}_a{alpha_p}"] = {
                "edited_components": [f"{d.module}[{d.component}]" for d in sel4],
                "interpolation": alpha_p,
                "eval": _eval_s29(proc_clone),
            }

    return {
        "source_checkpoint": "LCGRT-v3-Carry_seed17",
        "target_checkpoint": "LCGRT-v3-Carry_seed29",
        "strict_sustaining_diff_count": strict_sustaining_count,
        "top_sustaining_diffs": [
            {
                "module": d.module,
                "component": int(d.component),
                "coeff_ref_s17": round(float(d.coeff_reference), 4),
                "coeff_tgt_s29": round(float(d.coeff_target), 4),
                "coeff_gap": round(float(d.coeff_gap), 4),
                "net_sustaining_importance": round(float(d.net_sustaining_importance), 6),
                "priority_score": round(float(d.priority_score), 6),
            }
            for d in diffs[:10]
        ],
        "baseline_seed29": baseline_s29,
        "direct_weight_edits": edit_grid,
        "reverse_sign_k4": rev_res,
        "norm_matched_sham_k4": sham_agg,
        "procrustes_gauge_audit": {
            "state_r2_unaligned": round(r2_state_unaligned, 4),
            "state_r2_procrustes_aligned": round(r2_state, 4),
            "module_io_r2": io_r2_by_mod,
            "subspace_overlap_by_module": subspace_by_mod,
            "procrustes_aligned_weight_edits": procrustes_edit_res,
        },
    }

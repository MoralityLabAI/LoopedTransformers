"""LSA Dark-Fiber Rotation, BPD Visit-Decoupled & Null-Space Steering, and Real CGRT v3 for Arm 1B.

Strict split discipline:
  - Contrast vectors & `X_keep`: strictly from `train_dev` (320 systems, dist 3-8).
  - BPD `VisitDecoupledAdapter` & CGRT v3 branch scorer: strictly from `train_cgrt_hard`
    (32 disjoint systems, dist 7-9).
  - BPD null-space edit targets `(X_new, R)`: strictly from `adapt_ood`
    (16 disjoint systems, dist 9-11).
  - `val_id` (32 systems, dist 4-6) and `val_ood` (32 systems, dist 9-12) are
    STRICTLY evaluation-only and 100% Lean 4.19.0 kernel-certified!
"""
from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lcgrt_v3.common import (
    VisitDecoupledAdapter,
    bpd_nullspace_update,
    bpd_pass_component_audit,
    depth_gradient_cosines,
    keep_leak,
    split_head_fiber,
    unprotected_svd_update,
)
from ppt_gym.equality_suite import EqCase
from .dataset import StepFrame, hamming_dist
from .lean_cert import LeanBatchCertifier
from .models import (
    LoopedEqBase,
    SteeringSpec,
    collate_frames,
    compute_step_loss,
    evaluate_frames,
    slice_batch,
)
from .search import (
    CGRT_FEATURES,
    ContextConfig,
    build_cgrt_candidate_features,
    run_cgrt_suite_multi_cap,
    run_neural_suite_multi_cap,
)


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


def _strip_eval(d: dict) -> dict:
    return {k: v for k, v in d.items() if k not in ("per_item_correct", "logits_flat")}


# ---------------------------------------------------------------------------
# 1. Contraction, Spectral, LMT-03 Depth-Gradient & BPD Pass-Component Audits
# ---------------------------------------------------------------------------

def run_contraction_and_depth_diagnostics(
    model: LoopedEqBase,
    train_tensors: dict[str, torch.Tensor],
    val_ood_tensors: dict[str, torch.Tensor],
    *,
    max_K: int = 24,
    bpd_K: int = 16,
    grad_depths: tuple[int, ...] = (2, 4, 8, 12, 16),
) -> dict:
    """Run full contraction (`cos_1..24`), spectral, LMT-03 depth-grad, and BPD pass audits."""
    model.eval()
    adapter_audit = model.adapter.spectral_audit(k=8)

    n_probe = min(64, val_ood_tensors["curr_chars"].shape[0])
    probe_b = slice_batch(val_ood_tensors, torch.arange(n_probe))
    with torch.no_grad():
        out_zero = model(probe_b, K=max_K, return_trace=True)
        e_ref = out_zero["prelude_e"]
        g_rng = torch.Generator().manual_seed(20261217)
        noise_init = torch.randn(e_ref.shape, generator=g_rng, dtype=e_ref.dtype)
        e_rms = e_ref.norm(dim=-1, keepdim=True).mean()
        noise_init = noise_init * (e_rms / noise_init.norm(dim=-1, keepdim=True).mean().clamp(min=1e-6))
        out_noise = model(probe_b, K=max_K, init_state=noise_init, return_trace=True)

        s_zero = out_zero["loop_states"]
        s_noise = out_noise["loop_states"]
        cos_zn: list[float] = []
        rel_diff_zn: list[float] = []
        step_delta: list[float] = []
        for r in range(max_K):
            a = s_zero[r].float().reshape(-1, model.d_model)
            b = s_noise[r].float().reshape(-1, model.d_model)
            c = F.cosine_similarity(a, b, dim=-1).mean().item()
            rd = ((a - b).norm(dim=-1) / a.norm(dim=-1).clamp(min=1e-6)).mean().item()
            cos_zn.append(round(float(c), 5))
            rel_diff_zn.append(round(float(rd), 5))
            if r == 0:
                step_delta.append(1.0)
            else:
                prev = s_zero[r - 1].float().reshape(-1, model.d_model)
                sd = ((a - prev).norm(dim=-1) / a.norm(dim=-1).clamp(min=1e-6)).mean().item()
                step_delta.append(round(float(sd), 5))

    contraction = {
        "max_K": max_K,
        "loop_norms_zero_init": [round(x, 4) for x in out_zero["loop_norms"]],
        "loop_norms_noise_init": [round(x, 4) for x in out_noise["loop_norms"]],
        "cos_zero_vs_noise": cos_zn,
        "rel_diff_zero_vs_noise": rel_diff_zn,
        "step_delta_rel": step_delta,
        "cos_at_4": cos_zn[3],
        "cos_at_8": cos_zn[7],
        "cos_at_16": cos_zn[15],
        "cos_at_24": cos_zn[23],
    }

    # LMT-03 depth_gradient_cosines on train_dev batch
    n_grad = min(64, train_tensors["curr_chars"].shape[0])
    grad_b = slice_batch(train_tensors, torch.arange(n_grad))
    core_params = list(model.core.parameters()) + list(model.adapter.parameters())
    model.train()
    lmt03 = depth_gradient_cosines(
        core_params,
        {k: (lambda kk=k: compute_step_loss(model(grad_b, K=kk), grad_b)[0]) for k in grad_depths},
    )
    model.zero_grad(set_to_none=True)
    model.eval()

    # BPD pass-indexed component audit on core.attn.{qkv, o} and core.mlp.{w12, w3}
    acts_qkv: list[torch.Tensor] = []
    acts_o: list[torch.Tensor] = []
    acts_w12: list[torch.Tensor] = []
    acts_w3: list[torch.Tensor] = []

    hooks = [
        model.core.attn.qkv.register_forward_pre_hook(lambda _m, inp: acts_qkv.append(inp[0].detach().cpu())),
        model.core.attn.o.register_forward_pre_hook(lambda _m, inp: acts_o.append(inp[0].detach().cpu())),
        model.core.mlp.w12.register_forward_pre_hook(lambda _m, inp: acts_w12.append(inp[0].detach().cpu())),
        model.core.mlp.w3.register_forward_pre_hook(lambda _m, inp: acts_w3.append(inp[0].detach().cpu())),
    ]
    try:
        with torch.no_grad():
            model(probe_b, K=bpd_K)
    finally:
        for h in hooks:
            h.remove()

    bpd_audit = {
        "core_attn_qkv": bpd_pass_component_audit(acts_qkv, model.core.attn.qkv.weight, top_r=16),
        "core_attn_o": bpd_pass_component_audit(acts_o, model.core.attn.o.weight, top_r=16),
        "core_mlp_w12": bpd_pass_component_audit(acts_w12, model.core.mlp.w12.weight, top_r=16),
        "core_mlp_w3": bpd_pass_component_audit(acts_w3, model.core.mlp.w3.weight, top_r=16),
    }

    return {
        "arch": model.arch_name,
        "adapter_spectral": adapter_audit,
        "trajectory_contraction": contraction,
        "lmt03_depth_grad_cosines": lmt03,
        "bpd_pass_component_audit": bpd_audit,
    }


# ---------------------------------------------------------------------------
# 2. LSA Dark-Fiber Rotation Audit (`fiber_preserving_dark_patch`, final vs mid-loop)
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_train_contrast_vectors(
    model: LoopedEqBase,
    train_tensors: dict[str, torch.Tensor],
    *,
    K: int = 16,
    mid_loop_idx: int | None = None,
) -> dict:
    """Extract strictly train-only deep-optimal vs stalled/error contrast vector at mid-loop."""
    model.eval()
    mid = mid_loop_idx if mid_loop_idx is not None else max(0, K // 2 - 1)
    N = min(1536, train_tensors["curr_chars"].shape[0])
    s_list = []
    ok_list = []
    for start in range(0, N, 128):
        b = slice_batch(train_tensors, torch.arange(start, min(N, start + 128)))
        out = model(b, K=K, return_trace=True)
        s_list.append(out["loop_states"][mid])  # [B, 23, D]
        pred = out["move_logits"].argmax(dim=-1)
        ok = b["opt_mask"][torch.arange(len(pred)), pred]
        ok_list.append(ok)
    s_tr = torch.cat(s_list, dim=0)
    ok_tr = torch.cat(ok_list, dim=0)
    rem_tr = train_tensors["rem_dist"][:N]

    pos_mask = (rem_tr >= 6.0) & ok_tr
    neg_mask = (rem_tr <= 2.0) | ((rem_tr >= 6.0) & (~ok_tr))
    if pos_mask.sum() < 12 or neg_mask.sum() < 12:
        pos_mask = rem_tr >= 5.0
        neg_mask = rem_tr <= 2.0

    v_full = (s_tr[pos_mask].mean(dim=0) - s_tr[neg_mask].mean(dim=0)).detach()  # [23, D]
    eff_head_w = model.head_readout_matrix().detach()  # [16, D]
    v_obs, v_dark = split_head_fiber(v_full, eff_head_w)

    e_tot = float((v_full ** 2).sum().item())
    e_obs = float((v_obs ** 2).sum().item())
    e_dark = float((v_dark ** 2).sum().item())
    ortho_err = float(abs((v_obs * v_dark).sum().item()) / max(1e-12, e_tot))
    _, s_hw, _ = torch.linalg.svd(eff_head_w.float(), full_matrices=False)
    head_rank = int((s_hw > 1e-6 * float(s_hw[0].item())).sum().item())

    return {
        "v_full": v_full,
        "v_obs": v_obs,
        "v_dark": v_dark,
        "eff_head_w": eff_head_w,
        "meta": {
            "K": K,
            "mid_loop_idx": mid,
            "train_pos_count": int(pos_mask.sum().item()),
            "train_neg_count": int(neg_mask.sum().item()),
            "d_model": model.d_model,
            "head_rank": head_rank,
            "dark_fiber_dim": model.d_model - head_rank,
            "obs_energy_frac": round(e_obs / max(1e-12, e_tot), 4),
            "dark_energy_frac": round(e_dark / max(1e-12, e_tot), 4),
            "obs_dark_orthogonality_err": ortho_err,
        },
    }


@torch.no_grad()
def run_lsa_dark_fiber_rotation(
    model: LoopedEqBase,
    train_tensors: dict[str, torch.Tensor],
    val_ood_tensors: dict[str, torch.Tensor],
    *,
    K: int = 16,
    chord_frac: float = 0.25,
    seed: int = 17,
) -> tuple[dict, dict]:
    """Compare exact `fiber_preserving_dark_patch` at final loop (r=K-1, ~0 delta) vs mid-loop (r=K//2-1)."""
    vecs = extract_train_contrast_vectors(model, train_tensors, K=K)
    eff_head_w = vecs["eff_head_w"]

    base = evaluate_frames(model, val_ood_tensors, K=K)
    base_lg = base["logits_flat"]

    rng = torch.Generator().manual_seed(seed + 404)
    rand_dir = torch.randn(vecs["v_full"].shape, generator=rng)
    _, rand_dark = split_head_fiber(rand_dir, eff_head_w)

    by_pos: dict[str, dict] = {}
    # Evaluate mid-loop at both r=K//2-1 (8 loops remaining at K=16) and r=K-4 (3 loops remaining)
    # plus final loop r=K-1 (0 loops remaining -> exact ~0 delta verifying ker(P_head) orthogonality!)
    positions = [
        ("mid_loop", max(0, K // 2 - 1)),
        ("late_mid_loop", max(0, K - 4)),
        ("final_loop", K - 1),
    ]
    for pos_name, loop_idx in positions:
        pos_res = {}
        specs = [
            ("dark_fiber_exact", SteeringSpec(vecs["v_dark"][None], chord_frac=chord_frac, loop_idx=loop_idx, fiber_head_weight=eff_head_w)),
            ("obs_fiber", SteeringSpec(vecs["v_obs"][None], chord_frac=chord_frac, loop_idx=loop_idx)),
            ("full_tangent", SteeringSpec(vecs["v_full"][None], chord_frac=chord_frac, loop_idx=loop_idx)),
            ("matched_dark_sham", SteeringSpec(rand_dark[None], chord_frac=chord_frac, loop_idx=loop_idx, fiber_head_weight=eff_head_w)),
            ("matched_tangent_sham", SteeringSpec(rand_dir[None], chord_frac=chord_frac, loop_idx=loop_idx)),
            ("pure_radial_control", SteeringSpec(vecs["v_full"][None], chord_frac=chord_frac, loop_idx=loop_idx, pure_radial=True)),
        ]
        for label, sp in specs:
            r = evaluate_frames(model, val_ood_tensors, K=K, steer=sp)
            diff = (r["logits_flat"] - base_lg).abs()
            pos_res[label] = {
                "move_top1_acc": r["move_top1_acc"],
                "acc_delta": round(r["move_top1_acc"] - base["move_top1_acc"], 4),
                "detour_mae": r["detour_mae"],
                "mean_margin": r["mean_margin"],
                "margin_delta": round(r["mean_margin"] - base["mean_margin"], 4),
                "mean_abs_logit_delta": round(float(diff.mean().item()), 6) if diff.numel() else 0.0,
                "max_abs_logit_delta": round(float(diff.max().item()), 6) if diff.numel() else 0.0,
                "max_radius_rel_err": r["max_radius_rel_err"],
                "max_head_invariance_err": r["max_head_invariance_err"],
            }
        by_pos[pos_name] = pos_res

    report = {
        "arch": model.arch_name,
        "K": K,
        "chord_frac": chord_frac,
        "meta": vecs["meta"],
        "base": _strip_eval(base),
        "by_position": by_pos,
    }
    return report, vecs


# ---------------------------------------------------------------------------
# 3. BPD Visit-Decoupled Adapters (`early_only`, `late_only`, `shared_all`)
# ---------------------------------------------------------------------------

def fit_visit_decoupled_adapter(
    model: LoopedEqBase,
    train_cgrt_tensors: dict[str, torch.Tensor],
    *,
    mode: str = "late_only",
    rank: int = 8,
    K: int = 16,
    steps: int = 45,
    batch_size: int = 48,
    lr: float = 8e-3,
    seed: int = 17,
) -> VisitDecoupledAdapter:
    """Fit a frozen-base BPD VisitDecoupledAdapter strictly on `train_cgrt_hard`."""
    torch.manual_seed(seed + {"early_only": 1, "late_only": 2, "shared_all": 3}[mode])
    rng = np.random.default_rng(seed + 901)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    adapter = VisitDecoupledAdapter(model.d_model, rank=rank, mode=mode)
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=1e-2)
    N = train_cgrt_tensors["curr_chars"].shape[0]

    for _ in range(steps):
        idx = torch.from_numpy(rng.integers(0, N, size=min(batch_size, N)))
        b = slice_batch(train_cgrt_tensors, idx)
        opt.zero_grad(set_to_none=True)
        out = model(b, K=K, visit_adapter=adapter)
        loss, _ = compute_step_loss(out, b)
        loss.backward()
        nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt.step()

    for p in model.parameters():
        p.requires_grad_(True)
    adapter.eval()
    return adapter


def run_visit_decoupled_experiment(
    model: LoopedEqBase,
    train_cgrt_tensors: dict[str, torch.Tensor],
    val_id_cases: list[EqCase],
    val_ood_cases: list[EqCase],
    val_id_tensors: dict[str, torch.Tensor],
    val_ood_tensors: dict[str, torch.Tensor],
    certifier: LeanBatchCertifier,
    *,
    K_eval: int = 16,
    caps: tuple[int, ...] = (32, 64),
    seed: int = 17,
) -> tuple[dict, dict, dict[str, VisitDecoupledAdapter]]:
    """Fit `early_only`, `late_only`, `shared_all` on `train_cgrt_hard`; eval on `val_id` & `val_ood`."""
    base_id = evaluate_frames(model, val_id_tensors, K=K_eval)
    base_ood = evaluate_frames(model, val_ood_tensors, K=K_eval)
    base_cgrt = evaluate_frames(model, train_cgrt_tensors, K=K_eval)

    # Split train_cgrt_hard frames 75/25 strictly inside train_cgrt_hard for leak-free mode selection!
    N_c = train_cgrt_tensors["curr_chars"].shape[0]
    n_fit = max(16, int(0.75 * N_c))
    fit_t = slice_batch(train_cgrt_tensors, torch.arange(0, n_fit))
    sel_t = slice_batch(train_cgrt_tensors, torch.arange(n_fit, N_c)) if n_fit < N_c else fit_t

    modes_out: dict[str, dict] = {}
    raw_records: dict[str, dict] = {}
    adapters: dict[str, VisitDecoupledAdapter] = {}
    sel_scores: dict[str, float] = {}

    for mode in ("early_only", "late_only", "shared_all"):
        # Fit on fit_t to select mode cleanly, then refit on all train_cgrt_tensors for deployment
        adp_sel = fit_visit_decoupled_adapter(model, fit_t, mode=mode, rank=8, K=K_eval, steps=40, seed=seed)
        sel_ev = evaluate_frames(model, sel_t, K=K_eval, visit_adapter=adp_sel)
        sel_scores[mode] = float(sel_ev["move_top1_acc"]) - 0.1 * float(sel_ev["detour_mae"])

        adp = fit_visit_decoupled_adapter(model, train_cgrt_tensors, mode=mode, rank=8, K=K_eval, steps=45, seed=seed)
        adapters[mode] = adp

        id_ev = evaluate_frames(model, val_id_tensors, K=K_eval, visit_adapter=adp)
        ood_ev = evaluate_frames(model, val_ood_tensors, K=K_eval, visit_adapter=adp)
        cgrt_ev = evaluate_frames(model, train_cgrt_tensors, K=K_eval, visit_adapter=adp)
        id_drift = float((id_ev["logits_flat"] - base_id["logits_flat"]).abs().mean().item())

        id_rec = run_neural_suite_multi_cap(model, val_id_cases, caps, certifier=certifier, K=K_eval, visit_adapter=adp)
        ood_rec = run_neural_suite_multi_cap(model, val_ood_cases, caps, certifier=certifier, K=K_eval, visit_adapter=adp)

        modes_out[mode] = {
            "params": sum(p.numel() for p in adp.parameters()),
            "train_cgrt_sel_score": round(sel_scores[mode], 4),
            "train_cgrt_acc": cgrt_ev["move_top1_acc"],
            "val_id_offline": _strip_eval(id_ev),
            "val_id_logit_drift": round(id_drift, 5),
            "val_id_collateral": _collateral_and_recovery(base_id["per_item_correct"], id_ev["per_item_correct"]),
            "val_ood_offline": _strip_eval(ood_ev),
            "val_ood_recovery": _collateral_and_recovery(base_ood["per_item_correct"], ood_ev["per_item_correct"]),
        }
        raw_records[mode] = {"val_id": id_rec, "val_ood": ood_rec}

    # Select best visit-decoupled mode (early_only vs late_only) strictly by train_cgrt_hard holdout score
    best_vd_mode = max(("early_only", "late_only"), key=lambda m: sel_scores[m])

    summary = {
        "K_eval": K_eval,
        "rank": 8,
        "selected_visit_decoupled_mode": best_vd_mode,
        "base": {
            "train_cgrt_acc": base_cgrt["move_top1_acc"],
            "val_id_offline": _strip_eval(base_id),
            "val_ood_offline": _strip_eval(base_ood),
        },
        "modes": modes_out,
    }
    return summary, raw_records, adapters


# ---------------------------------------------------------------------------
# 4. Real CGRT v3 Multi-Context Pipeline (Branch Scorer 5-fold CV AUC + Search)
# ---------------------------------------------------------------------------

def roc_auc_score_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    pos = y == 1
    neg = y == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = s[order]
    i = 0
    n = len(sorted_s)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def fit_l2_logistic(X: np.ndarray, y: np.ndarray, l2: float = 2.0) -> np.ndarray:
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


def fit_cgrt_branch_scorer(traces: list[dict], l2: float = 2.0, n_folds: int = 5, seed: int = 17) -> dict:
    """Fit L2-regularized logistic branch scorer with case-grouped 5-fold CV AUC."""
    X = np.array([[row["feat"][k] for k in CGRT_FEATURES] for row in traces], dtype=np.float64)
    y = np.array([row["label"] for row in traces], dtype=np.int64)
    n = len(y)
    mu = X[:, :-1].mean(axis=0)
    sd = np.maximum(X[:, :-1].std(axis=0), 1e-6)
    Xs = np.ones_like(X)
    Xs[:, :-1] = (X[:, :-1] - mu) / sd

    roots = sorted({row["case_root"] for row in traces})
    rng = random.Random(seed)
    rng.shuffle(roots)
    fold_of = {r: i % n_folds for i, r in enumerate(roots)}
    row_folds = np.array([fold_of[row["case_root"]] for row in traces])

    oof_scores = np.zeros(n, dtype=np.float64)
    for f in range(n_folds):
        tr = row_folds != f
        va = row_folds == f
        if va.sum() == 0 or tr.sum() == 0:
            continue
        wf = fit_l2_logistic(Xs[tr], y[tr], l2=l2)
        oof_scores[va] = Xs[va] @ wf

    cv_auc = roc_auc_score_np(y, oof_scores)
    w_std = fit_l2_logistic(Xs, y, l2=l2)
    train_auc = roc_auc_score_np(y, Xs @ w_std)

    w_raw = np.zeros_like(w_std)
    w_raw[:-1] = w_std[:-1] / sd
    w_raw[-1] = w_std[-1] - float(np.dot(w_std[:-1], mu / sd))
    branch_w = {k: float(w_raw[i]) for i, k in enumerate(CGRT_FEATURES)}
    return {
        "n_rows": n,
        "n_pos": int(y.sum()),
        "n_neg": int((y == 0).sum()),
        "cv_auc": round(cv_auc, 4),
        "train_auc": round(train_auc, 4),
        "weights_raw": {k: round(v, 4) for k, v in branch_w.items()},
        "weights_std": {k: round(float(w_std[i]), 4) for i, k in enumerate(CGRT_FEATURES)},
        "branch_w": branch_w,
    }


@torch.no_grad()
def collect_cgrt_hard_traces(
    model: LoopedEqBase,
    hard_frames: list[StepFrame],
    contexts: list[ContextConfig],
) -> tuple[list[dict], dict]:
    """Run all 3 contexts on `train_cgrt_hard` frames and build branch-scorer training traces."""
    model.eval()
    tensors = collate_frames(hard_frames)
    ctx_outs = [
        model(
            tensors,
            K=cfg.K,
            radial_scale=cfg.radial_scale,
            steer=cfg.steer,
            visit_adapter=cfg.visit_adapter,
        )
        for cfg in contexts
    ]

    traces: list[dict] = []
    ctx_correct = [0] * len(contexts)
    n_disagree = 0
    ctx2_diffs: list[float] = []
    ctx3_diffs: list[float] = []

    for i, fr in enumerate(hard_frames):
        n_c = len(fr.candidates)
        h_w = hamming_dist(fr.current_word, fr.goal_word)
        opt_set = set(fr.optimal_indices)
        ctx_lps = np.stack(
            [F.log_softmax(o["move_logits"][i, :n_c], dim=-1).cpu().numpy() for o in ctx_outs],
            axis=0,
        )
        ctx_srs = np.stack(
            [torch.sigmoid(o["step_red_logits"][i, :n_c]).cpu().numpy() for o in ctx_outs],
            axis=0,
        )
        ctx_dds = np.stack(
            [o["delta_d_pred"][i, :n_c].cpu().numpy() for o in ctx_outs],
            axis=0,
        )
        tops = ctx_lps.argmax(axis=1)
        for ci in range(len(contexts)):
            if int(tops[ci]) in opt_set:
                ctx_correct[ci] += 1
        if len(set(int(t) for t in tops)) > 1:
            n_disagree += 1
        dh_norms = [(hamming_dist(m.next_word, fr.goal_word) - h_w) / 2.0 for m in fr.candidates]
        feats = build_cgrt_candidate_features(ctx_lps, ctx_srs, ctx_dds, dh_norms)
        for j, feat in enumerate(feats):
            ctx2_diffs.append(abs(feat["ctx2_minus_ctx1"]))
            ctx3_diffs.append(abs(feat["ctx3_minus_ctx1"]))
            traces.append(
                {
                    "case_root": fr.case_root,
                    "rem_dist": fr.rem_dist,
                    "feat": feat,
                    "label": int(j in opt_set),
                }
            )

    n_fr = max(1, len(hard_frames))
    diag = {
        "n_frames": len(hard_frames),
        "single_ctx_top1_acc": {
            cfg.name: round(ctx_correct[ci] / n_fr, 4) for ci, cfg in enumerate(contexts)
        },
        "frame_top1_disagreement_rate": round(n_disagree / n_fr, 4),
        "mean_abs_ctx2_minus_ctx1_logp": round(float(np.mean(ctx2_diffs)), 4) if ctx2_diffs else 0.0,
        "mean_abs_ctx3_minus_ctx1_logp": round(float(np.mean(ctx3_diffs)), 4) if ctx3_diffs else 0.0,
    }
    return traces, diag


def run_cgrt_v3_pipeline(
    model: LoopedEqBase,
    train_cgrt_hard_frames: list[StepFrame],
    val_id_cases: list[EqCase],
    val_ood_cases: list[EqCase],
    certifier: LeanBatchCertifier,
    *,
    vecs: dict,
    visit_adapter: VisitDecoupledAdapter | None,
    chord_frac: float = 0.25,
    caps: tuple[int, ...] = (16, 32, 64),
    seed: int = 17,
) -> tuple[dict, dict]:
    """Run Real CGRT v3 vs `best_K8`, `best_K16`, FLOP-matched `best_K24`, and `cgrt_shuf`."""
    eff_head_w = vecs["eff_head_w"]
    ctx1 = ContextConfig(name="ctx1_base_K8", K=8, radial_scale=1.0)
    ctx2 = ContextConfig(name="ctx2_deep_radial_K16_r1.25", K=16, radial_scale=1.25)
    ctx3 = ContextConfig(
        name="ctx3_dark_bpd_K16",
        K=16,
        radial_scale=1.0,
        steer=SteeringSpec(vecs["v_dark"][None], chord_frac=chord_frac, loop_idx=12, fiber_head_weight=eff_head_w),
        visit_adapter=visit_adapter,
    )
    contexts = [ctx1, ctx2, ctx3]

    traces, trace_diag = collect_cgrt_hard_traces(model, train_cgrt_hard_frames, contexts)
    scorer_fit = fit_cgrt_branch_scorer(traces, l2=2.0, n_folds=5, seed=seed)
    branch_w = scorer_fit["branch_w"]

    raw_records: dict[str, dict] = {}
    for split_name, cases in (("val_id", val_id_cases), ("val_ood", val_ood_cases)):
        raw_records[split_name] = {
            "best_K8": run_neural_suite_multi_cap(model, cases, caps, certifier=certifier, K=8),
            "best_K16": run_neural_suite_multi_cap(model, cases, caps, certifier=certifier, K=16),
            "best_K24_flop_matched": run_neural_suite_multi_cap(model, cases, caps, certifier=certifier, K=24),
            "ctx2_only_K16_r1.25": run_neural_suite_multi_cap(model, cases, caps, certifier=certifier, K=16, radial_scale=1.25),
            "ctx3_only_steered_K16": run_neural_suite_multi_cap(
                model, cases, caps, certifier=certifier, K=16, steer=ctx3.steer, visit_adapter=ctx3.visit_adapter
            ),
            "cgrt_v3": run_cgrt_suite_multi_cap(
                model, cases, caps, certifier=certifier, contexts=contexts, branch_w=branch_w, shuffle_siblings=False, seed=seed
            ),
            "cgrt_shuf": run_cgrt_suite_multi_cap(
                model, cases, caps, certifier=certifier, contexts=contexts, branch_w=branch_w, shuffle_siblings=True, seed=seed + 101
            ),
        }

    report = {
        "contexts": [c.name for c in contexts],
        "train_cgrt_hard_diagnostics": trace_diag,
        "branch_scorer": {k: v for k, v in scorer_fit.items() if k != "branch_w"},
    }
    return report, raw_records


# ---------------------------------------------------------------------------
# 5. BPD Null-Space Protected Steering (`adapt_ood` targets, `train_dev` keep)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _collect_keep_and_adapt_matrices(
    model: LoopedEqBase,
    train_tensors: dict[str, torch.Tensor],
    adapt_ood_tensors: dict[str, torch.Tensor],
    *,
    eval_K: int = 16,
    seed: int = 17,
) -> dict:
    """Extract `X_keep` strictly from solved `train_dev` states and `(X_new, R)` strictly from `adapt_ood`."""
    model.eval()
    w = model.readout.move_out.weight.detach().double().cpu().numpy().reshape(-1)
    d_in = len(w)

    keep_rows: list[np.ndarray] = []
    N_tr = min(2048, train_tensors["curr_chars"].shape[0])
    for start in range(0, N_tr, 128):
        b = slice_batch(train_tensors, torch.arange(start, min(N_tr, start + 128)))
        out = model(b, K=eval_K, return_move_feats=True)
        logits = out["move_logits"].cpu().numpy()
        feats = out["move_feats"].double().cpu().numpy()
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
            if bool(opt_mask[i, pred]) and (3.0 <= rem[i] <= 6.0):
                best_nonopt = int(nonopt_idx[np.argmax(logits[i, nonopt_idx])])
                keep_rows.append(feats[i, pred] - feats[i, best_nonopt])

    # Collect (X_new, R) strictly from adapt_ood hard failures / low-margin states!
    new_rows: list[np.ndarray] = []
    new_resids: list[float] = []
    sham_rows: list[np.ndarray] = []
    sham_resids: list[float] = []
    rng = np.random.default_rng(seed + 777)

    N_ad = adapt_ood_tensors["curr_chars"].shape[0]
    for start in range(0, N_ad, 128):
        b = slice_batch(adapt_ood_tensors, torch.arange(start, min(N_ad, start + 128)))
        out = model(b, K=eval_K, return_move_feats=True)
        logits = out["move_logits"].cpu().numpy()
        feats = out["move_feats"].double().cpu().numpy()
        cand_mask = b["cand_mask"].cpu().numpy()
        opt_mask = (b["opt_mask"] & b["cand_mask"]).cpu().numpy()
        for i in range(logits.shape[0]):
            valid_idx = np.where(cand_mask[i])[0]
            opt_idx = np.where(opt_mask[i])[0]
            nonopt_idx = np.where(cand_mask[i] & (~opt_mask[i]))[0]
            if len(opt_idx) == 0 or len(nonopt_idx) == 0:
                continue
            best_opt = int(opt_idx[np.argmax(logits[i, opt_idx])])
            best_nonopt = int(nonopt_idx[np.argmax(logits[i, nonopt_idx])])
            x_row = feats[i, best_opt] - feats[i, best_nonopt]
            curr_margin = float(np.dot(w, x_row))
            # Focus on hard failures or low-margin adapt_ood states (margin < 2.0)
            if curr_margin < 2.0:
                resid = max(0.5, 3.0 - curr_margin)
                new_rows.append(x_row)
                new_resids.append(resid)
                fake_opt = int(rng.choice(nonopt_idx))
                other_pool = [j for j in valid_idx if j != fake_opt]
                fake_neg = int(rng.choice(other_pool))
                sham_rows.append(feats[i, fake_opt] - feats[i, fake_neg])
                sham_resids.append(resid)

    X_keep_full = np.stack(keep_rows, axis=0) if keep_rows else np.zeros((0, d_in), dtype=np.float64)
    X_new = np.stack(new_rows, axis=0) if new_rows else np.zeros((0, d_in), dtype=np.float64)
    R = np.asarray(new_resids, dtype=np.float64)[:, None]
    X_sham = np.stack(sham_rows, axis=0) if sham_rows else np.zeros((0, d_in), dtype=np.float64)
    R_sham = np.asarray(sham_resids, dtype=np.float64)[:, None]

    # Exact rank-deficient subset (n_keep = 80 < 128) verifying machine-precision float64 leak ~ 1e-16
    n_exact = min(len(X_keep_full), d_in - 48)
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
    model: LoopedEqBase,
    train_tensors: dict[str, torch.Tensor],
    adapt_ood_tensors: dict[str, torch.Tensor],
    val_id_cases: list[EqCase],
    val_ood_cases: list[EqCase],
    val_id_tensors: dict[str, torch.Tensor],
    val_ood_tensors: dict[str, torch.Tensor],
    certifier: LeanBatchCertifier,
    *,
    eval_K: int = 16,
    ridge_rel: float = 1e-2,
    caps: tuple[int, ...] = (32, 64),
    seed: int = 17,
) -> tuple[dict, dict]:
    """Compare BPD Null-Space Protection (exact & full95) vs Unprotected SVD vs Label-Shuffled Sham."""
    model.eval()
    mats = _collect_keep_and_adapt_matrices(model, train_tensors, adapt_ood_tensors, eval_K=eval_K, seed=seed)
    Xk_full = mats["X_keep_full"]
    Xk_exact = mats["X_keep_exact"]
    Xn = mats["X_new"]
    R = mats["R"]
    X_sham = mats["X_sham"]
    R_sham = mats["R_sham"]
    base_w_norm = mats["base_w_norm"]

    base_id = evaluate_frames(model, val_id_tensors, K=eval_K)
    base_ad = evaluate_frames(model, adapt_ood_tensors, K=eval_K)
    base_ood = evaluate_frames(model, val_ood_tensors, K=eval_K)

    max_edit_norm = max(0.75, 0.75 * base_w_norm)

    D_bpd_exact, info_bpd_exact = bpd_nullspace_update(
        Xk_exact, Xn, R, ridge_rel=ridge_rel, max_norm=max_edit_norm
    )
    D_bpd_full, info_bpd_full = bpd_nullspace_update(
        Xk_full, Xn, R, ridge_rel=ridge_rel, keep_energy_frac=0.95, max_norm=max_edit_norm
    )
    D_unp_raw, info_unp_raw = unprotected_svd_update(Xn, R, ridge_rel=ridge_rel)
    D_unp_matched, info_unp_matched = unprotected_svd_update(
        Xn, R, ridge_rel=ridge_rel, max_norm=max(1e-6, info_bpd_full["edit_frob"])
    )
    D_sham, info_sham = bpd_nullspace_update(
        Xk_full, X_sham, R_sham, ridge_rel=ridge_rel, keep_energy_frac=0.95, max_norm=max(1e-6, info_bpd_full["edit_frob"])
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
            ad_off = evaluate_frames(model, adapt_ood_tensors, K=eval_K)
            ood_off = evaluate_frames(model, val_ood_tensors, K=eval_K)

            id_rec = run_neural_suite_multi_cap(model, val_id_cases, caps, certifier=certifier, K=eval_K)
            ood_rec = run_neural_suite_multi_cap(model, val_ood_cases, caps, certifier=certifier, K=eval_K)

            results[name] = {
                "edit_frob": round(float(np.linalg.norm(D)), 5),
                "raw_frob": round(float(info.get("raw_frob", np.linalg.norm(D))), 5),
                "keep_rank": info.get("keep_rank"),
                "null_dim": info.get("null_dim"),
                "keep_leak_exact_subset": float(keep_leak(Xk_exact, D)),
                "keep_leak_full_id": float(keep_leak(Xk_full, D)),
                "target_resid_rel": round(float(info["target_resid_rel"]), 4) if "target_resid_rel" in info else None,
                "val_id_offline": _strip_eval(id_off),
                "adapt_ood_offline": _strip_eval(ad_off),
                "val_ood_offline": _strip_eval(ood_off),
                "val_id_collateral": _collateral_and_recovery(base_id["per_item_correct"], id_off["per_item_correct"]),
                "adapt_ood_recovery": _collateral_and_recovery(base_ad["per_item_correct"], ad_off["per_item_correct"]),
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
        "n_new_adapt_ood": int(Xn.shape[0]),
        "baseline_val_id_acc": base_id["move_top1_acc"],
        "baseline_adapt_ood_acc": base_ad["move_top1_acc"],
        "baseline_val_ood_acc": base_ood["move_top1_acc"],
    }
    return {"meta": meta, "edits": results}, raw_records

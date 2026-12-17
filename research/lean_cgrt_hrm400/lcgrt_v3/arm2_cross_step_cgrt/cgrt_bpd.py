"""Real CGRT v3 (mechanistically distinct contexts), LSA fiber audits, and BPD steering.

Implements Protocol 3 of Arm 2 strictly on top of `lcgrt_v3/common.py`:
  1. Train-only provable-vs-decoy steering vector extraction + `split_head_fiber`
     (`im(P_head)` vs `ker(P_head)` dark fiber) + `sphere_preserving_patch` vs
     `matched_tangent_sham` vs `pure_radial_control` causal audit.
  2. Real CGRT v3 multi-context search (`ctx1` base K=8, `ctx2` deep/radial K=16 r=1.25,
     `ctx3` LSA/BPD-steered K=16) with regularized logistic branch scorer trained on
     imperfect hard dev traces (`train_cgrt_hard`, verified AUC < 1.0), compared against
     `best` (K=8, K=16, FLOP-matched K=24, loop-sum K=40) and `cgrt_shuf`.
  3. `bpd_pass_component_audit` (`early_late_profile_cos`) + `depth_gradient_cosines`
     (LMT-03) + `ContractiveAdapter.spectral_audit()`.
  4. BPD visit-decoupled low-rank residual steering (`late_only` vs `early_only` vs
     `shared_all`).
  5. BPD null-space protected readout update (`bpd_nullspace_update` vs
     `unprotected_svd_update` vs `label_shuffled_sham`) measuring `keep_leak`,
     collateral corruption on `val_id`, direct recovery on `adapt_deep`, and
     unseen OOD transfer on `val_deep_ood`.
"""
from __future__ import annotations

import copy
import math
import random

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
from lcgrt_v3.arm2_cross_step_cgrt.models import (
    Arm2Example,
    SteeringSpec,
    VisitDecoupledAdapter,
    collate_arm2,
)
from lcgrt_v3.arm2_cross_step_cgrt.train_eval import (
    CGRT_FEATURES,
    ContextConfig,
    build_single_step_examples,
    evaluate_split,
    policy_and_atom_loss,
)


# ---------------------------------------------------------------------------
# 1. Pure-NumPy ROC-AUC & L2 Logistic Regression (for CGRT v3 Branch Scorer)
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
    # Handle ties with average ranks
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
    sum_pos = float(ranks[pos].sum())
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def fit_l2_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1.0, steps: int = 300, lr: float = 0.2) -> np.ndarray:
    """Fit L2-regularized logistic regression (bias unregularized in last column)."""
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
    """Fit regularized logistic regression on multi-context search traces with 5-fold CV AUC."""
    X = np.array([[row["feat"][k] for k in CGRT_FEATURES] for row in traces], dtype=np.float64)
    y = np.array([row["label"] for row in traces], dtype=np.int64)
    n = len(y)
    # Standardize non-bias features for stable optimization, then map weights back to raw scale
    mu = X[:, :-1].mean(axis=0)
    sd = np.maximum(X[:, :-1].std(axis=0), 1e-6)
    Xs = np.ones_like(X)
    Xs[:, :-1] = (X[:, :-1] - mu) / sd

    # Stratified-by-theorem (group) CV so traces from the same theorem never split across train/val
    tids = sorted({row["tid"] for row in traces})
    rng = random.Random(seed)
    rng.shuffle(tids)
    fold_of = {tid: i % n_folds for i, tid in enumerate(tids)}
    row_folds = np.array([fold_of[row["tid"]] for row in traces])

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

    # Map standardized weights back to raw CGRT_FEATURES scale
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


# ---------------------------------------------------------------------------
# 2. LSA Steering Vector Extraction & Fiber / Sham / Radial Audit
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_train_steering_vectors(
    model: nn.Module,
    train_exs: list[Arm2Example],
    *,
    K: int = 8,
    device: str = "cpu",
) -> dict:
    """Compute strictly train-only provable-vs-decoy rule hidden state contrast at mid-loop.

    Splits into `im(P_head)` (observable) and `ker(P_head)` (dark fiber) via `split_head_fiber`.
    """
    model.eval()
    opt_states = []
    dec_states = []
    mid = max(0, K // 2 - 1)
    for i in range(0, len(train_exs), 16):
        batch = train_exs[i : i + 16]
        b = collate_arm2(batch, device=device)
        out = model(b, K=K, record_loop_acts=True)
        # Capture state at mid-loop (after core step `mid`, i.e., input to loop `mid+1` or final)
        # `loop_acts[r]` is adapter output entering core at loop r; use mid+1 (post-core mid) if available
        acts = out["loop_acts"]
        s_mid = acts[min(mid + 1, len(acts) - 1)]  # [B, N, D]
        opt_m = b["optimal"] & b["legal"]
        dec_m = (~b["optimal"]) & b["legal"]
        if opt_m.any():
            opt_states.append(s_mid[opt_m].cpu())
        if dec_m.any():
            dec_states.append(s_mid[dec_m].cpu())

    v_opt = torch.cat(opt_states, dim=0).mean(dim=0)
    v_dec = torch.cat(dec_states, dim=0).mean(dim=0)
    v_full = v_opt - v_dec
    v_full_norm = float(v_full.norm().item())
    if v_full_norm > 1e-8:
        v_full = v_full / v_full_norm

    head_w = (
        model.readout.head_proj.weight.detach().cpu()
        * model.readout.norm.weight.detach().cpu()[None, :]
    )  # [head_rank, D] exact effective readout map on s / rms(s)
    v_obs, v_dark = split_head_fiber(v_full, head_w)
    obs_frac = float(v_obs.norm().item() ** 2)
    dark_frac = float(v_dark.norm().item() ** 2)

    return {
        "v_full": v_full,
        "v_obs": v_obs / max(1e-8, float(v_obs.norm().item())),
        "v_dark": v_dark / max(1e-8, float(v_dark.norm().item())),
        "raw_contrast_norm": round(v_full_norm, 5),
        "obs_energy_frac": round(obs_frac, 4),
        "dark_energy_frac": round(dark_frac, 4),
        "head_rank": int(head_w.shape[0]),
        "d_model": int(head_w.shape[1]),
    }


@torch.no_grad()
def step_top1_and_margin(
    model: nn.Module,
    exs: list[Arm2Example],
    *,
    K: int = 16,
    radial_scale: float = 1.0,
    steer: SteeringSpec | None = None,
    visit_adapter: VisitDecoupledAdapter | None = None,
    device: str = "cpu",
) -> dict:
    """Evaluate single-step decision accuracy and opt-vs-decoy logit margin."""
    model.eval()
    correct = 0
    total = 0
    margins: list[float] = []
    logits_all: list[torch.Tensor] = []
    rad_errs: list[float] = []
    chords: list[float] = []

    for i in range(0, len(exs), 16):
        batch = exs[i : i + 16]
        b = collate_arm2(batch, device=device)
        out = model(
            b, K=K, radial_scale=radial_scale, steer=steer, visit_adapter=visit_adapter,
        )
        if "steer_stats" in out and "radius_rel_err" in out["steer_stats"]:
            rad_errs.append(out["steer_stats"]["radius_rel_err"])
            chords.append(out["steer_stats"]["mean_chord_frac"])
        lg = out["logits"]
        for j in range(len(batch)):
            leg = b["legal"][j]
            opt = b["optimal"][j]
            if int(leg.sum().item()) <= 1 or not opt.any():
                continue
            pred = int(lg[j].argmax().item())
            correct += int(bool(opt[pred].item()))
            total += 1
            dec = leg & (~opt)
            if dec.any():
                m = float(lg[j][opt].max().item() - lg[j][dec].max().item())
                margins.append(m)
            logits_all.append(lg[j][leg].detach().cpu())

    return {
        "n": total,
        "top1_acc": round(correct / max(1, total), 4),
        "mean_margin": round(float(np.mean(margins)), 4) if margins else 0.0,
        "max_radius_rel_err": float(max(rad_errs)) if rad_errs else 0.0,
        "mean_chord_frac": round(float(np.mean(chords)), 5) if chords else 0.0,
        "logits_flat": torch.cat(logits_all) if logits_all else torch.zeros(0),
    }


@torch.no_grad()
def audit_lsa_fibers(
    model: nn.Module,
    eval_exs: list[Arm2Example],
    vecs: dict,
    *,
    K: int = 16,
    chord_frac: float = 0.25,
    seed: int = 17,
    device: str = "cpu",
) -> dict:
    """Compare dark-fiber vs observable-fiber vs full-tangent vs matched sham vs pure radial
    at BOTH mid-loop (r = K//2 - 1) and final loop (r = K - 1).

    At r = K - 1, `dark_fiber` MUST have exact 0.0 logit delta (proving ker(P_head)
    orthogonality), while at r = K//2 - 1 the recurrent core rotates it into im(P_head)!
    """
    base = step_top1_and_margin(model, eval_exs, K=K, device=device)
    base_lg = base["logits_flat"]

    rng = torch.Generator(device="cpu").manual_seed(seed + 404)
    rand_dir = torch.randn(vecs["v_full"].shape, generator=rng)
    eff_head_w = (
        model.readout.head_proj.weight.detach().cpu()
        * model.readout.norm.weight.detach().cpu()[None, :]
    )
    _, rand_dark = split_head_fiber(rand_dir, eff_head_w)

    results = {
        "base": {k: v for k, v in base.items() if k != "logits_flat"},
        "chord_frac": chord_frac,
        "by_position": {},
    }
    for pos_name, loop_idx in [("mid_loop", max(0, K // 2 - 1)), ("final_loop", K - 1)]:
        pos_out = {}
        specs = [
            ("dark_fiber_exact", SteeringSpec(vecs["v_dark"], chord_frac=chord_frac, loop_idx=loop_idx, fiber_head_weight=eff_head_w)),
            ("obs_fiber", SteeringSpec(vecs["v_obs"], chord_frac=chord_frac, loop_idx=loop_idx)),
            ("full_tangent", SteeringSpec(vecs["v_full"], chord_frac=chord_frac, loop_idx=loop_idx)),
            ("matched_tangent_sham", SteeringSpec(rand_dir, chord_frac=chord_frac, loop_idx=loop_idx)),
            ("matched_dark_sham", SteeringSpec(rand_dark, chord_frac=chord_frac, loop_idx=loop_idx, fiber_head_weight=eff_head_w)),
            ("pure_radial_control", SteeringSpec(vecs["v_full"], chord_frac=chord_frac, loop_idx=loop_idx, pure_radial=True)),
        ]
        for label, sp in specs:
            r = step_top1_and_margin(model, eval_exs, K=K, steer=sp, device=device)
            diff = (r["logits_flat"] - base_lg).abs()
            pos_out[label] = {
                "top1_acc": r["top1_acc"],
                "mean_margin": r["mean_margin"],
                "margin_delta": round(r["mean_margin"] - base["mean_margin"], 4),
                "mean_abs_logit_delta": round(float(diff.mean().item()), 6) if diff.numel() else 0.0,
                "max_abs_logit_delta": round(float(diff.max().item()), 6) if diff.numel() else 0.0,
                "max_radius_rel_err": r["max_radius_rel_err"],
            }
        results["by_position"][pos_name] = pos_out
    return results


# ---------------------------------------------------------------------------
# 3. BPD Pass-Indexed Component Audit & LMT-03 Depth-Gradient Cosines
# ---------------------------------------------------------------------------

def run_bpd_core_audits(
    model: nn.Module,
    audit_exs: list[Arm2Example],
    *,
    K_audit: int = 16,
    grad_depths: tuple[int, ...] = (4, 8, 12, 16),
    device: str = "cpu",
) -> dict:
    """Run `bpd_pass_component_audit`, `depth_gradient_cosines`, and `spectral_audit`."""
    model.eval()
    sub = audit_exs[:16]
    b = collate_arm2(sub, device=device)

    with torch.no_grad():
        out = model(b, K=K_audit, record_loop_acts=True)
        acts_in = out["loop_acts"]  # list of K_audit tensors [B, N, D] entering core.norm1
        # Collect exact inputs to core.attn.qkv (after norm1) and core.mlp.w12 (after norm3)
        qkv_acts = [model.core.norm1(a) for a in acts_in]
        onehot = F.one_hot(b["etype"], 12).to(b["x"].dtype)
        mask = model.core.attn.make_edge_bias(onehot, b["etype"] == 0)
        mlp_acts = []
        for a in acts_in:
            x1 = model.core.norm2(a + model.core.attn(model.core.norm1(a), attn_mask=mask))
            mlp_acts.append(model.core.norm3(x1))

    pass_audit = {
        "core_attn_qkv": bpd_pass_component_audit(qkv_acts, model.core.attn.qkv.weight, top_r=16),
        "core_mlp_w12": bpd_pass_component_audit(mlp_acts, model.core.mlp.w12.weight, top_r=16),
    }

    # LMT-03 Depth-Gradient Cosines across loop depths {4, 8, 12, 16}
    core_params = list(model.core.parameters()) + list(model.adapter.parameters())

    def make_loss_fn(k_val: int):
        def _fn():
            o = model(b, K=k_val)
            return policy_and_atom_loss(
                o["logits"], o["atom"], b["legal"], b["optimal"], b["atom_label"], atom_weight=0.6
            )
        return _fn

    loss_fns = {k: make_loss_fn(k) for k in grad_depths}
    grad_cos = depth_gradient_cosines(core_params, loss_fns)
    # Clear any residual grads
    model.zero_grad(set_to_none=True)

    spec = model.adapter.spectral_audit(k=8)
    return {
        "spectral_audit": spec,
        "pass_component_audit": pass_audit,
        "depth_gradient_cosines": grad_cos,
    }


# ---------------------------------------------------------------------------
# 4. BPD Visit-Decoupled Low-Rank Residual Steering
# ---------------------------------------------------------------------------

def fit_visit_decoupled_adapter(
    model: nn.Module,
    adapt_exs: list[Arm2Example],
    *,
    mode: str = "late_only",
    rank: int = 8,
    K: int = 16,
    steps: int = 30,
    lr: float = 1e-2,
    seed: int = 17,
    device: str = "cpu",
) -> VisitDecoupledAdapter:
    """Fit a frozen-base BPD visit-decoupled low-rank residual adapter on hard dev examples."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    adapter = VisitDecoupledAdapter(model.d, rank=rank, mode=mode).to(device)
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=1e-2)

    for _ in range(steps):
        batch = [rng.choice(adapt_exs) for _ in range(min(8, len(adapt_exs)))]
        b = collate_arm2(batch, device=device)
        opt.zero_grad(set_to_none=True)
        out = model(b, K=K, visit_adapter=adapter)
        loss = policy_and_atom_loss(
            out["logits"], out["atom"], b["legal"], b["optimal"], b["atom_label"], atom_weight=0.4
        )
        loss.backward()
        nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt.step()

    for p in model.parameters():
        p.requires_grad_(True)
    adapter.eval()
    return adapter


def run_visit_decoupled_experiment(
    model: nn.Module,
    adapt_exs: list[Arm2Example],
    val_id_recs: list[dict],
    val_deep_recs: list[dict],
    *,
    K_eval: int = 16,
    seed: int = 17,
    device: str = "cpu",
) -> dict:
    """Compare BPD `late_only` vs `early_only` vs `shared_all` low-rank residual steering."""
    base_id = evaluate_split(val_id_recs, "dfs", model, K=8, device=device)
    base_deep = evaluate_split(val_deep_recs, "dfs", model, K=K_eval, device=device)

    out = {
        "base": {
            "val_id_K8_b1": base_id["b1"],
            "val_id_K8_b2": base_id["b2"],
            "val_deep_K16_b1": base_deep["b1"],
            "val_deep_K16_b2": base_deep["b2"],
        },
        "modes": {},
        "adapters": {},
    }
    for mode in ("late_only", "early_only", "shared_all"):
        adp = fit_visit_decoupled_adapter(model, adapt_exs, mode=mode, rank=8, K=K_eval, steps=30, seed=seed, device=device)
        # Evaluate on val_id at K=8 (notice: for K=8, late_only affects r>=4; also test K=4!)
        r_id = evaluate_split(val_id_recs, "dfs", model, K=8, visit_adapter=adp, device=device)
        r_deep = evaluate_split(val_deep_recs, "dfs", model, K=K_eval, visit_adapter=adp, device=device)
        # Measure collateral logit drift on val_id single-step examples
        val_id_exs = build_single_step_examples(val_id_recs)
        b_id_lg = step_top1_and_margin(model, val_id_exs, K=8, device=device)["logits_flat"]
        a_id_lg = step_top1_and_margin(model, val_id_exs, K=8, visit_adapter=adp, device=device)["logits_flat"]
        id_drift = float((a_id_lg - b_id_lg).abs().mean().item()) if b_id_lg.numel() else 0.0
        out["modes"][mode] = {
            "params": sum(p.numel() for p in adp.parameters()),
            "val_id_K8_b1": r_id["b1"],
            "val_id_K8_b2": r_id["b2"],
            "val_id_delta_b1": round(r_id["b1"] - base_id["b1"], 4),
            "val_id_logit_drift": round(id_drift, 5),
            "val_deep_K16_b1": r_deep["b1"],
            "val_deep_K16_b2": r_deep["b2"],
            "val_deep_delta_b1": round(r_deep["b1"] - base_deep["b1"], 4),
            "val_deep_delta_b2": round(r_deep["b2"] - base_deep["b2"], 4),
        }
        out["adapters"][mode] = adp
    return out


# ---------------------------------------------------------------------------
# 5. BPD Null-Space Protected Readout Update vs Unprotected SVD vs Label-Shuffled Sham
# ---------------------------------------------------------------------------

@torch.no_grad()
def _collect_cand_phi_and_residuals(
    model: nn.Module,
    exs: list[Arm2Example],
    *,
    K: int,
    only_failed_or_low_margin: bool = False,
    margin_thresh: float = 1.5,
    target_margin: float = 3.0,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Collect exact 80D linear features `phi` entering `readout.cand_linear` and target logit residuals `R`."""
    model.eval()
    phis: list[np.ndarray] = []
    resids: list[np.ndarray] = []

    for i in range(0, len(exs), 16):
        batch = exs[i : i + 16]
        b = collate_arm2(batch, device=device)
        out = model(b, K=K, return_phi=True)
        phi = out["cand_phi"].cpu().numpy()        # [B, N, 80]
        raw_lg = out["raw_logits"].cpu().numpy()   # [B, N]
        leg = b["legal"].cpu().numpy()
        opt = b["optimal"].cpu().numpy()
        for j in range(len(batch)):
            l_idx = np.where(leg[j])[0]
            if len(l_idx) <= 1:
                continue
            o_idx = np.where(leg[j] & opt[j])[0]
            d_idx = np.where(leg[j] & (~opt[j]))[0]
            if len(o_idx) == 0 or len(d_idx) == 0:
                continue
            cur_margin = float(raw_lg[j, o_idx].max() - raw_lg[j, d_idx].max())
            if only_failed_or_low_margin and cur_margin >= margin_thresh:
                continue
            # Desired logits: push optimal tactics to +target_margin/2, decoys to -target_margin/2
            mean_lg = float(raw_lg[j, l_idx].mean())
            for tok in o_idx:
                phis.append(phi[j, tok])
                resids.append(np.array([(mean_lg + 0.5 * target_margin) - raw_lg[j, tok]], dtype=np.float64))
            for tok in d_idx:
                phis.append(phi[j, tok])
                resids.append(np.array([(mean_lg - 0.5 * target_margin) - raw_lg[j, tok]], dtype=np.float64))

    if not phis:
        d_in = model.readout.cand_linear.in_features
        return np.zeros((0, d_in), dtype=np.float64), np.zeros((0, 1), dtype=np.float64)
    return np.stack(phis, axis=0).astype(np.float64), np.stack(resids, axis=0).astype(np.float64)


def run_bpd_nullspace_experiment(
    model: nn.Module,
    train_keep_exs: list[Arm2Example],
    adapt_deep_recs: list[dict],
    val_id_recs: list[dict],
    val_deep_recs: list[dict],
    *,
    K_keep: int = 8,
    K_deep: int = 12,
    seed: int = 17,
    device: str = "cpu",
) -> dict:
    """Compare BPD Null-Space Protected Update vs Unprotected SVD vs Label-Shuffled Sham
    on `model.readout.cand_linear.weight` (`[1, 80]`).

    Uses `K_deep = 12` (where some depth 12-14 / adapt_deep states have real failures!)
    so there are genuine failed deep-mirror states `X_new` to recover, while protecting
    solved `train_dev` states `X_keep` and checking collateral corruption on unseen `val_id`!
    Also runs an exact rank-deficient check (`n_keep=48 < d_in=80`) verifying `keep_leak ~ 1e-16`.
    """
    val_id_exs = build_single_step_examples(val_id_recs)
    adapt_exs = build_single_step_examples(adapt_deep_recs)
    val_deep_exs = build_single_step_examples(val_deep_recs)

    X_keep_all, _ = _collect_cand_phi_and_residuals(
        model, train_keep_exs[:80], K=K_keep, only_failed_or_low_margin=False, device=device
    )
    X_valid_all, _ = _collect_cand_phi_and_residuals(
        model, val_id_exs, K=K_keep, only_failed_or_low_margin=False, device=device
    )
    X_new, R_new = _collect_cand_phi_and_residuals(
        model, adapt_exs, K=K_deep, only_failed_or_low_margin=True, margin_thresh=2.0, target_margin=4.0, device=device
    )
    if len(X_new) < 10:
        # Fallback to all adapt_exs if model already had high margin at K_deep
        X_new, R_new = _collect_cand_phi_and_residuals(
            model, adapt_exs, K=K_deep, only_failed_or_low_margin=False, target_margin=4.0, device=device
        )

    # Exact rank-deficient prototype verification (`n_keep = 48 < 80 -> exact ~1e-16 float64 leak`)
    rng_np = np.random.default_rng(seed + 99)
    proto_idx = rng_np.choice(len(X_keep_all), size=min(48, len(X_keep_all)), replace=False)
    X_keep_exact = X_keep_all[proto_idx]
    D_exact, info_exact = bpd_nullspace_update(X_keep_exact, X_new, R_new, ridge_rel=1e-2, max_norm=3.0)

    # Empirical full-set protected edit: protect 95% spectral energy of X_keep_all
    D_bpd, info_bpd = bpd_nullspace_update(
        X_keep_all, X_new, R_new, ridge_rel=1e-2, keep_energy_frac=0.95, max_norm=3.0
    )
    target_norm = float(np.linalg.norm(D_bpd))

    # Unprotected SVD comparator matched to exact same Frobenius norm (and also unconstrained norm!)
    D_unp, info_unp = unprotected_svd_update(X_new, R_new, ridge_rel=1e-2, max_norm=max(target_norm, 3.0))
    # Label-shuffled sham: permute R_new rows and compute same-norm unprotected/BPD edit
    perm = rng_np.permutation(len(R_new))
    D_sham, info_sham = bpd_nullspace_update(
        X_keep_all, X_new, R_new[perm], ridge_rel=1e-2, keep_energy_frac=0.95, max_norm=max(target_norm, 1e-6)
    )
    D_sham_unp, _ = unprotected_svd_update(X_new, R_new[perm], ridge_rel=1e-2, max_norm=max(target_norm, 3.0))

    # Base metrics before edit
    base_id_step = step_top1_and_margin(model, val_id_exs, K=K_keep, device=device)
    base_adapt_step = step_top1_and_margin(model, adapt_exs, K=K_deep, device=device)
    base_deep_step = step_top1_and_margin(model, val_deep_exs, K=K_deep, device=device)
    base_id_srch = evaluate_split(val_id_recs, "dfs", model, K=K_keep, device=device)
    base_adapt_srch = evaluate_split(adapt_deep_recs, "dfs", model, K=K_deep, device=device)
    base_deep_srch = evaluate_split(val_deep_recs, "dfs", model, K=K_deep, device=device)

    orig_w = model.readout.cand_linear.weight.detach().clone()

    def eval_edit(name: str, D_mat: np.ndarray, extra: dict) -> dict:
        with torch.no_grad():
            delta = torch.from_numpy(D_mat.T.astype(np.float32)).to(orig_w.device)
            model.readout.cand_linear.weight.copy_(orig_w + delta)
        try:
            id_st = step_top1_and_margin(model, val_id_exs, K=K_keep, device=device)
            ad_st = step_top1_and_margin(model, adapt_exs, K=K_deep, device=device)
            dp_st = step_top1_and_margin(model, val_deep_exs, K=K_deep, device=device)
            id_sr = evaluate_split(val_id_recs, "dfs", model, K=K_keep, device=device)
            ad_sr = evaluate_split(adapt_deep_recs, "dfs", model, K=K_deep, device=device)
            dp_sr = evaluate_split(val_deep_recs, "dfs", model, K=K_deep, device=device)
            id_drift = float((id_st["logits_flat"] - base_id_step["logits_flat"]).abs().mean().item())
            id_max_drift = float((id_st["logits_flat"] - base_id_step["logits_flat"]).abs().max().item())
        finally:
            with torch.no_grad():
                model.readout.cand_linear.weight.copy_(orig_w)

        return {
            "edit_frob": round(float(np.linalg.norm(D_mat)), 5),
            "keep_leak_train": float(keep_leak(X_keep_all, D_mat)),
            "keep_leak_val_id": float(keep_leak(X_valid_all, D_mat)),
            "val_id_mean_logit_drift": round(id_drift, 5),
            "val_id_max_logit_drift": round(id_max_drift, 5),
            "val_id_top1": id_st["top1_acc"],
            "val_id_top1_delta": round(id_st["top1_acc"] - base_id_step["top1_acc"], 4),
            "val_id_b1": id_sr["b1"],
            "val_id_b2": id_sr["b2"],
            "val_id_b1_delta": round(id_sr["b1"] - base_id_srch["b1"], 4),
            "adapt_deep_top1": ad_st["top1_acc"],
            "adapt_deep_top1_delta": round(ad_st["top1_acc"] - base_adapt_step["top1_acc"], 4),
            "adapt_deep_b1": ad_sr["b1"],
            "adapt_deep_b2": ad_sr["b2"],
            "adapt_deep_b1_delta": round(ad_sr["b1"] - base_adapt_srch["b1"], 4),
            "val_deep_ood_top1": dp_st["top1_acc"],
            "val_deep_ood_top1_delta": round(dp_st["top1_acc"] - base_deep_step["top1_acc"], 4),
            "val_deep_ood_b1": dp_sr["b1"],
            "val_deep_ood_b2": dp_sr["b2"],
            "val_deep_ood_b1_delta": round(dp_sr["b1"] - base_deep_srch["b1"], 4),
            **extra,
        }

    return {
        "K_keep": K_keep,
        "K_deep": K_deep,
        "n_keep_rows": int(len(X_keep_all)),
        "n_new_rows": int(len(X_new)),
        "exact_rank_deficient_check": {
            "n_keep_proto": int(len(X_keep_exact)),
            "d_in": info_exact["d_in"],
            "keep_rank": info_exact["keep_rank"],
            "null_dim": info_exact["null_dim"],
            "keep_leak_float64": info_exact["keep_leak"],
            "target_resid_rel": round(info_exact["target_resid_rel"], 4),
        },
        "base": {
            "val_id_top1": base_id_step["top1_acc"],
            "val_id_b1": base_id_srch["b1"],
            "val_id_b2": base_id_srch["b2"],
            "adapt_deep_top1": base_adapt_step["top1_acc"],
            "adapt_deep_b1": base_adapt_srch["b1"],
            "adapt_deep_b2": base_adapt_srch["b2"],
            "val_deep_ood_top1": base_deep_step["top1_acc"],
            "val_deep_ood_b1": base_deep_srch["b1"],
            "val_deep_ood_b2": base_deep_srch["b2"],
        },
        "bpd_nullspace": eval_edit("bpd_nullspace", D_bpd, {
            "keep_rank": info_bpd["keep_rank"],
            "null_dim": info_bpd["null_dim"],
            "target_resid_rel": round(info_bpd["target_resid_rel"], 4),
        }),
        "unprotected_svd": eval_edit("unprotected_svd", D_unp, {}),
        "label_shuffled_sham_bpd": eval_edit("label_shuffled_sham_bpd", D_sham, {
            "target_resid_rel": round(info_sham["target_resid_rel"], 4),
        }),
        "label_shuffled_sham_unp": eval_edit("label_shuffled_sham_unp", D_sham_unp, {}),
    }


# ---------------------------------------------------------------------------
# 6. Full CGRT v3 Multi-Context Pipeline
# ---------------------------------------------------------------------------

def run_cgrt_v3_pipeline(
    model: nn.Module,
    train_cgrt_recs: list[dict],
    val_id_recs: list[dict],
    val_deep_recs: list[dict],
    *,
    steer_vec: torch.Tensor,
    visit_adapter: VisitDecoupledAdapter | None = None,
    chord_frac: float = 0.25,
    seed: int = 17,
    device: str = "cpu",
) -> dict:
    """Build 3 mechanistically distinct contexts, fit branch scorer on imperfect hard dev traces,
    and evaluate `cgrt_v3` vs `best` (K=8, K=16, FLOP-matched K=24, loop-sum K=40) and `cgrt_shuf`.
    """
    eff_head_w = (
        model.readout.head_proj.weight.detach().cpu()
        * model.readout.norm.weight.detach().cpu()[None, :]
    )
    ctx1 = ContextConfig(name="ctx1_base_K8", K=8, radial_scale=1.0)
    ctx2 = ContextConfig(name="ctx2_deep_radial_K16_r1.25", K=16, radial_scale=1.25)
    ctx3 = ContextConfig(
        name="ctx3_lsa_bpd_steered_K16",
        K=16,
        radial_scale=1.0,
        steer=SteeringSpec(steer_vec, chord_frac=chord_frac, loop_idx=7, fiber_head_weight=eff_head_w),
        visit_adapter=visit_adapter,
    )
    contexts = [ctx1, ctx2, ctx3]

    # Collect multi-context search traces on `train_cgrt_hard` (imperfect single-ctx accuracy -> AUC < 1.0!)
    traces: list[dict] = []
    # Also measure single-context base accuracy on `train_cgrt_hard` to document non-saturation!
    hard_ctx1 = evaluate_split(train_cgrt_recs, "best", model, K=8, device=device)
    hard_ctx2 = evaluate_split(train_cgrt_recs, "best", model, K=16, radial_scale=1.25, device=device)
    hard_ctx3 = evaluate_split(
        train_cgrt_recs, "best", model, K=16, steer=ctx3.steer, visit_adapter=ctx3.visit_adapter, device=device
    )

    # Run unweighted multi-context best-first search on `train_cgrt_hard` to gather training rows
    _ = evaluate_split(
        train_cgrt_recs, "cgrt_v3", model, contexts=contexts, branch_w=None, trace_out=traces, seed=seed, device=device
    )
    scorer_fit = fit_cgrt_branch_scorer(traces, l2=2.0, n_folds=5, seed=seed)
    branch_w = scorer_fit["branch_w"]

    # Measure pairwise context disagreement on `train_cgrt_hard` traces (proves contexts are NOT no-ops!)
    ctx2_diff = float(np.mean([abs(r["feat"]["ctx2_minus_ctx1"]) for r in traces])) if traces else 0.0
    ctx3_diff = float(np.mean([abs(r["feat"]["ctx3_minus_ctx1"]) for r in traces])) if traces else 0.0
    disagree_rate = float(np.mean([r["feat"]["agree_top1"] < 1.0 for r in traces])) if traces else 0.0

    # Evaluate on `val_deep_ood` AND `val_id`
    evals = {}
    for split_name, recs in [("val_id", val_id_recs), ("val_deep_ood", val_deep_recs)]:
        res_best8 = evaluate_split(recs, "best", model, K=8, seed=seed, device=device)
        res_best16 = evaluate_split(recs, "best", model, K=16, seed=seed, device=device)
        res_best24 = evaluate_split(recs, "best", model, K=24, seed=seed, device=device)
        res_best40 = evaluate_split(recs, "best", model, K=40, seed=seed, device=device)
        res_ctx2 = evaluate_split(recs, "best", model, K=16, radial_scale=1.25, seed=seed, device=device)
        res_ctx3 = evaluate_split(
            recs, "best", model, K=16, steer=ctx3.steer, visit_adapter=ctx3.visit_adapter, seed=seed, device=device
        )
        res_cgrt = evaluate_split(
            recs, "cgrt_v3", model, contexts=contexts, branch_w=branch_w, seed=seed, device=device
        )
        res_shuf = evaluate_split(
            recs, "cgrt_shuf", model, contexts=contexts, branch_w=branch_w, seed=seed + 101, device=device
        )
        evals[split_name] = {
            "best_K8": res_best8,
            "best_K16": res_best16,
            "best_K24_flop_matched": res_best24,
            "best_K40_loopsum_matched": res_best40,
            "ctx2_only_K16_r1.25": res_ctx2,
            "ctx3_only_steered_K16": res_ctx3,
            "cgrt_v3": res_cgrt,
            "cgrt_shuf": res_shuf,
        }

    return {
        "contexts": [c.name for c in contexts],
        "train_cgrt_hard_single_ctx": {
            "ctx1_K8_b1": hard_ctx1["b1"],
            "ctx1_K8_b2": hard_ctx1["b2"],
            "ctx2_K16_r1.25_b1": hard_ctx2["b1"],
            "ctx2_K16_r1.25_b2": hard_ctx2["b2"],
            "ctx3_steered_K16_b1": hard_ctx3["b1"],
            "ctx3_steered_K16_b2": hard_ctx3["b2"],
            "mean_abs_ctx2_minus_ctx1_logp": round(ctx2_diff, 4),
            "mean_abs_ctx3_minus_ctx1_logp": round(ctx3_diff, 4),
            "top1_disagreement_rate": round(disagree_rate, 4),
        },
        "branch_scorer": {k: v for k, v in scorer_fit.items() if k != "branch_w"},
        "evals": evals,
    }

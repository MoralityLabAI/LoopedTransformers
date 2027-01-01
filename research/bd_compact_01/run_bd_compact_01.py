"""BD-COMPACT-01 experiment suite: Darboux-style loop compression (CPU-only).

Uses single-thread float32 for fast, deterministic Adam training and exact float64 for ALL
Jacobian fits, spectral diagnostics, and evaluations. Zero GPU use (CUDA_VISIBLE_DEVICES="").

Runs:
  1. Controlled nonnormal linear regime (`nonnormal_linear`, n=32 -> m in {8,12,16,20,24}, 5 seeds)
  2. Competent nonlinear looped-FFN regime (`nonlinear_ffn_res`, n=32 -> m in {8,12,16,20,24}, 5 seeds)
  3. Spectrum-vs-function separation suite (gauge sweep, shift ablation, zero-mode,
     rectangular c-spike, readout blind spot, nonlinear local-Jacobian divergence)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Strictly CPU-only — zero disturbance to any GPU session
os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(1)

from darboux_fit import (
    apply_bad_gauge,
    fit_darboux_state_weighted,
    fit_darboux_to_jacobians,
    intertwining_residual,
    spectral_diagnostics,
)
from models import LinearRecurrentCell, LowRankLinearRecurrentCell, ResidualFFNCell
from tasks import (
    D_IN,
    D_OUT_LIN,
    D_OUT_NL,
    LONG_DEPTHS,
    MID_DEPTHS,
    TRAIN_DEPTHS,
    Batch,
    build_nonnormal_linear_teacher,
    build_split_batches,
    sample_linear_batch,
    sample_nonlinear_batch,
    score_nonlinear_exact,
)

N_TEACHER = 32
WIDTHS = (8, 12, 16, 20, 24)
CURRICULUM_DEPTHS = (1, 2, 4, 6, 8, 10)
ALPHA_NL = 1.0


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _bootstrap_ci(vals: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    mean = float(np.mean(arr))
    if len(arr) == 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    return mean, float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _pinv_right(A: np.ndarray, rcond: float = 1e-10) -> np.ndarray:
    return np.linalg.pinv(A, rcond=rcond)


def _pca_basis(states: np.ndarray, m: int) -> np.ndarray:
    centered = states - np.mean(states, axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    return Vt[:m, :].copy()


def _init_linear_from_map(
    student: LinearRecurrentCell,
    L_tilde: np.ndarray,
    A: np.ndarray,
    U_t: np.ndarray,
    b_t: np.ndarray,
    C_t: np.ndarray,
    d_t: np.ndarray,
) -> np.ndarray:
    A_pinv = _pinv_right(A)
    with torch.no_grad():
        student.W.copy_(torch.from_numpy(L_tilde))
        student.U.copy_(torch.from_numpy(A @ U_t))
        student.b.copy_(torch.from_numpy(A @ b_t))
        student.C.copy_(torch.from_numpy(C_t @ A_pinv))
        student.d.copy_(torch.from_numpy(d_t))
    return A_pinv


def _train_linear_student(
    student: torch.nn.Module,
    pool_f32: list[tuple[torch.Tensor, torch.Tensor]],
    val_f32: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    steps: int,
    lr: float,
    seed: int,
) -> None:
    """Identical float32 Adam distillation with best-val_id checkpointing."""
    student.float()
    opt = torch.optim.Adam(student.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.05)
    rng = np.random.default_rng(seed)
    best_loss = float("inf")
    best_state = {k: v.clone() for k, v in student.state_dict().items()}
    chk_every = max(100, steps // 6)

    for step in range(1, steps + 1):
        u_all, y_all = pool_f32[(step - 1) % len(pool_f32)]
        idx = rng.integers(0, u_all.shape[0], size=64)
        opt.zero_grad()
        loss = F.mse_loss(student(u_all[idx]), y_all[idx])
        if not torch.isfinite(loss):
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % chk_every == 0 or step == steps:
            with torch.no_grad():
                vl = float(np.mean([float(F.mse_loss(student(vu), vy)) for vu, vy in val_f32]))
                if np.isfinite(vl) and vl < best_loss:
                    best_loss = vl
                    best_state = {k: v.clone() for k, v in student.state_dict().items()}

    student.load_state_dict(best_state)
    student.double()


def _eval_linear_arm(
    student: torch.nn.Module,
    W_t: np.ndarray,
    *,
    bridge_A: np.ndarray | None,
    lam_ref: float,
    splits: dict[str, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]],
) -> dict[str, float]:
    with torch.no_grad():
        if isinstance(student, LinearRecurrentCell):
            L_s = student.W.numpy()
        elif isinstance(student, LowRankLinearRecurrentCell):
            L_s = student.effective_matrix()
        else:
            raise TypeError(type(student))

        spec = spectral_diagnostics(W_t, L_s, lam=lam_ref, horizon=32)
        out: dict[str, float] = {
            "params": float(student.param_count()),
            "flops_per_step": float(student.flops_per_step()),
            **spec,
        }
        out["intertwine_res"] = (
            intertwining_residual(bridge_A, W_t[None, :, :], L_s)
            if bridge_A is not None
            else float("nan")
        )
        for sname, batches in splits.items():
            y_errs, h_errs, rec_errs, dec_errs, rec_ok = [], [], [], [], []
            for u, h_t, y_t in batches:
                y_s, h_s = student(u, return_states=True)
                y_errs.append(float(torch.sqrt(torch.mean((y_s - y_t) ** 2))))
                ok = (torch.sign(y_s[:, 3:5]) == torch.sign(y_t[:, 3:5])).all(dim=-1).double()
                rec_ok.append(float(ok.mean()))
                rec_errs.append(float(torch.sqrt(torch.mean((y_s[:, 3:5] - y_t[:, 3:5]) ** 2))))
                dec_errs.append(float(torch.sqrt(torch.mean((y_s[:, 5:7] - y_t[:, 5:7]) ** 2))))
                if bridge_A is not None and h_s.shape[-1] == bridge_A.shape[0]:
                    h_proj = h_t @ torch.from_numpy(bridge_A.T)
                    h_errs.append(float(torch.sqrt(torch.mean((h_s - h_proj) ** 2))))
                elif h_s.shape[-1] == h_t.shape[-1]:
                    h_errs.append(float(torch.sqrt(torch.mean((h_s - h_t) ** 2))))
            out[f"logit_rmse_{sname}"] = float(np.mean(y_errs))
            out[f"traj_rmse_{sname}"] = float(np.mean(h_errs)) if h_errs else float("nan")
            out[f"recall_exact_{sname}"] = float(np.mean(rec_ok))
            out[f"recall_rmse_{sname}"] = float(np.mean(rec_errs))
            out[f"decay_rmse_{sname}"] = float(np.mean(dec_errs))
    return out


def run_linear_regime(seeds: list[int], ft_steps: int) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    teacher_info: list[dict[str, float]] = []

    for seed in seeds:
        W_t, U_t, b_t, C_t, d_t, tinfo = build_nonnormal_linear_teacher(N_TEACHER, seed=seed)
        teacher_info.append(tinfo)

        # Pre-sampled train pool (float32 for training, exact float64 for PCA & eval)
        pool_raw = [sample_linear_batch(W_t, U_t, b_t, C_t, d_t, d, 512, 10000 + seed * 97 + d) for d in CURRICULUM_DEPTHS]
        H_train = np.concatenate([h.reshape(-1, N_TEACHER).numpy() for _, h, _ in pool_raw], axis=0)
        pool_f32 = [(u.float(), y.float()) for u, _, y in pool_raw]

        splits = {
            "id": [sample_linear_batch(W_t, U_t, b_t, C_t, d_t, d, 128, 20000 + seed * 97 + d) for d in TRAIN_DEPTHS],
            "mid": [sample_linear_batch(W_t, U_t, b_t, C_t, d_t, d, 128, 30000 + seed * 97 + d) for d in MID_DEPTHS],
            "long": [sample_linear_batch(W_t, U_t, b_t, C_t, d_t, d, 128, 40000 + seed * 97 + d) for d in LONG_DEPTHS],
        }
        val_f32 = [(u.float(), y.float()) for u, _, y in splits["id"]]
        J_train = W_t[None, :, :]

        for m in WIDTHS:
            # 1) SVD (lam=0) zero-shot
            U_sv, s_sv, Vt_sv = np.linalg.svd(W_t, full_matrices=False)
            A_svd = Vt_sv[:m, :].copy()
            L_svd = A_svd @ (U_sv[:, :m] * s_sv[:m][None, :])
            s_svd = LinearRecurrentCell(m, D_IN, D_OUT_LIN)
            _init_linear_from_map(s_svd, L_svd, A_svd, U_t, b_t, C_t, d_t)
            ev = _eval_linear_arm(s_svd, W_t, bridge_A=A_svd, lam_ref=0.0, splits=splits)
            records.append({"regime": "nonnormal_linear", "seed": seed, "width": m, "arm": "svd_zero_shot", "lam": 0.0, **ev})

            # 2) PCA-state zero-shot
            P_pca = _pca_basis(H_train, m)
            L_pca = P_pca @ W_t @ P_pca.T
            s_pca = LinearRecurrentCell(m, D_IN, D_OUT_LIN)
            _init_linear_from_map(s_pca, L_pca, P_pca, U_t, b_t, C_t, d_t)
            ev = _eval_linear_arm(s_pca, W_t, bridge_A=P_pca, lam_ref=0.0, splits=splits)
            records.append({"regime": "nonnormal_linear", "seed": seed, "width": m, "arm": "pca_state_zero_shot", "lam": 0.0, **ev})

            # 3) Darboux isotropic Jacobian fit (A, B, lam*) zero-shot
            fit = fit_darboux_to_jacobians(J_train, m, mu_int=0.0, refine=False, ortho_A=True)
            s_db = LinearRecurrentCell(m, D_IN, D_OUT_LIN)
            _init_linear_from_map(s_db, fit.L_tilde, fit.A, U_t, b_t, C_t, d_t)
            ev = _eval_linear_arm(s_db, W_t, bridge_A=fit.A, lam_ref=fit.lam, splits=splits)
            ev["jac_fit_train_rel"] = fit.jac_fit_train_rel
            records.append({"regime": "nonnormal_linear", "seed": seed, "width": m, "arm": "darboux_zero_shot", "lam": fit.lam, **ev})

            # 4) Darboux state-weighted (oblique reachable-subspace) zero-shot
            fit_w = fit_darboux_state_weighted(J_train, H_train, m)
            s_dbw = LinearRecurrentCell(m, D_IN, D_OUT_LIN)
            _init_linear_from_map(s_dbw, fit_w.L_tilde, fit_w.A, U_t, b_t, C_t, d_t)
            ev = _eval_linear_arm(s_dbw, W_t, bridge_A=fit_w.A, lam_ref=fit_w.lam, splits=splits)
            ev["jac_fit_train_rel"] = fit_w.jac_fit_train_rel
            records.append({"regime": "nonnormal_linear", "seed": seed, "width": m, "arm": "darboux_weighted_zs", "lam": fit_w.lam, **ev})

            # 5) Darboux bad-gauge control (rotated kappa=20, identical spectrum!)
            A_bg, _, L_bg = apply_bad_gauge(fit.A, fit.B, fit.lam, kappa=20.0, seed=seed)
            s_bg = LinearRecurrentCell(m, D_IN, D_OUT_LIN)
            _init_linear_from_map(s_bg, L_bg, A_bg, U_t, b_t, C_t, d_t)
            ev = _eval_linear_arm(s_bg, W_t, bridge_A=A_bg, lam_ref=fit.lam, splits=splits)
            ev["spec_delta_vs_good_gauge"] = float(
                np.max(np.abs(np.sort_complex(np.linalg.eigvals(L_bg)) - np.sort_complex(np.linalg.eigvals(fit.L_tilde))))
            )
            records.append({"regime": "nonnormal_linear", "seed": seed, "width": m, "arm": "darboux_badgauge_ctrl", "lam": fit.lam, **ev})

            # 6) Fine-tuned SVD
            _set_seed(5000 + seed * 100 + m)
            s_svd_ft = LinearRecurrentCell(m, D_IN, D_OUT_LIN)
            _init_linear_from_map(s_svd_ft, L_svd, A_svd, U_t, b_t, C_t, d_t)
            _train_linear_student(s_svd_ft, pool_f32, val_f32, steps=ft_steps, lr=1.5e-3, seed=60000 + seed * 1000 + m)
            ev = _eval_linear_arm(s_svd_ft, W_t, bridge_A=A_svd, lam_ref=0.0, splits=splits)
            records.append({"regime": "nonnormal_linear", "seed": seed, "width": m, "arm": "svd_ft", "lam": 0.0, **ev})

            # 7) Fine-tuned PCA-state
            _set_seed(5000 + seed * 100 + m)
            s_pca_ft = LinearRecurrentCell(m, D_IN, D_OUT_LIN)
            _init_linear_from_map(s_pca_ft, L_pca, P_pca, U_t, b_t, C_t, d_t)
            _train_linear_student(s_pca_ft, pool_f32, val_f32, steps=ft_steps, lr=1.5e-3, seed=60000 + seed * 1000 + m)
            ev = _eval_linear_arm(s_pca_ft, W_t, bridge_A=P_pca, lam_ref=0.0, splits=splits)
            records.append({"regime": "nonnormal_linear", "seed": seed, "width": m, "arm": "pca_ft", "lam": 0.0, **ev})

            # 8) Fine-tuned Darboux (isotropic fit init)
            _set_seed(5000 + seed * 100 + m)
            s_db_ft = LinearRecurrentCell(m, D_IN, D_OUT_LIN)
            _init_linear_from_map(s_db_ft, fit.L_tilde, fit.A, U_t, b_t, C_t, d_t)
            _train_linear_student(s_db_ft, pool_f32, val_f32, steps=ft_steps, lr=1.5e-3, seed=60000 + seed * 1000 + m)
            ev = _eval_linear_arm(s_db_ft, W_t, bridge_A=fit.A, lam_ref=fit.lam, splits=splits)
            records.append({"regime": "nonnormal_linear", "seed": seed, "width": m, "arm": "darboux_ft", "lam": fit.lam, **ev})

            # 9) Ordinary distillation (random init)
            _set_seed(5000 + seed * 100 + m)
            s_ord = LinearRecurrentCell(m, D_IN, D_OUT_LIN)
            _train_linear_student(s_ord, pool_f32, val_f32, steps=ft_steps, lr=2.5e-3, seed=60000 + seed * 1000 + m)
            ev = _eval_linear_arm(s_ord, W_t, bridge_A=None, lam_ref=0.0, splits=splits)
            records.append({"regime": "nonnormal_linear", "seed": seed, "width": m, "arm": "ordinary_distill", "lam": 0.0, **ev})

            # 10) Learned low-rank bottleneck (width=32, rank r matched to param count)
            target_p = s_ord.param_count()
            r_match = max(1, round((target_p - 585) / 64.0))
            _set_seed(5000 + seed * 100 + m)
            s_bot = LowRankLinearRecurrentCell(N_TEACHER, r_match, D_IN, D_OUT_LIN)
            _train_linear_student(s_bot, pool_f32, val_f32, steps=ft_steps, lr=2.5e-3, seed=60000 + seed * 1000 + m)
            ev = _eval_linear_arm(s_bot, W_t, bridge_A=None, lam_ref=0.0, splits=splits)
            ev["bottleneck_rank"] = float(r_match)
            records.append({"regime": "nonnormal_linear", "seed": seed, "width": m, "arm": "learned_bottleneck", "lam": 0.0, **ev})

    return {"teacher_info": teacher_info, "records": records}


def _nl_loss_f32(
    logits: torch.Tensor,
    m8: torch.Tensor,
    par: torch.Tensor,
    fsm: torch.Tensor,
    acc: torch.Tensor,
    rec: torch.Tensor,
    dec: torch.Tensor,
) -> torch.Tensor:
    return (
        F.cross_entropy(logits[:, 0:8], m8)
        + 2.0 * F.cross_entropy(logits[:, 8:10], par)
        + 1.5 * F.cross_entropy(logits[:, 10:14], fsm)
        + 2.0 * F.mse_loss(logits[:, 14], acc)
        + 2.0 * F.mse_loss(logits[:, 15:17], rec)
        + 0.5 * F.mse_loss(logits[:, 17:19], dec)
    )


def _train_nonlinear_teacher(seed: int, steps: int = 3000, lr: float = 1e-2) -> tuple[ResidualFFNCell, dict[str, float]]:
    _set_seed(100 + seed)
    pool = [sample_nonlinear_batch(d, 1024, 55000 + seed * 1009 + d) for d in CURRICULUM_DEPTHS]
    pool_f32 = [(b.u.float(), b.mod8, b.parity, b.fsm, b.accum.float(), b.recall.float(), b.decay.float()) for b in pool]
    val_batches = build_split_batches(TRAIN_DEPTHS, 128, 70000 + seed * 97)

    model = ResidualFFNCell(N_TEACHER, N_TEACHER, D_IN, D_OUT_NL, alpha=ALPHA_NL).float()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.03)
    rng = np.random.default_rng(1000 + seed)
    best_score = -1.0
    best_state = {k: v.clone() for k, v in model.state_dict().items()}

    for step in range(1, steps + 1):
        u, m8, par, fsm, acc, rec, dec = pool_f32[(step - 1) % len(pool_f32)]
        idx = rng.integers(0, u.shape[0], size=128)
        opt.zero_grad()
        loss = _nl_loss_f32(model(u[idx]), m8[idx], par[idx], fsm[idx], acc[idx], rec[idx], dec[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        if step % 500 == 0 or step == steps:
            m64 = ResidualFFNCell(N_TEACHER, N_TEACHER, D_IN, D_OUT_NL, alpha=ALPHA_NL)
            m64.load_state_dict({k: v.double() for k, v in model.state_dict().items()})
            with torch.no_grad():
                pe = float(np.mean([score_nonlinear_exact(m64(vb.u), vb)["primary_exact"].mean() for vb in val_batches]))
                re_s = float(np.mean([score_nonlinear_exact(m64(vb.u), vb)["recall_exact"].mean() for vb in val_batches]))
                sc = 0.75 * pe + 0.25 * re_s
                if sc >= best_score:
                    best_score = sc
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}

    out_m = ResidualFFNCell(N_TEACHER, N_TEACHER, D_IN, D_OUT_NL, alpha=ALPHA_NL)
    out_m.load_state_dict({k: v.double() for k, v in best_state.items()})
    with torch.no_grad():
        val_info: dict[str, list[float]] = defaultdict(list)
        for vb in val_batches:
            sc = score_nonlinear_exact(out_m(vb.u), vb)
            for k in ("primary_exact", "mod8_ok", "parity_ok", "fsm_ok", "accum_ok", "recall_exact", "decay_mse"):
                val_info[k].append(float(np.mean(sc[k])))
    return out_m, {k: float(np.mean(v)) for k, v in val_info.items()}


def _project_ffn_student(
    teacher: ResidualFFNCell,
    A: np.ndarray,
    mean_sech2: np.ndarray,
    d_ff_s: int,
    *,
    L_override: np.ndarray | None = None,
) -> ResidualFFNCell:
    m = A.shape[0]
    A_pinv = _pinv_right(A)
    with torch.no_grad():
        W_out_t = teacher.W_out.numpy()
        W_in_t = teacher.W_in.numpy()
        U_t = teacher.U.numpy()
        b_t = teacher.b.numpy()
        C_t = teacher.C.numpy()
        d_t = teacher.d.numpy()

        M_w = (A @ W_out_t) * np.sqrt(np.maximum(mean_sech2, 1e-8))[None, :]
        _, _, Vt_d = np.linalg.svd(M_w, full_matrices=False)
        P_d = Vt_d[:d_ff_s, :]

        W_out_s = (A @ W_out_t) @ P_d.T
        W_in_s = (P_d @ W_in_t) @ A_pinv
        if L_override is not None:
            s_d = np.maximum(P_d @ mean_sech2, 1e-3)
            F_in = s_d[:, None] * W_in_s
            target_delta = (L_override - np.eye(m)) / teacher.alpha
            gram = F_in @ F_in.T + 1e-2 * np.eye(d_ff_s)
            W_out_s = (target_delta @ F_in.T) @ np.linalg.inv(gram)

        student = ResidualFFNCell(m, d_ff_s, D_IN, D_OUT_NL, alpha=teacher.alpha)
        student.W_out.copy_(torch.from_numpy(W_out_s))
        student.W_in.copy_(torch.from_numpy(W_in_s))
        student.U.copy_(torch.from_numpy(P_d @ U_t))
        student.b.copy_(torch.from_numpy(P_d @ b_t))
        student.C.copy_(torch.from_numpy(C_t @ A_pinv))
        student.d.copy_(torch.from_numpy(d_t))
    return student


def _train_nonlinear_student(
    student: ResidualFFNCell,
    pool_f32: list[tuple[torch.Tensor, ...]],
    val_batches: list[Batch],
    *,
    steps: int,
    lr: float,
    seed: int,
) -> None:
    """Identical float32 task + cached teacher-logit distillation with best-val_id checkpointing."""
    student.float()
    opt = torch.optim.Adam(student.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.04)
    rng = np.random.default_rng(seed)
    best_score = -1.0
    best_state = {k: v.clone() for k, v in student.state_dict().items()}
    chk_every = max(200, steps // 4)

    for step in range(1, steps + 1):
        u, m8, par, fsm, acc, rec, dec, y_t = pool_f32[(step - 1) % len(pool_f32)]
        idx = rng.integers(0, u.shape[0], size=128)
        opt.zero_grad()
        y_s = student(u[idx])
        l_task = _nl_loss_f32(y_s, m8[idx], par[idx], fsm[idx], acc[idx], rec[idx], dec[idx])
        l_dist = F.mse_loss(y_s, y_t[idx])
        loss = 0.7 * l_task + 0.3 * l_dist
        if not torch.isfinite(loss):
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
        opt.step()
        sched.step()
        if step % chk_every == 0 or step == steps:
            with torch.no_grad():
                pe = float(np.mean([score_nonlinear_exact(student(vb.u.float()).double(), vb)["primary_exact"].mean() for vb in val_batches]))
                re_s = float(np.mean([score_nonlinear_exact(student(vb.u.float()).double(), vb)["recall_exact"].mean() for vb in val_batches]))
                sc = 0.75 * pe + 0.25 * re_s
                if sc >= best_score:
                    best_score = sc
                    best_state = {k: v.clone() for k, v in student.state_dict().items()}

    student.load_state_dict(best_state)
    student.double()


def _eval_nonlinear_arm(
    student: ResidualFFNCell | LinearRecurrentCell,
    teacher: ResidualFFNCell,
    *,
    bridge_A: np.ndarray | None,
    lam_ref: float,
    J_train: np.ndarray,
    J_long_ref: np.ndarray,
    splits: dict[str, list[Batch]],
) -> dict[str, float]:
    with torch.no_grad():
        J_bar = np.mean(J_train, axis=0)
        if isinstance(student, ResidualFFNCell):
            _, sech2_s, _ = student.local_jacobians(splits["id"][0].u[:32], max_k=128, seed=0)
            L_s = student.linear_approx_matrix(sech2_s)
        else:
            L_s = student.W.numpy()

        spec = spectral_diagnostics(J_bar, L_s, lam=lam_ref, horizon=32)
        out: dict[str, float] = {
            "params": float(student.param_count()),
            "flops_per_step": float(student.flops_per_step()),
            **spec,
        }
        if bridge_A is not None:
            out["intertwine_train_res"] = intertwining_residual(bridge_A, J_train, L_s)
            out["intertwine_long_res"] = intertwining_residual(bridge_A, J_long_ref, L_s)
        else:
            out["intertwine_train_res"] = float("nan")
            out["intertwine_long_res"] = float("nan")

        for sname, batches in splits.items():
            scores_agg: dict[str, list[float]] = defaultdict(list)
            y_rmses, h_rmses, nl_comm = [], [], []
            for b in batches:
                y_t, h_t, z_t = teacher(b.u, return_states=True)
                if isinstance(student, ResidualFFNCell):
                    y_s, h_s, _ = student(b.u, return_states=True)
                else:
                    y_s, h_s = student(b.u, return_states=True)
                sc = score_nonlinear_exact(y_s, b)
                for k, arr in sc.items():
                    scores_agg[k].append(float(np.mean(arr)))
                y_rmses.append(float(torch.sqrt(torch.mean((y_s - y_t) ** 2))))
                if bridge_A is not None and h_s.shape[-1] == bridge_A.shape[0]:
                    At = torch.from_numpy(bridge_A.T)
                    h_rmses.append(float(torch.sqrt(torch.mean((h_s - h_t @ At) ** 2))))
                    if z_t.shape[-1] == bridge_A.shape[1]:
                        lhs = torch.tanh(z_t) @ At
                        rhs = torch.tanh(z_t @ At)
                        num = float(torch.linalg.norm(lhs - rhs))
                        den = (float(np.linalg.norm(bridge_A)) + 1e-12) * (float(torch.linalg.norm(torch.tanh(z_t))) + 1e-12)
                        nl_comm.append(num / den)
                elif h_s.shape[-1] == h_t.shape[-1]:
                    h_rmses.append(float(torch.sqrt(torch.mean((h_s - h_t) ** 2))))
            for k, vs in scores_agg.items():
                out[f"{k}_{sname}"] = float(np.mean(vs))
            out[f"logit_rmse_{sname}"] = float(np.mean(y_rmses))
            out[f"traj_rmse_{sname}"] = float(np.mean(h_rmses)) if h_rmses else float("nan")
            out[f"nl_comm_err_{sname}"] = float(np.mean(nl_comm)) if nl_comm else float("nan")
    return out


def run_nonlinear_regime(seeds: list[int], teacher_steps: int, ft_steps: int) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    teacher_summaries: list[dict[str, Any]] = []

    for seed in seeds:
        t0 = time.perf_counter()
        teacher, val_sum = _train_nonlinear_teacher(seed, steps=teacher_steps, lr=1e-2)
        splits = {
            "id": build_split_batches(TRAIN_DEPTHS, 128, 210000 + seed * 97),
            "mid": build_split_batches(MID_DEPTHS, 128, 220000 + seed * 97),
            "long": build_split_batches(LONG_DEPTHS, 128, 230000 + seed * 97),
        }
        val_batches = splits["id"]
        # Student shared pre-sampled pool with cached teacher logits (zero leakage from eval splits!)
        raw_pool = [sample_nonlinear_batch(d, 1024, 250000 + seed * 1009 + d) for d in CURRICULUM_DEPTHS]
        with torch.no_grad():
            pool_f32 = [
                (
                    b.u.float(),
                    b.mod8,
                    b.parity,
                    b.fsm,
                    b.accum.float(),
                    b.recall.float(),
                    b.decay.float(),
                    teacher(b.u).float(),
                )
                for b in raw_pool
            ]

        # Local Jacobians STRICTLY on train pool (separate slice from eval!)
        u_jac_tr = raw_pool[-2].u[:48]  # depth=8 train pool
        J_train, mean_sech2, H_train = teacher.local_jacobians(u_jac_tr, max_k=256, seed=seed)
        J_long_ref, _, _ = teacher.local_jacobians(splits["long"][1].u[:32], max_k=128, seed=seed + 99)

        t_eval = _eval_nonlinear_arm(
            teacher, teacher, bridge_A=None, lam_ref=0.0, J_train=J_train, J_long_ref=J_long_ref, splits=splits
        )
        J_bar = np.mean(J_train, axis=0)
        j_disp = float(
            np.mean(np.linalg.norm(J_train - J_bar[None, :, :], axis=(1, 2)))
            / (np.mean(np.linalg.norm(J_train, axis=(1, 2))) + 1e-12)
        )
        teacher_summaries.append(
            {
                "seed": seed,
                "train_s": round(time.perf_counter() - t0, 2),
                "val_id_primary_exact": val_sum["primary_exact"],
                "val_id_recall_exact": val_sum["recall_exact"],
                "jac_dispersion_rel": j_disp,
                **t_eval,
            }
        )
        print(
            f"[nl-teacher seed={seed}] id_prim={t_eval['primary_exact_id']:.3f} "
            f"mid_prim={t_eval['primary_exact_mid']:.3f} long_prim={t_eval['primary_exact_long']:.3f} "
            f"long_rec={t_eval['recall_exact_long']:.3f} j_disp={j_disp:.3f} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

        U_eff = teacher.alpha * (teacher.W_out.detach().numpy() * mean_sech2[None, :]) @ teacher.U.detach().numpy()
        b_eff = teacher.alpha * (teacher.W_out.detach().numpy() * mean_sech2[None, :]) @ teacher.b.detach().numpy()
        C_t = teacher.C.detach().numpy()
        d_t = teacher.d.detach().numpy()

        for m in WIDTHS:
            # 1) SVD (lam=0) zero-shot
            _, _, Vt_svd = np.linalg.svd(J_bar, full_matrices=False)
            A_svd = Vt_svd[:m, :].copy()
            s_svd = _project_ffn_student(teacher, A_svd, mean_sech2, m)
            ev = _eval_nonlinear_arm(s_svd, teacher, bridge_A=A_svd, lam_ref=0.0, J_train=J_train, J_long_ref=J_long_ref, splits=splits)
            records.append({"regime": "nonlinear_ffn_res", "seed": seed, "width": m, "arm": "svd_zero_shot", "lam": 0.0, **ev})

            # 2) PCA-state zero-shot
            P_pca = _pca_basis(H_train, m)
            s_pca = _project_ffn_student(teacher, P_pca, mean_sech2, m)
            ev = _eval_nonlinear_arm(s_pca, teacher, bridge_A=P_pca, lam_ref=0.0, J_train=J_train, J_long_ref=J_long_ref, splits=splits)
            records.append({"regime": "nonlinear_ffn_res", "seed": seed, "width": m, "arm": "pca_state_zero_shot", "lam": 0.0, **ev})

            # 3) Darboux isotropic Jacobian fit (A, B, lam*) zero-shot
            fit = fit_darboux_to_jacobians(J_train, m, mu_int=0.25, refine=True, maxiter=80, ortho_A=True)
            s_db = _project_ffn_student(teacher, fit.A, mean_sech2, m, L_override=fit.L_tilde)
            ev = _eval_nonlinear_arm(s_db, teacher, bridge_A=fit.A, lam_ref=fit.lam, J_train=J_train, J_long_ref=J_long_ref, splits=splits)
            ev["jac_fit_train_rel"] = fit.jac_fit_train_rel
            records.append({"regime": "nonlinear_ffn_res", "seed": seed, "width": m, "arm": "darboux_zero_shot", "lam": fit.lam, **ev})

            # 4) Darboux state-weighted fit zero-shot
            fit_w = fit_darboux_state_weighted(J_train, H_train, m)
            s_dbw = _project_ffn_student(teacher, fit_w.A, mean_sech2, m, L_override=fit_w.L_tilde)
            ev = _eval_nonlinear_arm(s_dbw, teacher, bridge_A=fit_w.A, lam_ref=fit_w.lam, J_train=J_train, J_long_ref=J_long_ref, splits=splits)
            ev["jac_fit_train_rel"] = fit_w.jac_fit_train_rel
            records.append({"regime": "nonlinear_ffn_res", "seed": seed, "width": m, "arm": "darboux_weighted_zs", "lam": fit_w.lam, **ev})

            # 5) Pure Darboux linear operator (AB + lam I_m) — fewer FLOPs, exposes nonlinear gap!
            s_dbl = LinearRecurrentCell(m, D_IN, D_OUT_NL)
            _init_linear_from_map(s_dbl, fit.L_tilde, fit.A, U_eff, b_eff, C_t, d_t)
            ev = _eval_nonlinear_arm(s_dbl, teacher, bridge_A=fit.A, lam_ref=fit.lam, J_train=J_train, J_long_ref=J_long_ref, splits=splits)
            records.append({"regime": "nonlinear_ffn_res", "seed": seed, "width": m, "arm": "darboux_lin_op", "lam": fit.lam, **ev})

            # 6) Fine-tuned SVD
            _set_seed(7000 + seed * 100 + m)
            s_svd_ft = _project_ffn_student(teacher, A_svd, mean_sech2, m)
            _train_nonlinear_student(s_svd_ft, pool_f32, val_batches, steps=ft_steps, lr=8e-3, seed=30000 + seed * 100 + m)
            ev = _eval_nonlinear_arm(s_svd_ft, teacher, bridge_A=A_svd, lam_ref=0.0, J_train=J_train, J_long_ref=J_long_ref, splits=splits)
            records.append({"regime": "nonlinear_ffn_res", "seed": seed, "width": m, "arm": "svd_ft", "lam": 0.0, **ev})

            # 7) Fine-tuned PCA-state
            _set_seed(7000 + seed * 100 + m)
            s_pca_ft = _project_ffn_student(teacher, P_pca, mean_sech2, m)
            _train_nonlinear_student(s_pca_ft, pool_f32, val_batches, steps=ft_steps, lr=8e-3, seed=30000 + seed * 100 + m)
            ev = _eval_nonlinear_arm(s_pca_ft, teacher, bridge_A=P_pca, lam_ref=0.0, J_train=J_train, J_long_ref=J_long_ref, splits=splits)
            records.append({"regime": "nonlinear_ffn_res", "seed": seed, "width": m, "arm": "pca_ft", "lam": 0.0, **ev})

            # 8) Fine-tuned Darboux (isotropic Jacobian init)
            _set_seed(7000 + seed * 100 + m)
            s_db_ft = _project_ffn_student(teacher, fit.A, mean_sech2, m, L_override=fit.L_tilde)
            _train_nonlinear_student(s_db_ft, pool_f32, val_batches, steps=ft_steps, lr=8e-3, seed=30000 + seed * 100 + m)
            ev = _eval_nonlinear_arm(s_db_ft, teacher, bridge_A=fit.A, lam_ref=fit.lam, J_train=J_train, J_long_ref=J_long_ref, splits=splits)
            records.append({"regime": "nonlinear_ffn_res", "seed": seed, "width": m, "arm": "darboux_ft", "lam": fit.lam, **ev})

            # 9) Fine-tuned Darboux (state-weighted init)
            _set_seed(7000 + seed * 100 + m)
            s_dbw_ft = _project_ffn_student(teacher, fit_w.A, mean_sech2, m, L_override=fit_w.L_tilde)
            _train_nonlinear_student(s_dbw_ft, pool_f32, val_batches, steps=ft_steps, lr=8e-3, seed=30000 + seed * 100 + m)
            ev = _eval_nonlinear_arm(s_dbw_ft, teacher, bridge_A=fit_w.A, lam_ref=fit_w.lam, J_train=J_train, J_long_ref=J_long_ref, splits=splits)
            records.append({"regime": "nonlinear_ffn_res", "seed": seed, "width": m, "arm": "darboux_weighted_ft", "lam": fit_w.lam, **ev})

            # 10) Ordinary distillation (random init, exact same budget & arch)
            _set_seed(7000 + seed * 100 + m)
            s_ord = ResidualFFNCell(m, m, D_IN, D_OUT_NL, alpha=ALPHA_NL)
            _train_nonlinear_student(s_ord, pool_f32, val_batches, steps=ft_steps, lr=1e-2, seed=30000 + seed * 100 + m)
            ev = _eval_nonlinear_arm(s_ord, teacher, bridge_A=None, lam_ref=0.0, J_train=J_train, J_long_ref=J_long_ref, splits=splits)
            records.append({"regime": "nonlinear_ffn_res", "seed": seed, "width": m, "arm": "ordinary_distill", "lam": 0.0, **ev})

            # 11) Learned FFN bottleneck (width=32, d_ff=r matched to param count)
            target_p = s_ord.param_count()
            r_match = max(1, round((target_p - 627) / 73.0))
            _set_seed(7000 + seed * 100 + m)
            s_bot = ResidualFFNCell(N_TEACHER, r_match, D_IN, D_OUT_NL, alpha=ALPHA_NL)
            _train_nonlinear_student(s_bot, pool_f32, val_batches, steps=ft_steps, lr=1e-2, seed=30000 + seed * 100 + m)
            ev = _eval_nonlinear_arm(s_bot, teacher, bridge_A=None, lam_ref=0.0, J_train=J_train, J_long_ref=J_long_ref, splits=splits)
            ev["bottleneck_dff"] = float(r_match)
            records.append({"regime": "nonlinear_ffn_res", "seed": seed, "width": m, "arm": "learned_bottleneck", "lam": 0.0, **ev})

    return {"teachers": teacher_summaries, "records": records}


def run_separation_suite() -> dict[str, Any]:
    W_t, U_t, b_t, C_t, d_t, _ = build_nonnormal_linear_teacher(N_TEACHER, seed=0)
    fit = fit_darboux_to_jacobians(W_t[None, :, :], 16, mu_int=0.0, refine=False, ortho_A=True)
    e_good = np.sort_complex(np.linalg.eigvals(fit.L_tilde))

    gauge_rows = []
    for kappa in (1.0, 5.0, 20.0, 100.0):
        _, _, L_g = apply_bad_gauge(fit.A, fit.B, fit.lam, kappa=kappa, seed=0)
        e_g = np.sort_complex(np.linalg.eigvals(L_g))
        diag = spectral_diagnostics(W_t, L_g, lam=fit.lam, horizon=32)
        L64 = L_g.copy()
        L32 = L_g.astype(np.float32).astype(np.float64)
        # Worst-case eps/fp32 drift over 16 standard basis vectors
        max_eps_amp = 0.0
        max_fp32_drift = 0.0
        for i in range(16):
            x0 = np.zeros(16)
            x0[i] = 1.0
            eps = np.zeros(16)
            eps[(i + 1) % 16] = 1e-6
            ha, hb, h32 = x0.copy(), x0 + eps, x0.copy()
            for _ in range(32):
                ha = L64 @ ha
                hb = L64 @ hb
                h32 = L32 @ h32
            max_eps_amp = max(max_eps_amp, float(np.linalg.norm(hb - ha) / 1e-6))
            max_fp32_drift = max(max_fp32_drift, float(np.linalg.norm(h32 - ha)))
        gauge_rows.append(
            {
                "kappa": kappa,
                "max_eig_diff_vs_k1": float(np.max(np.abs(e_g - e_good))),
                "transient_norm_max_32": diag["transient_norm_max_32"],
                "transient_amp_over_rho_32": diag["transient_amp_over_rho_32"],
                "schur_nonnormality": diag["schur_nonnormality"],
                "eigvec_cond": diag["eigvec_cond"],
                "max_eps_1e6_amp_t32": max_eps_amp,
                "max_fp32_drift_t32": max_fp32_drift,
            }
        )

    # Rectangular c-spike mirroring Lean `rect_BA_norm_unbounded`
    rect_rows = []
    for c in (1, 10, 100):
        Ac = np.array([[1.0, 0.0, float(c)], [0.0, 1.0, 0.0]])
        Bc = np.array([[0.5, 0.0], [0.0, 0.25], [0.0, 0.0]])
        AB = Ac @ Bc
        BA = Bc @ Ac
        e3 = np.array([0.0, 0.0, 1.0])
        rect_rows.append(
            {
                "c": c,
                "intertwine_err": float(np.linalg.norm(Ac @ BA - AB @ Ac)),
                "AB_op_norm_2": float(np.linalg.norm(AB, ord=2)),
                "BA_op_norm_2": float(np.linalg.norm(BA, ord=2)),
                "BA_e3_norm_sq": float(np.sum((BA @ e3) ** 2)),
                "rho_AB": float(np.max(np.abs(np.linalg.eigvals(AB)))),
                "rho_BA": float(np.max(np.abs(np.linalg.eigvals(BA)))),
            }
        )

    # Zero-mode asymmetry mirroring Lean `zero_mode_*`
    Az = np.array([[1.0], [0.0]])
    Bz = np.array([[0.0, 1.0]])
    zero_mode = {
        "BA_frob": float(np.linalg.norm(Bz @ Az)),
        "AB_frob": float(np.linalg.norm(Az @ Bz)),
        "AB_sq_frob": float(np.linalg.norm((Az @ Bz) @ (Az @ Bz))),
        "nonzero_eigs_BA": [],
        "nonzero_eigs_AB": [],
    }

    # Shift ablation on nonnormal_linear m=12
    splits = {"long": [sample_linear_batch(W_t, U_t, b_t, C_t, d_t, d, 128, 99000 + d) for d in LONG_DEPTHS]}
    fit_auto = fit_darboux_to_jacobians(W_t[None, :, :], 12, mu_int=0.0, refine=False, ortho_A=True)
    shift_rows = []
    for label, lv in (("lam=0.0", 0.0), ("lam=0.25", 0.25), ("lam=0.5", 0.5), ("lam=0.9", 0.9), ("lam=1.0", 1.0), ("lam=auto", fit_auto.lam)):
        fl = fit_darboux_to_jacobians(W_t[None, :, :], 12, mu_int=0.0, fixed_lam=lv, refine=False, ortho_A=True)
        sc = LinearRecurrentCell(12, D_IN, D_OUT_LIN)
        _init_linear_from_map(sc, fl.L_tilde, fl.A, U_t, b_t, C_t, d_t)
        ev = _eval_linear_arm(sc, W_t, bridge_A=fl.A, lam_ref=lv, splits=splits)
        shift_rows.append(
            {
                "label": label,
                "lam": lv,
                "jac_fit_rel": fl.jac_fit_train_rel,
                "spec_haus_topm": ev["spec_haus_topm_nonzero"],
                "logit_rmse_long": ev["logit_rmse_long"],
                "recall_exact_long": ev["recall_exact_long"],
                "decay_rmse_long": ev["decay_rmse_long"],
                "transient_norm_max_32": ev["transient_norm_max_32"],
            }
        )

    nl_div_rows = []
    for x0 in (0.1, 0.5, 1.0, 1.5):
        a, b = float(x0), float(x0)
        for _ in range(16):
            a = float(np.tanh(0.5 * a))
            b = 0.5 * b + b * b if abs(b) < 1e100 else float("inf")
        nl_div_rows.append({"x0": x0, "f1_deriv_0": 0.5, "f2_deriv_0": 0.5, "f1_t16": a, "f2_t16": b})

    return {
        "gauge_sweep_m16": gauge_rows,
        "rect_c_spike": rect_rows,
        "zero_mode_asymmetry": zero_mode,
        "shift_ablation_linear_m12": shift_rows,
        "nonlinear_local_jacobian_div": nl_div_rows,
    }


def _aggregate(records: list[dict[str, Any]], keys: list[str]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        groups[(r["regime"], int(r["width"]), r["arm"])].append(r)
    rows = []
    for (reg, w, arm), items in sorted(groups.items()):
        row: dict[str, Any] = {"regime": reg, "width": w, "arm": arm, "n_seeds": len(items)}
        for k in keys:
            vals = [float(it[k]) for it in items if k in it and np.isfinite(it[k])]
            if vals:
                mean, lo, hi = _bootstrap_ci(vals, n_boot=2000, seed=42)
                row[f"{k}_mean"] = round(mean, 6)
                row[f"{k}_sd"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 6)
                row[f"{k}_ci_lo"] = round(lo, 6)
                row[f"{k}_ci_hi"] = round(hi, 6)
        rows.append(row)
    return rows


def _paired_diffs(records: list[dict[str, Any]], width: int, arm_a: str, arm_b: str, metric: str) -> dict[str, float]:
    by_seed_a = {r["seed"]: r[metric] for r in records if r["width"] == width and r["arm"] == arm_a}
    by_seed_b = {r["seed"]: r[metric] for r in records if r["width"] == width and r["arm"] == arm_b}
    common = sorted(set(by_seed_a) & set(by_seed_b))
    diffs = [float(by_seed_a[s] - by_seed_b[s]) for s in common if np.isfinite(by_seed_a[s]) and np.isfinite(by_seed_b[s])]
    mean, lo, hi = _bootstrap_ci(diffs, n_boot=2000, seed=123)
    return {"width": width, "arm_a": arm_a, "arm_b": arm_b, "metric": metric, "n_pairs": len(diffs), "diff_mean": round(mean, 6), "ci_lo": round(lo, 6), "ci_hi": round(hi, 6)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--teacher-steps", type=int, default=3000)
    ap.add_argument("--nl-ft-steps", type=int, default=1200)
    ap.add_argument("--lin-ft-steps", type=int, default=800)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=HERE / "receipts")
    args = ap.parse_args()

    seeds = [0] if args.smoke else list(range(args.seeds))
    t0 = time.perf_counter()
    lin = run_linear_regime(seeds, ft_steps=200 if args.smoke else args.lin_ft_steps)
    print(f"=== LINEAR REGIME DONE ({time.perf_counter()-t0:.1f}s) ===", flush=True)

    t1 = time.perf_counter()
    nl = run_nonlinear_regime(
        seeds,
        teacher_steps=3000 if args.smoke else args.teacher_steps,
        ft_steps=300 if args.smoke else args.nl_ft_steps,
    )
    print(f"=== NONLINEAR REGIME DONE ({time.perf_counter()-t1:.1f}s) ===", flush=True)

    sep = run_separation_suite()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    lin_keys = [
        "params", "flops_per_step", "lam", "spec_haus_topm_nonzero", "spec_haus_full",
        "rho_gap", "intertwine_res", "transient_norm_max_32", "transient_amp_over_rho_32",
        "schur_nonnormality", "eigvec_cond", "traj_rmse_id", "traj_rmse_long",
        "logit_rmse_id", "logit_rmse_mid", "logit_rmse_long",
        "recall_exact_long", "decay_rmse_long", "bottleneck_rank",
    ]
    nl_keys = [
        "params", "flops_per_step", "lam", "spec_haus_topm_nonzero", "spec_haus_full",
        "rho_gap", "intertwine_train_res", "intertwine_long_res", "transient_norm_max_32",
        "transient_amp_over_rho_32", "schur_nonnormality", "eigvec_cond",
        "nl_comm_err_long", "traj_rmse_id", "traj_rmse_long",
        "logit_rmse_id", "logit_rmse_mid", "logit_rmse_long",
        "primary_exact_id", "primary_exact_mid", "primary_exact_long",
        "mod8_ok_long", "parity_ok_long", "fsm_ok_long", "accum_ok_long",
        "recall_exact_id", "recall_exact_long", "decay_mse_long", "bottleneck_dff",
    ]

    paired = []
    for w in WIDTHS:
        paired.append(_paired_diffs(lin["records"], w, "darboux_zero_shot", "svd_zero_shot", "logit_rmse_long"))
        paired.append(_paired_diffs(lin["records"], w, "darboux_weighted_zs", "pca_state_zero_shot", "logit_rmse_long"))
        paired.append(_paired_diffs(lin["records"], w, "darboux_ft", "ordinary_distill", "logit_rmse_long"))
        paired.append(_paired_diffs(nl["records"], w, "darboux_ft", "ordinary_distill", "primary_exact_long"))
        paired.append(_paired_diffs(nl["records"], w, "darboux_ft", "svd_ft", "primary_exact_long"))
        paired.append(_paired_diffs(nl["records"], w, "darboux_ft", "pca_ft", "primary_exact_long"))
        paired.append(_paired_diffs(nl["records"], w, "darboux_weighted_ft", "ordinary_distill", "primary_exact_long"))

    summary = {
        "schema": "loopedtransformers.bd_compact_01.v2",
        "created_utc": datetime.now(UTC).isoformat(),
        "smoke": bool(args.smoke),
        "seeds": seeds,
        "widths": list(WIDTHS),
        "alpha_nl": ALPHA_NL,
        "curriculum_depths": list(CURRICULUM_DEPTHS),
        "eval_depths": {"id": list(TRAIN_DEPTHS), "mid": list(MID_DEPTHS), "long": list(LONG_DEPTHS)},
        "teacher_steps": args.teacher_steps,
        "nl_ft_steps": args.nl_ft_steps,
        "lin_ft_steps": args.lin_ft_steps,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "device": "cpu_f32_train_f64_spectral_eval",
        "pinned_refs": {
            "astra_kdv_07": "MoralityLabAI/RSITopology @ b2bc6bfff489c2cb32d8029b6f3cef705a17e407",
            "lean_cgrt_soak_02": "MoralityLabAI/LoopedTransformers @ 4ae41fdca531cf54483dea8d97f31a11efe2c77e",
        },
        "linear_teacher_info": lin["teacher_info"],
        "nonlinear_teachers": nl["teachers"],
        "linear_agg": _aggregate(lin["records"], lin_keys),
        "nonlinear_agg": _aggregate(nl["records"], nl_keys),
        "paired_diffs": paired,
        "separation_suite": sep,
    }
    raw = {
        "linear_records": lin["records"],
        "nonlinear_records": nl["records"],
    }
    out_sum = args.out_dir / ("smoke_summary.json" if args.smoke else "results_summary.json")
    out_raw = args.out_dir / ("smoke_raw.json" if args.smoke else "results_raw.json")
    out_sum.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    out_raw.write_text(json.dumps(raw, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"WROTE {out_sum.name} ({out_sum.stat().st_size:,} B) elapsed={summary['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

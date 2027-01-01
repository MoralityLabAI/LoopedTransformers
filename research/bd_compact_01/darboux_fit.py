"""Darboux rectangular factor fitter & spectral/nonnormality diagnostics for BD-COMPACT-01.

Fits (A in R^{m x n}, B in R^{n x m}, lam in R) to local Jacobians {J_k}_{k=1}^K collected
STRICTLY on train roots:
    min_{A, B, lam}  mean_k ||J_k - (B A + lam I_n)||_F^2
                   + mu_int * mean_k ||A J_k - (A B + lam I_m) A||_F^2
                   + reg * (||A||_F^2 + ||B||_F^2)

1. Closed-form shift initialization:
   For each candidate shift lam, Eckart-Young-Mirsky gives the exact global minimum of
   ||J_bar - (B A + lam I_n)||_F^2 over rank-m products B A via the truncated SVD of
   (J_bar - lam I_n). 1D grid + Brent minimization picks lam*.
2. Balanced SVD gauge:
   A_0 = S_m^{1/2} V_m^T  (row-orthonormalized option keeps ||A|| conditioned),
   B_0 = U_m S_m^{1/2}.
   (We explicitly support `gauge_kappa > 1` conjugation G = diag(geomspace(1, kappa, m))
    so (G A, B G^{-1}) preserves the EXACT nonzero spectrum while inducing nonnormal
    transient growth — empirical counterpart to Lean witness `rect_BA_norm_unbounded`!)
3. Joint L-BFGS refinement on {J_k} including the intertwining residual `mu_int > 0`
   so A prefers directions where ALL state-dependent local Jacobians commute best with
   the Darboux factor swap.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize, minimize_scalar


@dataclass
class DarbouxFit:
    A: np.ndarray        # (m, n)
    B: np.ndarray        # (n, m)
    lam: float
    L_tilde: np.ndarray  # (m, m) = A @ B + lam * I_m
    jac_fit_train_rel: float
    intertwine_train_rel: float
    lam_grid_best_err: float
    lam_zero_err: float


def _svd_factor(M: np.ndarray, m: int, ortho_A: bool = True) -> tuple[np.ndarray, np.ndarray, float]:
    """Return rank-m (A, B) with B @ A = SVD_m(M) and residual Frobenius norm."""
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    s_m = s[:m]
    U_m = U[:, :m]
    Vt_m = Vt[:m, :]
    if ortho_A:
        # Row-orthonormal gauge: A = Vt_m, B = U_m diag(s_m) -> ||A||_2 = 1, optimal conditioning of A!
        A = Vt_m.copy()
        B = U_m * s_m[None, :]
    else:
        rt = np.sqrt(np.maximum(s_m, 1e-18))
        A = rt[:, None] * Vt_m
        B = U_m * rt[None, :]
    tail_sq = float(np.sum(s[m:] ** 2))
    return A, B, float(np.sqrt(max(tail_sq, 0.0)))


def fit_darboux_to_jacobians(
    jacobians: np.ndarray,
    m: int,
    *,
    mu_int: float = 0.25,
    reg: float = 1e-7,
    fixed_lam: float | None = None,
    refine: bool = True,
    maxiter: int = 120,
    ortho_A: bool = True,
) -> DarbouxFit:
    """Fit (A, B, lam) strictly from train local Jacobians (K, n, n)."""
    K, n, n2 = jacobians.shape
    assert n == n2 and 1 <= m <= n
    J_bar = np.mean(jacobians, axis=0)
    j_norm_mean = float(np.mean(np.linalg.norm(jacobians, axis=(1, 2)))) + 1e-12

    def tail_err(lam_val: float) -> float:
        s = np.linalg.svd(J_bar - lam_val * np.eye(n), compute_uv=False)
        return float(np.sum(s[m:] ** 2))

    lam_zero_sq = tail_err(0.0)
    if fixed_lam is not None:
        lam0 = float(fixed_lam)
    else:
        # Search around diagonal mean and real spectrum range of J_bar
        eigs_r = np.real(np.linalg.eigvals(J_bar))
        lo = float(min(-0.5, np.min(eigs_r) - 0.25))
        hi = float(max(1.5, np.max(eigs_r) + 0.25))
        grid = np.linspace(lo, hi, 41)
        vals = [tail_err(float(g)) for g in grid]
        best_idx = int(np.argmin(vals))
        g_lo = float(grid[max(0, best_idx - 1)])
        g_hi = float(grid[min(len(grid) - 1, best_idx + 1)])
        res_s = minimize_scalar(tail_err, bounds=(g_lo, g_hi), method="bounded")
        lam0 = float(res_s.x) if res_s.success else float(grid[best_idx])

    lam_best_sq = tail_err(lam0)
    A0, B0, _ = _svd_factor(J_bar - lam0 * np.eye(n), m, ortho_A=ortho_A)

    # Subsample up to 128 Jacobians for L-BFGS intertwining refinement (exact gradient via chain rule)
    if refine and mu_int > 0.0 and K > 0:
        if K > 128:
            idx = np.linspace(0, K - 1, 128, dtype=np.int64)
            J_sub = jacobians[idx]
        else:
            J_sub = jacobians
        # Center-free exact gradient using precomputed J_bar and J_sub
        K_s = J_sub.shape[0]
        I_n = np.eye(n)
        I_m = np.eye(m)

        def pack(A: np.ndarray, B: np.ndarray, lam_v: float) -> np.ndarray:
            if fixed_lam is not None:
                return np.concatenate([A.ravel(), B.ravel()])
            return np.concatenate([A.ravel(), B.ravel(), np.array([lam_v])])

        def unpack(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
            a_sz = m * n
            A = x[:a_sz].reshape(m, n)
            B = x[a_sz : 2 * a_sz].reshape(n, m)
            lam_v = float(fixed_lam) if fixed_lam is not None else float(x[-1])
            return A, B, lam_v

        def loss_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
            A, B, lam_v = unpack(x)
            # Term 1: ||J_bar - (BA + lam I_n)||_F^2  (exact wrt mean_k ||J_k - M||_F^2 up to const!)
            M = B @ A + lam_v * I_n
            E = M - J_bar
            l_fit = float(np.sum(E * E))
            gA = 2.0 * (B.T @ E)
            gB = 2.0 * (E @ A.T)
            gLam = 2.0 * float(np.trace(E))

            # Term 2: mu_int * mean_k ||A J_k - (A B + lam I_m) A||_F^2
            # Note: A J_k - (AB + lam I_m) A = A (J_k - (BA + lam I_n)) = A (J_k - M)!
            # Scale normalization by (||A||_F^2 + 1) prevents trivial A -> 0 collapse!
            # Wait: also keep exact ||A J_k - L_tilde A||_F^2 with mild row-norm anchor on A.
            AB = A @ B + lam_v * I_m
            # Vectorized R_k = A @ J_k - AB @ A  (shape K_s, m, n)
            AJ = np.einsum("ij,kjl->kil", A, J_sub)
            R = AJ - (AB @ A)[None, :, :]
            l_int = (mu_int / K_s) * float(np.sum(R * R))
            # dL/d(AB): -2*(mu/K_s)*sum_k R_k A^T
            R_bar = np.mean(R, axis=0)
            gAB = -2.0 * mu_int * (R_bar @ A.T)
            # dL/dA: 2*(mu/K_s)*sum_k R_k J_k^T - 2*mu*AB^T R_bar + gAB @ B^T
            gA_int = (
                (2.0 * mu_int / K_s) * np.einsum("kij,klj->il", R, J_sub)
                - 2.0 * mu_int * (AB.T @ R_bar)
                + gAB @ B.T
            )
            gB_int = A.T @ gAB
            gLam_int = float(np.trace(gAB))

            # Tiny ridge + row-orthogonality anchor to keep gauge clean
            l_reg = reg * float(np.sum(A * A) + np.sum(B * B))
            AAt = A @ A.T - I_m
            w_orth = 1e-3 if ortho_A else 0.0
            l_orth = w_orth * float(np.sum(AAt * AAt))
            gA_orth = 4.0 * w_orth * (AAt @ A)

            gA_tot = gA + gA_int + 2.0 * reg * A + gA_orth
            gB_tot = gB + gB_int + 2.0 * reg * B
            gLam_tot = gLam + gLam_int
            tot = l_fit + l_int + l_reg + l_orth
            if fixed_lam is not None:
                return tot, np.concatenate([gA_tot.ravel(), gB_tot.ravel()])
            return tot, np.concatenate([gA_tot.ravel(), gB_tot.ravel(), np.array([gLam_tot])])

        opt = minimize(
            loss_and_grad,
            pack(A0, B0, lam0),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": maxiter, "ftol": 1e-12},
        )
        A, B, lam = unpack(opt.x)
    else:
        A, B, lam = A0, B0, lam0

    L_tilde = A @ B + lam * np.eye(m)
    M_fit = B @ A + lam * np.eye(n)
    jac_rel = float(np.mean(np.linalg.norm(jacobians - M_fit[None, :, :], axis=(1, 2)))) / j_norm_mean
    a_norm = float(np.linalg.norm(A)) + 1e-12
    int_rel = (
        float(
            np.mean(
                np.linalg.norm(
                    np.einsum("ij,kjl->kil", A, jacobians) - (L_tilde @ A)[None, :, :],
                    axis=(1, 2),
                )
            )
        )
        / (a_norm * j_norm_mean)
    )
    return DarbouxFit(
        A=A,
        B=B,
        lam=lam,
        L_tilde=L_tilde,
        jac_fit_train_rel=jac_rel,
        intertwine_train_rel=int_rel,
        lam_grid_best_err=float(np.sqrt(max(lam_best_sq, 0.0))),
        lam_zero_err=float(np.sqrt(max(lam_zero_sq, 0.0))),
    )


def fit_darboux_state_weighted(
    jacobians: np.ndarray,
    states: np.ndarray,
    m: int,
    *,
    eps_cov: float = 1e-6,
    fixed_lam: float | None = None,
) -> DarbouxFit:
    """State-weighted rectangular Darboux fit: min ||(J_bar - (BA + lam I)) S^{1/2}||_F^2.

    Weights Jacobian approximation error by the visited train-state covariance S = H^T H / K
    (exact oblique projection onto the reachable subspace), still returning a genuine rectangular
    Darboux pair (A, B, lam) with A (BA + lam I_n) = (AB + lam I_m) A.
    """
    _, n, _ = jacobians.shape
    J_bar = np.mean(jacobians, axis=0)
    H = states - np.mean(states, axis=0, keepdims=True)
    S = (H.T @ H) / max(1, H.shape[0]) + eps_cov * np.eye(n)
    evals, evecs = np.linalg.eigh(S)
    evals = np.maximum(evals, eps_cov)
    sqrt_S = (evecs * np.sqrt(evals)[None, :]) @ evecs.T
    inv_sqrt_S = (evecs * (1.0 / np.sqrt(evals))[None, :]) @ evecs.T

    def tail_err(lam_val: float) -> float:
        s = np.linalg.svd((J_bar - lam_val * np.eye(n)) @ sqrt_S, compute_uv=False)
        return float(np.sum(s[m:] ** 2))

    lam_zero_sq = tail_err(0.0)
    if fixed_lam is not None:
        lam = float(fixed_lam)
    else:
        eigs_r = np.real(np.linalg.eigvals(J_bar))
        lo = float(min(-0.5, np.min(eigs_r) - 0.25))
        hi = float(max(1.5, np.max(eigs_r) + 0.25))
        grid = np.linspace(lo, hi, 41)
        vals = [tail_err(float(g)) for g in grid]
        bi = int(np.argmin(vals))
        res_s = minimize_scalar(
            tail_err,
            bounds=(float(grid[max(0, bi - 1)]), float(grid[min(len(grid) - 1, bi + 1)])),
            method="bounded",
        )
        lam = float(res_s.x) if res_s.success else float(grid[bi])

    lam_best_sq = tail_err(lam)
    U, s, Vt = np.linalg.svd((J_bar - lam * np.eye(n)) @ sqrt_S, full_matrices=False)
    # (J_bar - lam I) ≈ (U_m diag(s_m)) (Vt_m inv_sqrt_S) = B @ A
    B = U[:, :m] * s[:m][None, :]
    A = Vt[:m, :] @ inv_sqrt_S
    # Row-orthonormalize A cleanly via QR of A^T: A = R^T Q^T -> A_new = Q^T, B_new = B R^T
    # (preserves B @ A AND keeps A well-conditioned!)
    Q_a, R_a = np.linalg.qr(A.T)
    A_orth = Q_a.T
    B_orth = B @ R_a.T

    L_tilde = A_orth @ B_orth + lam * np.eye(m)
    M_fit = B_orth @ A_orth + lam * np.eye(n)
    j_norm_mean = float(np.mean(np.linalg.norm(jacobians, axis=(1, 2)))) + 1e-12
    jac_rel = float(np.mean(np.linalg.norm(jacobians - M_fit[None, :, :], axis=(1, 2)))) / j_norm_mean
    a_norm = float(np.linalg.norm(A_orth)) + 1e-12
    int_rel = (
        float(
            np.mean(
                np.linalg.norm(
                    np.einsum("ij,kjl->kil", A_orth, jacobians) - (L_tilde @ A_orth)[None, :, :],
                    axis=(1, 2),
                )
            )
        )
        / (a_norm * j_norm_mean)
    )
    return DarbouxFit(
        A=A_orth,
        B=B_orth,
        lam=lam,
        L_tilde=L_tilde,
        jac_fit_train_rel=jac_rel,
        intertwine_train_rel=int_rel,
        lam_grid_best_err=float(np.sqrt(max(lam_best_sq, 0.0))),
        lam_zero_err=float(np.sqrt(max(lam_zero_sq, 0.0))),
    )


def apply_bad_gauge(
    A: np.ndarray,
    B: np.ndarray,
    lam: float,
    kappa: float = 20.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Conjugate (A, B) -> (G A, B G^{-1}) with cond(G) = kappa.

    Uses a rotated orthogonal basis Q so G does not accidentally align with (and precondition)
    an existing upper-triangular Schur basis; picks the worst of 4 deterministic orientations
    on transient norm while keeping ALL eigenvalues identical to machine precision.
    """
    m = A.shape[0]
    g_diag = np.geomspace(1.0, float(kappa), m)
    rng = np.random.default_rng(seed)
    if kappa <= 1.0 + 1e-12:
        return A.copy(), B.copy(), (A @ B + lam * np.eye(m))
    best = None
    best_peak = -1.0
    for _ in range(4):
        Q, _ = np.linalg.qr(rng.standard_normal((m, m)))
        G = (Q * g_diag[None, :]) @ Q.T
        G_inv = (Q * (1.0 / g_diag)[None, :]) @ Q.T
        A_g = G @ A
        B_g = B @ G_inv
        L_g = A_g @ B_g + lam * np.eye(m)
        Mt = np.eye(m)
        peak = 0.0
        for _ in range(32):
            Mt = Mt @ L_g
            peak = max(peak, float(np.linalg.norm(Mt, ord=2)))
        if peak > best_peak:
            best_peak = peak
            best = (A_g, B_g, L_g)
    assert best is not None
    return best


def spectral_diagnostics(
    J_teacher: np.ndarray,
    L_student: np.ndarray,
    lam: float = 0.0,
    horizon: int = 32,
) -> dict[str, float]:
    """Compute nonzero spectral match, spectral radius gap, nonnormality, and transient norm growth."""
    m = L_student.shape[0]
    et = np.linalg.eigvals(J_teacher)
    es = np.linalg.eigvals(L_student)
    # Match shifted eigenvalues (e - lam) by magnitude: top-m nonzero modes of teacher vs all m of student
    et_sh = et - lam
    es_sh = es - lam
    top_idx = np.argsort(-np.abs(et_sh))[:m]
    et_top = et_sh[top_idx]

    # Symmetric Hausdorff distance on complex plane between top-m teacher modes and student modes
    dmat = np.abs(et_top[:, None] - es_sh[None, :])
    h_ts = float(np.max(np.min(dmat, axis=1)))
    h_st = float(np.max(np.min(dmat, axis=0)))
    spec_haus_topm = max(h_ts, h_st)

    # Full spectrum Hausdorff (penalizes dropped n - m modes near lambda)
    dmat_full = np.abs(et[:, None] - es[None, :])
    spec_haus_full = max(
        float(np.max(np.min(dmat_full, axis=1))),
        float(np.max(np.min(dmat_full, axis=0))),
    )

    rho_t = float(np.max(np.abs(et)))
    rho_s = float(np.max(np.abs(es)))

    # Finite-horizon transient norm growth max_{1<=t<=H} ||L^t||_2 and amplification over rho^t
    Mt = np.eye(m)
    max_norm = 0.0
    max_amp = 0.0
    for t in range(1, horizon + 1):
        Mt = Mt @ L_student
        sn = float(np.linalg.norm(Mt, ord=2))
        max_norm = max(max_norm, sn)
        denom = max(rho_s ** t, 1e-12)
        max_amp = max(max_amp, sn / denom)

    # Schur nonnormality index: ||strictly upper T||_F / ||L||_F (0 iff normal!)
    from scipy.linalg import schur

    T_schur, _ = schur(L_student, output="complex")
    strict_upper = np.triu(T_schur, k=1)
    nonnorm_idx = float(np.linalg.norm(strict_upper) / (np.linalg.norm(L_student) + 1e-12))

    # Eigenvector condition number (inf fallback if defective)
    try:
        _, V = np.linalg.eig(L_student)
        ev_cond = float(np.linalg.cond(V))
        if not np.isfinite(ev_cond):
            ev_cond = 1e12
    except np.linalg.LinAlgError:
        ev_cond = 1e12

    return {
        "spec_haus_topm_nonzero": spec_haus_topm,
        "spec_haus_full": spec_haus_full,
        "rho_teacher": rho_t,
        "rho_student": rho_s,
        "rho_gap": abs(rho_s - rho_t),
        "transient_norm_max_32": max_norm,
        "transient_amp_over_rho_32": max_amp,
        "schur_nonnormality": nonnorm_idx,
        "eigvec_cond": min(ev_cond, 1e12),
    }


def intertwining_residual(A: np.ndarray, J_batch: np.ndarray, L_tilde: np.ndarray) -> float:
    """Mean normalized ||A J_k - L_tilde A||_F / (||A||_F ||J_k||_F)."""
    num = np.mean(
        np.linalg.norm(
            np.einsum("ij,kjl->kil", A, J_batch) - (L_tilde @ A)[None, :, :],
            axis=(1, 2),
        )
    )
    den = (float(np.linalg.norm(A)) + 1e-12) * (
        float(np.mean(np.linalg.norm(J_batch, axis=(1, 2)))) + 1e-12
    )
    return float(num / den)

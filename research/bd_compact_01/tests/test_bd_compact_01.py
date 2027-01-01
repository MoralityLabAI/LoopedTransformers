"""Unit tests for BD-COMPACT-01 Python numerics, gradient checks, and Lean-mirror witnesses."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from darboux_fit import (
    apply_bad_gauge,
    fit_darboux_to_jacobians,
    intertwining_residual,
    spectral_diagnostics,
)
from models import LinearRecurrentCell, ResidualFFNCell
from tasks import (
    D_IN,
    D_OUT_NL,
    build_nonnormal_linear_teacher,
    sample_nonlinear_batch,
)


def test_rectangular_darboux_identity_and_power_intertwining() -> None:
    rng = np.random.default_rng(0)
    m, n = 5, 11
    A = rng.standard_normal((m, n))
    B = rng.standard_normal((n, m))
    lam = 0.73
    L = B @ A + lam * np.eye(n)
    Lt = A @ B + lam * np.eye(m)
    assert np.allclose(A @ L, Lt @ A, atol=1e-12)
    for t in (0, 1, 2, 5, 10):
        assert np.allclose(
            A @ np.linalg.matrix_power(L, t),
            np.linalg.matrix_power(Lt, t) @ A,
            atol=1e-10,
        )


def test_nonzero_spectrum_preserved_and_bad_gauge_amplifies_transient() -> None:
    W_t, _, _, _, _, info = build_nonnormal_linear_teacher(32, seed=0)
    assert info["rho"] < 1.0
    assert info["max_pow_norm_2"] > 1.5  # genuinely nonnormal teacher!

    fit = fit_darboux_to_jacobians(W_t[None, :, :], 12, mu_int=0.0, refine=False, ortho_A=True)
    # Exact intertwining between fitted operator (BA + lam I) and swapped (AB + lam I)
    M_fit = fit.B @ fit.A + fit.lam * np.eye(32)
    assert intertwining_residual(fit.A, M_fit[None, :, :], fit.L_tilde) < 1e-13

    # Bad gauge keeps identical eigenvalues yet raises transient norm & eigenvector cond
    _, _, L_bg = apply_bad_gauge(fit.A, fit.B, fit.lam, kappa=100.0, seed=0)
    e1 = np.sort_complex(np.linalg.eigvals(fit.L_tilde))
    e2 = np.sort_complex(np.linalg.eigvals(L_bg))
    assert np.max(np.abs(e1 - e2)) < 1e-10
    d_good = spectral_diagnostics(W_t, fit.L_tilde, lam=fit.lam)
    d_bad = spectral_diagnostics(W_t, L_bg, lam=fit.lam)
    assert d_bad["transient_norm_max_32"] > d_good["transient_norm_max_32"]
    assert d_bad["eigvec_cond"] > d_good["eigvec_cond"]


def test_darboux_refine_reduces_intertwining_on_variable_jacobians() -> None:
    rng = np.random.default_rng(1)
    n, m = 10, 4
    base_A = rng.standard_normal((m, n))
    base_B = rng.standard_normal((n, m))
    jacs = np.stack(
        [base_B @ base_A + 0.5 * np.eye(n) + 0.05 * rng.standard_normal((n, n)) for _ in range(16)],
        axis=0,
    )
    f0 = fit_darboux_to_jacobians(jacs, m, mu_int=0.0, refine=False, ortho_A=True)
    f1 = fit_darboux_to_jacobians(jacs, m, mu_int=1.0, refine=True, maxiter=80, ortho_A=True)
    assert f1.intertwine_train_rel <= f0.intertwine_train_rel + 1e-6


def test_residual_ffn_analytic_jacobian_matches_autograd() -> None:
    torch.manual_seed(3)
    cell = ResidualFFNCell(8, 8, D_IN, D_OUT_NL, alpha=0.5)
    batch = sample_nonlinear_batch(4, 2, seed=11)
    jacs, _, _ = cell.local_jacobians(batch.u, max_k=4, seed=0)
    # Check one exact state (b=0, t=0)
    h0 = torch.zeros(1, 8, dtype=torch.float64, requires_grad=True)
    u0 = batch.u[0:1, 0, :]
    h1, _ = cell.step(h0, u0)
    J_auto = torch.stack(
        [torch.autograd.grad(h1[0, i], h0, retain_graph=True)[0][0] for i in range(8)],
        dim=0,
    ).detach().numpy()
    z0 = h0.detach() @ cell.W_in.T + u0 @ cell.U.T + cell.b
    s0 = (1.0 - torch.tanh(z0) ** 2)[0].detach().numpy()
    J_ana = np.eye(8) + 0.5 * ((cell.W_out.detach().numpy() * s0[None, :]) @ cell.W_in.detach().numpy())
    assert np.allclose(J_auto, J_ana, atol=1e-12)
    assert jacs.shape == (4, 8, 8)


def test_linear_cell_param_flop_sanity() -> None:
    c = LinearRecurrentCell(16, D_IN, 9)
    assert c.param_count() == 16 * 16 + 16 * D_IN + 16 + 9 * 16 + 9
    assert c.flops_per_step() == 2 * 16 * 16 + 2 * 16 * D_IN + 16

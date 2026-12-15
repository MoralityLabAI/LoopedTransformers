"""Phase F: Transcendgram, Spectral Geometry, Non-Normal Transient Growth & Observable-Subspace Analysis.

Controlled mathematical & synthetic CPU benchmark connecting:
  1. SPC-01 Fourier phase aliasing (`experiments/spectral_state_cost_v0`) vs short K-stage trajectories
  2. Non-normal nilpotent Jordan-3 shear witness (`rho(J) = 0` yet `||E_K|| = ((K-1)/(2K)) ||J^2 z|| > 0`)
     demonstrating why spectral-radius monitors miss transient amplification while Henrici &
     Transcendgram trajectory width detect it immediately
  3. Observable-subspace projection (`lsa/observability.py` `stack_transport` + `spectrum`):
     demonstrating that large hidden-state displacement `||E_K||` inside `ker(O)` causes ZERO
     readout shift, whereas small displacement aligned with the top right singular vector of `O`
     flips the margin (explaining why unprojected norm/spectral features have noisy utility signal!)
  4. Adaptive numerical integration comparison: Naive (`h=1`), Euler (`R_K`), Anchored (`H_{K,beta}`),
     and RK2 Midpoint against both the discrete trained endpoint `U(z)` and continuous ODE flow `exp(J) z`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lsa.observability import spectrum, stack_transport


def nilpotent_jordan3_witness() -> dict[str, Any]:
    """3x3 nilpotent shear J3 (all eigenvalues = 0!) exhibits exact non-zero Euler displacement."""
    gamma = 4.0
    J = np.array(
        [[0.0, gamma, 0.0],
         [0.0, 0.0, gamma],
         [0.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    I = np.eye(3, dtype=np.float64)
    z0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    U = I + J
    u_base = U @ z0
    # Continuous ODE flow exp(J) = I + J + (1/2) J^2
    exp_J = I + J + 0.5 * (J @ J)
    u_ode = exp_J @ z0

    eigs_J = np.linalg.eigvals(J)
    rho_J = float(np.max(np.abs(eigs_J)))
    henrici_J = math.sqrt(max(0.0, float(np.sum(J ** 2)) - float(np.sum(np.abs(eigs_J) ** 2))))

    by_k = {}
    for K in (1, 2, 3, 4, 8):
        # Damped Euler R_K = (I + J/K)^K
        D = I + J / float(K)
        R_K = np.linalg.matrix_power(D, K)
        z_euler = R_K @ z0
        disp_euler = float(np.linalg.norm(z_euler - u_base))
        exact_formula = ((K - 1.0) / (2.0 * K)) * (gamma ** 2)
        assert abs(disp_euler - exact_formula) < 1e-10

        # Naive U^K = (I + J)^K
        z_naive = np.linalg.matrix_power(U, K) @ z0
        disp_naive = float(np.linalg.norm(z_naive - u_base))

        # RK2 Midpoint (exact for quadratic exp(J) = I + J + 0.5 J^2 even at K=1!)
        step_rk2 = I + (1.0 / K) * J + 0.5 * ((1.0 / K) ** 2) * (J @ J)
        z_rk2 = np.linalg.matrix_power(step_rk2, K) @ z0
        disp_rk2_from_base = float(np.linalg.norm(z_rk2 - u_base))
        err_rk2_from_ode = float(np.linalg.norm(z_rk2 - u_ode))

        # Trajectory matrix for Transcendgram width
        cur = z0.copy()
        deltas = []
        for _ in range(K):
            nxt = D @ cur
            deltas.append(nxt - cur)
            cur = nxt
        sv = np.linalg.svd(np.stack(deltas, axis=0), compute_uv=False)
        by_k[f"K={K}"] = {
            "euler_disp_from_base": round(disp_euler, 6),
            "exact_nonnormal_formula": round(exact_formula, 6),
            "naive_disp_from_base": round(disp_naive, 6),
            "rk2_disp_from_base": round(disp_rk2_from_base, 6),
            "rk2_err_from_continuous_ode": round(err_rk2_from_ode, 10),
            "transcend_traj_width": round(float(np.sum(sv)), 6),
        }

    return {
        "matrix": "3x3 nilpotent Jordan shear (gamma=4)",
        "spectral_radius_J": rho_J,
        "henrici_nonnormality_J": round(henrici_J, 6),
        "finding": "Spectral radius rho(J)=0 is blind to quadratic non-normal amplification ((K-1)/(2K))*gamma^2; RK2 matches exp(J) exactly at K=1 (increasing displacement from trained U(z) to 0.5*gamma^2=8.0!).",
        "by_k": by_k,
    }


def observable_subspace_blindness_witness() -> dict[str, Any]:
    """Use lsa.observability to show unprojected displacement norm ||E_K|| is blind to readout alignment."""
    # 6D state, 2-layer coda + 2-class readout Q of rank 2 -> d_obs = 2, null_dimension = 4
    step1 = torch.eye(6)
    step2 = torch.eye(6)
    Q = torch.zeros(2, 6)
    Q[0, 0] = 1.0
    Q[1, 1] = 1.0
    inj = torch.eye(6)
    O = stack_transport([step1, step2], [Q, Q], inj)  # [4, 6]
    spec = spectrum(O)

    # Perturbation 1: huge displacement norm=10.0 purely inside ker(O) (dark fiber!)
    e_dark = torch.tensor([0.0, 0.0, 6.0, 8.0, 0.0, 0.0])
    # Perturbation 2: tiny displacement norm=0.5 aligned with observable subspace
    e_obs = torch.tensor([0.5, 0.0, 0.0, 0.0, 0.0, 0.0])

    # Margin shift ||O e||_inf
    shift_dark = float((O @ e_dark).abs().max().item())
    shift_obs = float((O @ e_obs).abs().max().item())
    assert shift_dark == 0.0 and shift_obs == 0.5
    return {
        "d_state": 6,
        "d_obs": spec["d_obs"],
        "null_dimension": spec["null_dimension"],
        "dark_displacement_norm": float(e_dark.norm().item()),
        "dark_readout_shift": shift_dark,
        "observable_displacement_norm": float(e_obs.norm().item()),
        "observable_readout_shift": shift_obs,
        "finding": "A 20x larger latent displacement in ker(O) produces zero logit change while a small displacement in range(O^T) shifts logits directly; unprojected norm/Fourier energy conflates dark and observable motion.",
    }


def short_trajectory_aliasing_limit() -> dict[str, Any]:
    """Exact Nyquist/aliasing limit on short K in {2, 3, 4} trajectories (connecting to SPC-01)."""
    # A trajectory with K+1 points (K=2 -> 3 points; K=3 -> 4 points; K=4 -> 5 points)
    # has only floor((K+1)/2) + 1 real FFT bins (2 bins for K=2, 3 bins for K=3, 3 bins for K=4).
    # Subtracting DC leaves at most 1 non-DC bin at K=2 and 2 non-DC bins at K=3, 4!
    rows = {}
    for K in (2, 3, 4, 6, 8):
        T = K + 1
        n_rfft_bins = T // 2 + 1
        n_non_dc_bins = n_rfft_bins - 1
        # Max k-sparse frequency support uniquely recoverable from T samples is floor(T/2)
        rows[f"K={K}"] = {
            "trajectory_points_T": T,
            "rfft_bins": n_rfft_bins,
            "non_dc_spectral_bins": n_non_dc_bins,
            "nyquist_resolves_multi_mode_oscillation": bool(n_non_dc_bins >= 2),
        }
    return {
        "finding": "At K=2 (T=3 points), centered DFT has only ONE non-DC frequency bin (trivially 100% energy, zero spectral shape information beyond scalar curvature!). Even at K=3,4 (T=4,5), there are only 2 non-DC bins (fundamental vs Nyquist), severely limiting Fourier resolution relative to measurement cost.",
        "by_k": rows,
    }


def main() -> None:
    receipt = {
        "evidence_class": "exact_synthetic_mathematical_witness; no_neural_claim",
        "nonnormal_jordan3_witness": nilpotent_jordan3_witness(),
        "observable_subspace_blindness": observable_subspace_blindness_witness(),
        "short_trajectory_aliasing_limit": short_trajectory_aliasing_limit(),
    }
    out = Path(__file__).resolve().parent / "receipts" / "phase_f_spectral_theory_witness.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

"""Shared LSA-principled looped transformer blocks and BPD/LSA steering primitives.

Grounded in Dec 2026 findings across LoopedTransformers (Huginn-0125 LSA, LMT-03,
LSA-02B/K) and BPD (nullspace_update, wemm_theta01, fiber01, RFW-04H):
  - SandwichBlock (4 RMSNorms/block, Takase depth scaling) + no-skip ContractiveAdapter
    A([s, e]) = W_s s + W_e e (prevents the pre-LN x+x0 norm explosion of c3/RLT-02).
  - Pre-adapter radial gate (scaling ||s_r|| right before A([s, e]) shifts the
    recurrent-vs-prelude balance, Huginn Probe 3).
  - Sphere-preserving tangent patches separating im(P_head) vs ker(P_head) dark fiber,
    paired with exact dose-matched tangent shams and pure-radial controls.
  - BPD float64 Tikhonov-regularized null-space protected linear updates
    D = N (X_new N)^+ R keeping collateral leak on protected states near zero.
  - Pass-indexed BPD component conflict (early-vs-late loop_cos) & LMT-03 depth
    gradient cosine diagnostics.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. LSA Contractive Sandwich Core & Legacy Comparator
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps)


class MultiHeadAttn(nn.Module):
    def __init__(self, d: int, heads: int, edge_types: int = 0, out_scale: float = 1.0):
        super().__init__()
        assert d % heads == 0
        self.h = heads
        self.hd = d // heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.type_bias = nn.Parameter(torch.zeros(edge_types, heads)) if edge_types > 0 else None
        if out_scale != 1.0:
            with torch.no_grad():
                self.o.weight.mul_(out_scale)

    def make_edge_bias(self, onehot: torch.Tensor, nonedge: torch.Tensor) -> torch.Tensor:
        assert self.type_bias is not None
        bias = (onehot @ self.type_bias.to(onehot.dtype)).permute(0, 3, 1, 2)
        return bias.masked_fill(nonedge[:, None], float("-inf"))

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, N, D = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        mask = attn_mask.to(q.dtype) if (attn_mask is not None and attn_mask.dtype != torch.bool) else attn_mask
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o(y.transpose(1, 2).reshape(B, N, D))


class SwiGLU(nn.Module):
    def __init__(self, d: int, mult: float = 2.667, out_scale: float = 1.0):
        super().__init__()
        h = max(d, int(round(d * mult / 8.0)) * 8)
        self.w12 = nn.Linear(d, 2 * h, bias=False)
        self.w3 = nn.Linear(h, d, bias=False)
        if out_scale != 1.0:
            with torch.no_grad():
                self.w3.weight.mul_(out_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class SandwichBlock(nn.Module):
    """Huginn-style 4-RMSNorm SandwichBlock with Takase depth-scaled residual branches.

    x'  = norm2(x  + Attn(norm1(x)))
    x'' = norm4(x' + MLP(norm3(x')))
    Projects state onto a learned RMS-ellipsoid after every sublayer.
    """
    def __init__(self, d: int, heads: int, edge_types: int = 0, exec_depth: int = 16):
        super().__init__()
        out_scale = 1.0 / math.sqrt(max(2.0, 2.0 * exec_depth))
        self.norm1 = RMSNorm(d)
        self.norm2 = RMSNorm(d)
        self.norm3 = RMSNorm(d)
        self.norm4 = RMSNorm(d)
        self.attn = MultiHeadAttn(d, heads, edge_types=edge_types, out_scale=out_scale)
        self.mlp = SwiGLU(d, out_scale=out_scale)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.norm2(x + self.attn(self.norm1(x), attn_mask=attn_mask))
        x = self.norm4(x + self.mlp(self.norm3(x)))
        return x


class LegacyPreLNBlock(nn.Module):
    """Reproduces lcgrt/tactic_lm.py's unnormalized pre-LN block (no post-norm)."""
    def __init__(self, d: int, heads: int, edge_types: int = 0):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.n2 = nn.LayerNorm(d)
        self.attn = MultiHeadAttn(d, heads, edge_types=edge_types)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.n1(x), attn_mask=attn_mask)
        return x + self.mlp(self.n2(x))


class ContractiveAdapter(nn.Module):
    """No-skip concat adapter A([s, e]) = W_s s + W_e e (Huginn Finding 3).

    Initialized so ||W_s||_2 < 1 (strict contraction on recurrent state) and
    ||W_e||_2 ~ 0.5-0.8 (prelude anchor).
      - init_mode="orthogonal": Haar-random orthogonal blocks (fast contraction).
      - init_mode="identity": identity-centered contraction (W_s = ws_init_scale * I + 0.02 eps,
        W_e = we_init_scale * I + 0.02 eps), avoiding coordinate-basis spinning across loops
        and unlocking OOD depth extrapolation + mid-loop dark-fiber rotation (Arm 2 finding).
    Exposes a pre-adapter radial_scale dial (Huginn Probe 3) and `enforce_ws_cap(max_sigma)`.
    """
    def __init__(
        self,
        d: int,
        ws_init_scale: float = 0.65,
        we_init_scale: float = 0.80,
        *,
        init_mode: str = "orthogonal",
    ):
        super().__init__()
        self.d = d
        self.init_mode = init_mode
        self.weight = nn.Parameter(torch.empty(d, 2 * d))
        with torch.no_grad():
            if init_mode == "identity":
                eye = torch.eye(d)
                ws = eye * ws_init_scale + torch.randn(d, d) * 0.02
                we = eye * we_init_scale + torch.randn(d, d) * 0.02
            elif init_mode == "orthogonal":
                ws = torch.empty(d, d)
                we = torch.empty(d, d)
                nn.init.orthogonal_(ws)
                nn.init.orthogonal_(we)
                ws.mul_(ws_init_scale)
                we.mul_(we_init_scale)
            else:
                raise ValueError(f"unknown init_mode={init_mode!r}")
            self.weight[:, :d].copy_(ws)
            self.weight[:, d:].copy_(we)

    @torch.no_grad()
    def enforce_ws_cap(self, max_sigma: float = 0.92) -> float:
        """Project singular values of W_s to <= max_sigma in place; returns pre-cap sigma1."""
        ws = self.weight.data[:, : self.d].float()
        u, s, vh = torch.linalg.svd(ws, full_matrices=False)
        s1 = float(s[0].item()) if s.numel() else 0.0
        if s1 > max_sigma:
            s_clamped = s.clamp(max=max_sigma)
            self.weight.data[:, : self.d].copy_((u * s_clamped) @ vh)
        return s1

    @property
    def w_s(self) -> torch.Tensor:
        return self.weight[:, : self.d]

    @property
    def w_e(self) -> torch.Tensor:
        return self.weight[:, self.d :]

    def forward(
        self,
        s: torch.Tensor,
        e: torch.Tensor,
        *,
        radial_scale: float = 1.0,
    ) -> torch.Tensor:
        if radial_scale != 1.0:
            s = s * radial_scale
        return F.linear(torch.cat([s, e], dim=-1), self.weight)

    @torch.no_grad()
    def spectral_audit(self, k: int = 8) -> dict:
        ws = self.w_s.detach().float().cpu().numpy()
        we = self.w_e.detach().float().cpu().numpy()
        us, ss, _ = np.linalg.svd(ws, full_matrices=False)
        ue, se, _ = np.linalg.svd(we, full_matrices=False)
        kk = min(k, len(ss), len(se))
        overlap = float(np.sum((us[:, :kk].T @ ue[:, :kk]) ** 2) / max(1, kk))
        ps = ss ** 2
        pe = se ** 2
        ps_n = ps / max(1e-12, float(ps.sum()))
        pe_n = pe / max(1e-12, float(pe.sum()))
        erank_s = float(np.exp(-np.sum(ps_n * np.log(np.maximum(ps_n, 1e-12)))))
        erank_e = float(np.exp(-np.sum(pe_n * np.log(np.maximum(pe_n, 1e-12)))))
        return {
            "ws_sigma1": float(ss[0]),
            "we_sigma1": float(se[0]),
            "ws_we_sigma1_ratio": float(ss[0] / max(1e-12, se[0])),
            "ws_sv_gt1": int((ss > 1.0).sum()),
            "we_sv_gt1": int((se > 1.0).sum()),
            "ws_median_sv": float(np.median(ss)),
            "we_median_sv": float(np.median(se)),
            "ws_frob": float(np.linalg.norm(ws, "fro")),
            "we_frob": float(np.linalg.norm(we, "fro")),
            "ws_erank": erank_s,
            "we_erank": erank_e,
            "top_k_subspace_overlap": overlap,
            "k": kk,
        }


# ---------------------------------------------------------------------------
# 2. LSA Sphere-Preserving Steering, Fiber Decomposition & Matched Shams
# ---------------------------------------------------------------------------

def sphere_preserving_patch(
    s: torch.Tensor,
    direction: torch.Tensor,
    chord_frac: float,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, dict]:
    """Rotate `s` along the great circle toward `direction` by chord fraction `chord_frac`.

    Matches DeliHookBus.make_sphere_preserving_patch:
      ||s_patched||_2 == ||s||_2 (radius_rel_err < 1e-6)
      ||s_patched - s||_2 == |chord_frac| * ||s||_2  (for |chord_frac| <= 2)
    Works on arbitrary trailing-D tensor `s` with broadcastable `direction`.
    """
    orig_dtype = s.dtype
    x = s.float()
    d = direction.float()
    if d.shape != x.shape:
        d = d.expand_as(x)
    r = x.norm(dim=-1, keepdim=True).clamp(min=eps)
    u = x / r
    # Project direction onto tangent space orthogonal to u
    tang = d - (d * u).sum(dim=-1, keepdim=True) * u
    tnorm = tang.norm(dim=-1, keepdim=True)
    valid = tnorm > eps
    t_hat = torch.where(valid, tang / tnorm.clamp(min=eps), torch.zeros_like(tang))
    c = float(max(-1.999, min(1.999, chord_frac)))
    # On unit sphere: ||(cos theta - 1) u + sin theta t_hat|| = 2 sin(|theta|/2) = |c|
    sin_half = min(0.999999, abs(c) / 2.0)
    theta = 2.0 * math.asin(sin_half) * (1.0 if c >= 0 else -1.0)
    u_new = math.cos(theta) * u + math.sin(theta) * t_hat
    patched = torch.where(valid, u_new * r, x)
    with torch.no_grad():
        rad_err = float(((patched.norm(dim=-1) - r.squeeze(-1)).abs() / r.squeeze(-1)).max().item())
        actual_chord = float(((patched - x).norm(dim=-1) / r.squeeze(-1)).mean().item())
    return patched.to(orig_dtype), {"radius_rel_err": rad_err, "mean_chord_frac": actual_chord}


def split_head_fiber(direction: torch.Tensor, head_weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Decompose `direction` (..., D) into im(P_head) (observable) and ker(P_head) (dark fiber).

    `head_weight` has shape [C, D] (row space is the readout subspace).
    """
    w = head_weight.detach().float()
    if w.ndim == 1:
        w = w[None, :]
    # Orthonormal basis Q [D, r] of row space of head_weight
    _, S, Vh = torch.linalg.svd(w, full_matrices=False)
    tol = max(w.shape) * 1e-6 * float(S[0].item()) if S.numel() else 0.0
    rank = int((S > tol).sum().item()) if S.numel() else 0
    if rank == 0:
        return torch.zeros_like(direction), direction.clone()
    Q = Vh[:rank].T.to(direction.device, dtype=direction.dtype)  # [D, rank]
    obs = (direction @ Q) @ Q.T
    dark = direction - obs
    return obs, dark


def matched_tangent_sham(
    s: torch.Tensor,
    chord_frac: float,
    rng: torch.Generator | None = None,
    head_weight: torch.Tensor | None = None,
    dark_only: bool = False,
) -> tuple[torch.Tensor, dict]:
    """Dose-matched random tangent sphere-preserving control (same radius & chord norm)."""
    rand_dir = torch.randn(s.shape, dtype=torch.float32, device=s.device, generator=rng)
    if dark_only and head_weight is not None:
        _, rand_dir = split_head_fiber(rand_dir, head_weight)
    return sphere_preserving_patch(s, rand_dir, chord_frac)


def pure_radial_control(s: torch.Tensor, chord_frac: float) -> torch.Tensor:
    """Pure radial scaling s * (1 + chord_frac), matching L2 displacement ||delta|| = |c| ||s||."""
    return s * (1.0 + float(chord_frac))


def fiber_preserving_dark_patch(
    s: torch.Tensor,
    direction: torch.Tensor,
    head_weight: torch.Tensor,
    chord_frac: float,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, dict]:
    """Rotate ONLY the ker(P_head) component of `s` while keeping P_head(s) and ||s||_2 invariant.

    Decomposes s = s_obs + s_dark via `split_head_fiber`, rotates s_dark along the dark
    component of `direction` on the s_dark sphere, and recombines s_obs + s_dark_patched.
    Guarantees both ||s_patched||_2 == ||s||_2 AND P_head(s_patched) == P_head(s).
    """
    s_obs, s_dark = split_head_fiber(s, head_weight)
    _, d_dark = split_head_fiber(direction, head_weight)
    s_dark_patched, pinfo = sphere_preserving_patch(s_dark, d_dark, chord_frac, eps=eps)
    patched = s_obs + s_dark_patched
    with torch.no_grad():
        r0 = s.float().norm(dim=-1).clamp(min=eps)
        r1 = patched.float().norm(dim=-1)
        rad_err = float(((r1 - r0).abs() / r0).max().item())
        w = head_weight.detach().float().to(s.device)
        if w.ndim == 1:
            w = w[None, :]
        head_err = float(((patched.float() - s.float()) @ w.T).abs().max().item())
    return patched.to(s.dtype), {
        "radius_rel_err": rad_err,
        "head_invariance_err": head_err,
        "dark_chord_frac": pinfo["mean_chord_frac"],
    }


class VisitDecoupledAdapter(nn.Module):
    """Tiny BPD visit-decoupled low-rank residual adapter (zero-init identity).

    mode:
      - 'late_only': active only for loop r >= max(1, K // 2)
      - 'early_only': active only for loop r < max(1, K // 2)
      - 'shared_all': active on all loops 0 <= r < K
    """
    def __init__(self, d: int, rank: int = 8, mode: str = "late_only"):
        super().__init__()
        if mode not in ("late_only", "early_only", "shared_all"):
            raise ValueError(f"unknown mode={mode!r}")
        self.mode = mode
        self.down = nn.Linear(d, rank, bias=False)
        self.up = nn.Linear(rank, d, bias=False)
        nn.init.normal_(self.down.weight, std=0.05)
        nn.init.zeros_(self.up.weight)

    def active(self, r: int, K: int) -> bool:
        mid = max(1, K // 2)
        if self.mode == "late_only":
            return r >= mid
        if self.mode == "early_only":
            return r < mid
        return True

    def forward(self, s: torch.Tensor, r: int, K: int) -> torch.Tensor:
        if not self.active(r, K):
            return s
        return s + self.up(F.silu(self.down(s)))


# ---------------------------------------------------------------------------
# 3. BPD Float64 Tikhonov Null-Space Protected Steering (from BPD-nullspace01)
# ---------------------------------------------------------------------------

def _spd_solve_np(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    w, V = np.linalg.eigh(A)
    return V @ ((V.T @ B) / np.maximum(w, np.finfo(np.float64).tiny)[:, None])


def _pinv_solve_np(A: np.ndarray, R: np.ndarray, rcond: float = 1e-12, ridge_rel: float = 0.0) -> np.ndarray:
    m, k = A.shape
    if k == 0 or m == 0:
        return np.zeros((k, R.shape[1]), dtype=np.float64)
    if ridge_rel > 0.0:
        s = np.linalg.svd(A, compute_uv=False)
        smax = float(s[0]) if s.size else 0.0
        if smax == 0.0:
            return np.zeros((k, R.shape[1]), dtype=np.float64)
        mu = float(ridge_rel) * (smax ** 2)
        if m >= k:
            return _spd_solve_np(A.T @ A + mu * np.eye(k), A.T @ R)
        return A.T @ _spd_solve_np(A @ A.T + mu * np.eye(m), R)
    return np.linalg.pinv(A, rcond=rcond) @ R


def keep_leak(X_keep: np.ndarray, D: np.ndarray) -> float:
    """Scale-free leak ||X_keep D||_F / (||X_keep||_2 ||D||_F), in [0, 1]."""
    Xk = np.asarray(X_keep, dtype=np.float64)
    D64 = np.asarray(D, dtype=np.float64)
    nd = float(np.linalg.norm(D64))
    if nd == 0.0 or Xk.size == 0:
        return 0.0
    nk = float(np.linalg.norm(Xk, 2))
    if nk == 0.0:
        return 0.0
    return float(np.linalg.norm(Xk @ D64) / (nk * nd))


def bpd_nullspace_update(
    X_keep: np.ndarray,
    X_new: np.ndarray,
    R: np.ndarray,
    *,
    ridge_rel: float = 1e-2,
    rank: int | None = None,
    keep_tol: float | None = None,
    keep_energy_frac: float | None = None,
    max_norm: float | None = None,
) -> tuple[np.ndarray, dict]:
    """Stable BPD null-space protected weight edit D (d_in x d_out) for linear layer W (d_out x d_in).

    Apply as W_new = W + D.T. Guarantees X_keep @ D ~= 0 (leak ~ 1e-16 in float64
    when X_keep is rank-deficient, or bounded by retained null basis when using
    keep_energy_frac for high-rank empirical feature sets).
    """
    Xk = np.asarray(X_keep, dtype=np.float64)
    Xn = np.asarray(X_new, dtype=np.float64)
    R64 = np.asarray(R, dtype=np.float64)
    if R64.ndim == 1:
        R64 = R64[:, None]
    d_in = Xn.shape[1]
    if Xk.size == 0:
        N = np.eye(d_in, dtype=np.float64)
        r_keep = 0
    else:
        _, S, Vt = np.linalg.svd(Xk, full_matrices=True)
        if keep_energy_frac is not None and S.size:
            cum = np.cumsum(S ** 2) / max(1e-30, float(np.sum(S ** 2)))
            r_keep = int(np.searchsorted(cum, keep_energy_frac) + 1)
            r_keep = min(r_keep, max(0, d_in - 1))
        else:
            tol = keep_tol if keep_tol is not None else float(max(Xk.shape) * np.finfo(np.float64).eps)
            cut = tol * (float(S[0]) if S.size else 0.0)
            r_keep = int((S > cut).sum()) if S.size else 0
            if r_keep >= d_in:
                # Fall back to protecting top 80% dims so nullspace is non-empty
                r_keep = max(0, int(round(0.8 * d_in)))
        N = Vt[r_keep:].T.copy()  # [d_in, d_null]
    d_null = N.shape[1]
    A = Xn @ N  # [m, d_null]
    Z = _pinv_solve_np(A, R64, ridge_rel=ridge_rel)  # [d_null, d_out]
    D = N @ Z  # [d_in, d_out]
    if rank is not None and rank > 0 and min(D.shape) > rank:
        U, s, Vt_d = np.linalg.svd(D, full_matrices=False)
        D = (U[:, :rank] * s[:rank]) @ Vt_d[:rank]
        # Re-project columns into N to preserve exact nullspace orthogonality
        D = N @ (N.T @ D)
    raw_norm = float(np.linalg.norm(D))
    if max_norm is not None and raw_norm > max_norm > 0:
        D = D * (max_norm / raw_norm)
    lk = keep_leak(Xk, D)
    resid_before = float(np.linalg.norm(R64))
    resid_after = float(np.linalg.norm(R64 - Xn @ D))
    return D, {
        "d_in": d_in,
        "keep_rank": r_keep,
        "null_dim": d_null,
        "keep_leak": lk,
        "edit_frob": float(np.linalg.norm(D)),
        "raw_frob": raw_norm,
        "target_resid_rel": resid_after / max(1e-12, resid_before),
    }


def unprotected_svd_update(
    X_new: np.ndarray,
    R: np.ndarray,
    *,
    ridge_rel: float = 1e-2,
    rank: int | None = None,
    max_norm: float | None = None,
) -> tuple[np.ndarray, dict]:
    """Unprotected ridge/SVD update comparator (ignores X_keep)."""
    Xn = np.asarray(X_new, dtype=np.float64)
    R64 = np.asarray(R, dtype=np.float64)
    if R64.ndim == 1:
        R64 = R64[:, None]
    D = _pinv_solve_np(Xn, R64, ridge_rel=ridge_rel)
    if rank is not None and rank > 0 and min(D.shape) > rank:
        U, s, Vt = np.linalg.svd(D, full_matrices=False)
        D = (U[:, :rank] * s[:rank]) @ Vt[:rank]
    raw_norm = float(np.linalg.norm(D))
    if max_norm is not None and raw_norm > max_norm > 0:
        D = D * (max_norm / raw_norm)
    return D, {"edit_frob": float(np.linalg.norm(D)), "raw_frob": raw_norm}


# ---------------------------------------------------------------------------
# 4. BPD Pass-Indexed Component Audit & LMT-03 Depth-Gradient Conflict
# ---------------------------------------------------------------------------

@torch.no_grad()
def bpd_pass_component_audit(
    acts_by_loop: list[torch.Tensor],
    weight: torch.Tensor,
    top_r: int = 16,
) -> dict:
    """Decompose tied projection `weight` [d_out, d_in] into rank-1 components (U, S, Vt)
    and measure pass-indexed component energy g_{p, c} plus early-vs-late loop_cos.

    `acts_by_loop`: list of T tensors of shape [..., d_in] recorded at each loop pass.
    """
    W = weight.detach().float().cpu().numpy()
    U, S, Vt = np.linalg.svd(W, full_matrices=False)
    r = min(top_r, len(S))
    V_top = Vt[:r]  # [r, d_in]
    S_top = S[:r]
    pass_profiles = []
    for a in acts_by_loop:
        flat = a.detach().float().cpu().reshape(-1, W.shape[1]).numpy()
        # Per-component RMS contribution ||(flat @ v_c) * s_c||_rms
        proj = flat @ V_top.T  # [M, r]
        rms = np.sqrt(np.mean(proj ** 2, axis=0)) * S_top
        pass_profiles.append(rms)
    G = np.stack(pass_profiles, axis=0)  # [T, r]
    T = G.shape[0]
    mid = max(1, T // 2)
    early = G[:mid].mean(axis=0)
    late = G[mid:].mean(axis=0)
    cos_el = float(np.dot(early, late) / max(1e-12, np.linalg.norm(early) * np.linalg.norm(late)))
    # Top specialized early vs late components
    ratio = (late + 1e-8) / (early + 1e-8)
    return {
        "n_loops": T,
        "rank": r,
        "early_late_profile_cos": cos_el,
        "per_loop_total_energy": [round(float(x), 5) for x in G.sum(axis=1)],
        "max_late_to_early_ratio": float(ratio.max()),
        "min_late_to_early_ratio": float(ratio.min()),
        "late_specialized_components": [int(i) for i in np.argsort(-ratio)[:4]],
        "early_specialized_components": [int(i) for i in np.argsort(ratio)[:4]],
    }


def depth_gradient_cosines(
    params: list[torch.nn.Parameter],
    loss_fn_by_depth: dict[int, Callable[[], torch.Tensor]],
) -> dict:
    """Measure LMT-03 pairwise gradient cosines cos(G_k1, G_k2) across loop depths."""
    depths = sorted(loss_fn_by_depth)
    vecs = {}
    norms = {}
    for k in depths:
        for p in params:
            if p.grad is not None:
                p.grad = None
        loss = loss_fn_by_depth[k]()
        grads = torch.autograd.grad(loss, params, allow_unused=True)
        flat = torch.cat([(g.detach().float().reshape(-1) if g is not None
                           else torch.zeros(p.numel(), dtype=torch.float32, device=p.device))
                          for p, g in zip(params, grads)])
        vecs[k] = flat
        norms[k] = float(flat.norm().item())
    pair_cos = {}
    for i, k1 in enumerate(depths):
        for k2 in depths[i + 1:]:
            den = max(1e-12, norms[k1] * norms[k2])
            pair_cos[f"cos_{k1}_{k2}"] = round(float(torch.dot(vecs[k1], vecs[k2]).item() / den), 4)
    return {"depths": depths, "grad_norms": {str(k): round(norms[k], 5) for k in depths}, "pair_cos": pair_cos}

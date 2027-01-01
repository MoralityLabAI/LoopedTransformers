"""Tiny recurrent models with exact analytic Jacobians and FLOP/param accounting."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class ResidualFFNCell(nn.Module):
    """Residual looped-FFN recurrent cell:

        h_{t+1} = h_t + alpha * W_out @ tanh(W_in @ h_t + U @ u_t + b)
        y_t     = C @ h_t + d

    Analytic local Jacobian:
        J(h_t, u_t) = I_n + alpha * W_out @ diag(1 - tanh^2(z_t)) @ W_in
    """

    def __init__(
        self,
        width: int,
        d_ff: int,
        d_in: int,
        d_out: int,
        alpha: float = 0.5,
    ) -> None:
        super().__init__()
        self.width = width
        self.d_ff = d_ff
        self.d_in = d_in
        self.d_out = d_out
        self.alpha = float(alpha)

        self.W_in = nn.Parameter(torch.empty(d_ff, width, dtype=torch.float64))
        self.W_out = nn.Parameter(torch.empty(width, d_ff, dtype=torch.float64))
        self.U = nn.Parameter(torch.empty(d_ff, d_in, dtype=torch.float64))
        self.b = nn.Parameter(torch.zeros(d_ff, dtype=torch.float64))
        self.C = nn.Parameter(torch.empty(d_out, width, dtype=torch.float64))
        self.d = nn.Parameter(torch.zeros(d_out, dtype=torch.float64))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.orthogonal_(self.W_in, gain=0.8)
        nn.init.orthogonal_(self.W_out, gain=0.4)
        nn.init.normal_(self.U, std=0.35)
        nn.init.zeros_(self.b)
        nn.init.normal_(self.C, std=0.35 / np.sqrt(self.width))
        nn.init.zeros_(self.d)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def flops_per_step(self) -> int:
        """MAC*2 FLOPs for one recurrent step (excl. final readout)."""
        return (
            2 * self.d_ff * self.width  # W_in @ h
            + 2 * self.d_ff * self.d_in  # U @ u
            + 2 * self.width * self.d_ff  # W_out @ a
            + 2 * self.d_ff  # bias + tanh proxy
            + 2 * self.width  # alpha * delta + residual add
        )

    def total_flops(self, depth: int) -> int:
        return depth * self.flops_per_step() + 2 * self.d_out * self.width + self.d_out

    def step(self, h: torch.Tensor, u_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = h @ self.W_in.T + u_t @ self.U.T + self.b
        a = torch.tanh(z)
        h_next = h + self.alpha * (a @ self.W_out.T)
        return h_next, z

    def forward(
        self, u: torch.Tensor, return_states: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, depth, _ = u.shape
        h = torch.zeros((bsz, self.width), dtype=u.dtype, device=u.device)
        if return_states:
            hs = [h]
            zs = []
            for t in range(depth):
                h, z = self.step(h, u[:, t, :])
                hs.append(h)
                zs.append(z)
            y = h @ self.C.T + self.d
            return y, torch.stack(hs, dim=1), torch.stack(zs, dim=1)
        for t in range(depth):
            h, _ = self.step(h, u[:, t, :])
        return h @ self.C.T + self.d

    @torch.no_grad()
    def local_jacobians(self, u: torch.Tensor, max_k: int = 256, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Collect analytic local Jacobians J_k = dh_{t+1}/dh_t on given batch u (train only!).

        Returns (jacobians [K, n, n], mean_sech2 [d_ff], states [K, n]).
        """
        _, hs, zs = self.forward(u, return_states=True)
        bsz, depth, _ = zs.shape
        z_flat = zs.reshape(bsz * depth, self.d_ff)
        h_flat = hs[:, :-1, :].reshape(bsz * depth, self.width)
        rng = np.random.default_rng(seed)
        total = z_flat.shape[0]
        k = min(max_k, total)
        idx = rng.choice(total, size=k, replace=False)
        z_sub = z_flat[idx]
        h_sub = h_flat[idx].numpy()
        sech2 = (1.0 - torch.tanh(z_sub) ** 2).numpy()  # (K, d_ff)
        W_out = self.W_out.numpy()
        W_in = self.W_in.numpy()
        I_n = np.eye(self.width, dtype=np.float64)
        # J_k = I_n + alpha * (W_out * sech2[k]) @ W_in
        jacs = I_n[None, :, :] + self.alpha * np.einsum("ij,kj,jl->kil", W_out, sech2, W_in)
        return jacs, np.mean(sech2, axis=0), h_sub

    @torch.no_grad()
    def linear_approx_matrix(self, mean_sech2: np.ndarray | None = None) -> np.ndarray:
        if mean_sech2 is None:
            mean_sech2 = np.ones(self.d_ff, dtype=np.float64)
        W_out = self.W_out.numpy()
        W_in = self.W_in.numpy()
        return np.eye(self.width, dtype=np.float64) + self.alpha * ((W_out * mean_sech2[None, :]) @ W_in)


class LinearRecurrentCell(nn.Module):
    """Affine-recurrent cell: h_{t+1} = W @ h_t + U @ u_t + b, y_t = C @ h_t + d."""

    def __init__(self, width: int, d_in: int, d_out: int) -> None:
        super().__init__()
        self.width = width
        self.d_in = d_in
        self.d_out = d_out
        self.W = nn.Parameter(torch.empty(width, width, dtype=torch.float64))
        self.U = nn.Parameter(torch.empty(width, d_in, dtype=torch.float64))
        self.b = nn.Parameter(torch.zeros(width, dtype=torch.float64))
        self.C = nn.Parameter(torch.empty(d_out, width, dtype=torch.float64))
        self.d = nn.Parameter(torch.zeros(d_out, dtype=torch.float64))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.orthogonal_(self.W, gain=0.8)
        nn.init.normal_(self.U, std=0.3)
        nn.init.zeros_(self.b)
        nn.init.normal_(self.C, std=0.3 / np.sqrt(self.width))
        nn.init.zeros_(self.d)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def flops_per_step(self) -> int:
        return 2 * self.width * self.width + 2 * self.width * self.d_in + self.width

    def total_flops(self, depth: int) -> int:
        return depth * self.flops_per_step() + 2 * self.d_out * self.width + self.d_out

    def forward(self, u: torch.Tensor, return_states: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        bsz, depth, _ = u.shape
        h = torch.zeros((bsz, self.width), dtype=u.dtype, device=u.device)
        if return_states:
            hs = [h]
            for t in range(depth):
                h = h @ self.W.T + u[:, t, :] @ self.U.T + self.b
                hs.append(h)
            return h @ self.C.T + self.d, torch.stack(hs, dim=1)
        for t in range(depth):
            h = h @ self.W.T + u[:, t, :] @ self.U.T + self.b
        return h @ self.C.T + self.d


class LowRankLinearRecurrentCell(nn.Module):
    """Parameter-matched low-rank bottleneck linear cell: W = W_out @ W_in (width n, rank r)."""

    def __init__(self, width: int, rank: int, d_in: int, d_out: int) -> None:
        super().__init__()
        self.width = width
        self.rank = rank
        self.d_in = d_in
        self.d_out = d_out
        self.W_in = nn.Parameter(torch.empty(rank, width, dtype=torch.float64))
        self.W_out = nn.Parameter(torch.empty(width, rank, dtype=torch.float64))
        self.U = nn.Parameter(torch.empty(width, d_in, dtype=torch.float64))
        self.b = nn.Parameter(torch.zeros(width, dtype=torch.float64))
        self.C = nn.Parameter(torch.empty(d_out, width, dtype=torch.float64))
        self.d = nn.Parameter(torch.zeros(d_out, dtype=torch.float64))
        nn.init.orthogonal_(self.W_in, gain=0.7)
        nn.init.orthogonal_(self.W_out, gain=0.7)
        nn.init.normal_(self.U, std=0.3)
        nn.init.normal_(self.C, std=0.3 / np.sqrt(width))

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def flops_per_step(self) -> int:
        return 2 * self.rank * self.width + 2 * self.width * self.rank + 2 * self.width * self.d_in + self.width

    def total_flops(self, depth: int) -> int:
        return depth * self.flops_per_step() + 2 * self.d_out * self.width + self.d_out

    def effective_matrix(self) -> np.ndarray:
        with torch.no_grad():
            return (self.W_out @ self.W_in).numpy()

    def forward(self, u: torch.Tensor, return_states: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        bsz, depth, _ = u.shape
        h = torch.zeros((bsz, self.width), dtype=u.dtype, device=u.device)
        if return_states:
            hs = [h]
            for t in range(depth):
                h = (h @ self.W_in.T) @ self.W_out.T + u[:, t, :] @ self.U.T + self.b
                hs.append(h)
            return h @ self.C.T + self.d, torch.stack(hs, dim=1)
        for t in range(depth):
            h = (h @ self.W_in.T) @ self.W_out.T + u[:, t, :] @ self.U.T + self.b
        return h @ self.C.T + self.d

"""Arm 5 Tightly Param-Matched (~480k params, <1.5% spread) Variable-Topology 2x2 + TRM Models.

Exact generalization of the Arm 4B 2x2 + TRM factorial from static 9x9 Sudoku to arbitrary
variable-topology attributed graphs `(x: [B, L, F], node_mask: [B, L], edge_onehot: [B, L, L, E],
edge_nonedge: [B, L, L])`:

  ALL 6 models receive 100.0% IDENTICAL input token features `x: [B, L_MAX=96, F_NODE=24]`.
  Zero hidden information, zero strawman:

    1. `G0_S0_Dense_PreLN`: Dense all-to-all Pre-LN looped transformer (NO graph mask, NO stab adapter).
    2. `G1_S0_Graph_PreLN`: Instance-specific graph-masked Pre-LN looped transformer (NO stab adapter).
    3. `G0_S1_Dense_Stab`:  Dense all-to-all `SandwichBlock + ContractiveAdapter (||W_s||_2 <= 0.92)`.
    4. `G1_S1_Graph_Stab`:  Instance-specific graph-masked `SandwichBlock + ContractiveAdapter`.
    5. `TRM_MLP_Base`:      Unstabilized Jolicoeur-Martineau (2025) fixed-slot `L_MAX x L_MAX` MLP-Mixer.
    6. `TRM_MLP_Stab`:      Stabilized TRM-MLP control (`4-RMSNorm Sandwich + ContractiveAdapter <= 0.92`,
                            Arm 4B Sudoku champion — tested here on variable-topology shuffled graphs!).
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from lcgrt_v3.common import ContractiveAdapter, MultiHeadAttn, RMSNorm, SandwichBlock, SwiGLU
from .graph_encoders import E_TYPES, F_NODE, L_MAX


class _PreLNAdditiveBlock(nn.Module):
    def __init__(self, d: int, heads: int, *, edge_types: int = 0, mlp_mult: float = 3.3333) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d)
        self.attn = MultiHeadAttn(d, heads, edge_types=edge_types, out_scale=1.0)
        self.norm2 = RMSNorm(d)
        self.mlp = SwiGLU(d, mult=mlp_mult, out_scale=1.0)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), attn_mask=attn_mask)
        x = x + self.mlp(self.norm2(x))
        return x


class LoopedGraph2x2(nn.Module):
    """Unified variable-topology 2x2 factorial looped reasoner (`graph_mask` x `stab_adapter`)."""

    def __init__(
        self,
        *,
        graph_mask: bool,
        stab_adapter: bool,
        readout_mode: str,  # "cls" or "cand"
        num_classes: int = 3,
        d: int = 160,
        heads: int = 8,
        head_rank: int = 24,
        exec_depth: int = 16,
    ) -> None:
        super().__init__()
        self.graph_mask = graph_mask
        self.stab_adapter = stab_adapter
        self.readout_mode = readout_mode
        self.num_classes = num_classes
        self.d = d
        self.heads = heads

        self.in_proj = nn.Linear(F_NODE, d)
        self.pre_norm = RMSNorm(d)
        self.pre_mlp = SwiGLU(d, mult=1.5)
        self.pre_norm2 = RMSNorm(d)

        edge_types = E_TYPES if graph_mask else 0
        if stab_adapter:
            self.adapter: Optional[ContractiveAdapter] = ContractiveAdapter(
                d, ws_init_scale=0.75, we_init_scale=0.50, init_mode="identity"
            )
            self.adapter.enforce_ws_cap(max_sigma=0.92)
            self.core: nn.Module = SandwichBlock(d, heads, edge_types=edge_types, exec_depth=exec_depth)
        else:
            self.adapter = None
            self.core = _PreLNAdditiveBlock(d, heads, edge_types=edge_types, mlp_mult=3.3333)

        self.out_norm = RMSNorm(d)
        self.head_proj = nn.Linear(d, head_rank, bias=False)
        if readout_mode == "cls":
            self.out_head = nn.Linear(head_rank, num_classes)
        else:
            self.out_head = nn.Linear(head_rank, 1)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def enforce_stability(self, max_sigma: float = 0.92) -> None:
        if self.adapter is not None:
            self.adapter.enforce_ws_cap(max_sigma=max_sigma)

    @torch.no_grad()
    def spectral_audit(self) -> Dict[str, Any]:
        if self.adapter is None:
            return {"has_adapter": False, "ws_sigma1": None, "ws_sv_gt1": None}
        spec = self.adapter.spectral_audit()
        return {
            "has_adapter": True,
            "ws_sigma1": round(float(spec["ws_sigma1"]), 4),
            "ws_sv_gt1": int(spec["ws_sv_gt1"]),
        }

    def _readout(self, s: torch.Tensor, readout_idx: Optional[torch.Tensor]) -> torch.Tensor:
        h = self.head_proj(self.out_norm(s))
        if self.readout_mode == "cls":
            assert readout_idx is not None
            b_idx = torch.arange(s.shape[0], device=s.device)
            return self.out_head(h[b_idx, readout_idx])  # [B, C]
        return self.out_head(h).squeeze(-1)  # [B, L]

    def forward(
        self,
        x: torch.Tensor,
        node_mask: torch.Tensor,
        edge_onehot: Optional[torch.Tensor] = None,
        edge_nonedge: Optional[torch.Tensor] = None,
        readout_idx: Optional[torch.Tensor] = None,
        *,
        K: int = 8,
        collect_depths: Optional[Tuple[int, ...]] = None,
        return_trace: bool = False,
        **kwargs,
    ) -> Dict[str, Any]:
        B, L, _ = x.shape
        e = self.pre_norm(self.in_proj(x))
        e = self.pre_norm2(e + self.pre_mlp(e))
        m_f = node_mask.unsqueeze(-1).to(e.dtype)
        e = e * m_f

        if self.graph_mask:
            assert edge_onehot is not None and edge_nonedge is not None
            core_mask: Optional[torch.Tensor] = self.core.attn.make_edge_bias(
                edge_onehot, edge_nonedge
            )
        else:
            # Dense attention over all valid tokens (mask out only padding keys; keep self-loop valid)
            pad_key = (~node_mask).unsqueeze(1).unsqueeze(2).expand(B, 1, L, L)
            eye = torch.eye(L, dtype=torch.bool, device=x.device).unsqueeze(0).unsqueeze(0)
            core_mask = torch.where(pad_key & (~eye), -1e9, 0.0).to(e.dtype)

        s = torch.zeros_like(e)
        target_depths = set(collect_depths) if collect_depths else set()
        depth_logits: Dict[int, torch.Tensor] = {}
        state_norms: List[float] = []

        for r in range(1, K + 1):
            if self.adapter is not None:
                a = self.adapter(s, e)
                s = self.core(a, attn_mask=core_mask) * m_f
            else:
                s = self.core(s + e, attn_mask=core_mask) * m_f
            if return_trace:
                # Mean L2 norm over valid tokens
                vn = s.detach().float().norm(dim=-1)
                denom = node_mask.float().sum().clamp(min=1.0)
                state_norms.append(float((vn * node_mask.float()).sum().item() / denom.item()))
            if r in target_depths:
                depth_logits[r] = self._readout(s, readout_idx)

        final_logits = depth_logits[K] if K in depth_logits else self._readout(s, readout_idx)
        out: Dict[str, Any] = {"logits": final_logits}
        if collect_depths:
            out["depth_logits"] = depth_logits
        if return_trace:
            out["state_norms"] = state_norms
        return out


class _TRMMLPMixerLayer(nn.Module):
    """Unstabilized Pre-RMSNorm TRM MLP-Mixer layer (`L_MAX x L_MAX` fixed token mixer)."""

    def __init__(self, d: int, n_tokens: int = L_MAX, tok_mult: float = 2.0, ch_mult: float = 2.0) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d)
        h_tok = max(n_tokens, int(round(n_tokens * tok_mult)))
        self.tok_w1 = nn.Linear(n_tokens, h_tok, bias=False)
        self.tok_w2 = nn.Linear(h_tok, n_tokens, bias=False)
        self.norm2 = RMSNorm(d)
        self.ch_mlp = SwiGLU(d, mult=ch_mult, out_scale=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = self.norm1(x).transpose(1, 2)
        t = self.tok_w2(F.silu(self.tok_w1(t))).transpose(1, 2)
        x = x + t
        x = x + self.ch_mlp(self.norm2(x))
        return x


class _SandwichTRMMLPMixerLayer(nn.Module):
    """4-RMSNorm Sandwich MLP-Mixer layer (Arm 4B stabilized TRM block)."""

    def __init__(
        self, d: int, n_tokens: int = L_MAX, tok_mult: float = 2.0, ch_mult: float = 1.75, exec_depth: int = 16
    ) -> None:
        super().__init__()
        out_scale = 1.0 / math.sqrt(max(2.0, 2.0 * exec_depth))
        self.norm1 = RMSNorm(d)
        h_tok = max(n_tokens, int(round(n_tokens * tok_mult)))
        self.tok_w1 = nn.Linear(n_tokens, h_tok, bias=False)
        self.tok_w2 = nn.Linear(h_tok, n_tokens, bias=False)
        with torch.no_grad():
            self.tok_w2.weight.mul_(out_scale)
        self.norm2 = RMSNorm(d)
        self.norm3 = RMSNorm(d)
        self.ch_mlp = SwiGLU(d, mult=ch_mult, out_scale=out_scale)
        self.norm4 = RMSNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = self.norm1(x).transpose(1, 2)
        t = self.tok_w2(F.silu(self.tok_w1(t))).transpose(1, 2)
        x = self.norm2(x + t)
        x = self.norm4(x + self.ch_mlp(self.norm3(x)))
        return x


class TRMGraphReasoner(nn.Module):
    """Fixed-slot dual-latent `(y, z)` TRM-MLP (`stabilized=False` Base vs `stabilized=True` Arm 4B Stab)."""

    def __init__(
        self,
        *,
        stabilized: bool,
        readout_mode: str,
        num_classes: int = 3,
        d: int = 152,
        n_layers: int = 2,
        n_latent: int = 4,
        exec_depth: int = 16,
    ) -> None:
        super().__init__()
        self.stabilized = stabilized
        self.readout_mode = readout_mode
        self.num_classes = num_classes
        self.d = d
        self.n_latent = n_latent

        self.in_proj = nn.Linear(F_NODE, d)
        self.pos_emb = nn.Parameter(torch.randn(1, L_MAX, d) * 0.02)
        self.x_norm = RMSNorm(d) if stabilized else nn.Identity()
        self.y_init = nn.Parameter(torch.zeros(1, L_MAX, d))
        self.z_init = nn.Parameter(torch.zeros(1, L_MAX, d))

        if stabilized:
            self.adapter_z: Optional[ContractiveAdapter] = ContractiveAdapter(
                d, ws_init_scale=0.75, we_init_scale=0.50, init_mode="identity"
            )
            self.adapter_y: Optional[ContractiveAdapter] = ContractiveAdapter(
                d, ws_init_scale=0.75, we_init_scale=0.50, init_mode="identity"
            )
            self.adapter_z.enforce_ws_cap(max_sigma=0.92)
            self.adapter_y.enforce_ws_cap(max_sigma=0.92)
            self.layers = nn.ModuleList(
                _SandwichTRMMLPMixerLayer(d, n_tokens=L_MAX, tok_mult=2.0, ch_mult=1.87, exec_depth=exec_depth)
                for _ in range(n_layers)
            )
        else:
            self.adapter_z = None
            self.adapter_y = None
            self.layers = nn.ModuleList(
                _TRMMLPMixerLayer(d, n_tokens=L_MAX, tok_mult=2.0, ch_mult=2.55)
                for _ in range(n_layers)
            )

        self.out_norm = RMSNorm(d)
        self.head_proj = nn.Linear(d, 24, bias=False)
        self.out_head = nn.Linear(24, num_classes if readout_mode == "cls" else 1)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def enforce_stability(self, max_sigma: float = 0.92) -> None:
        if self.adapter_z is not None:
            self.adapter_z.enforce_ws_cap(max_sigma=max_sigma)
        if self.adapter_y is not None:
            self.adapter_y.enforce_ws_cap(max_sigma=max_sigma)

    @torch.no_grad()
    def spectral_audit(self) -> Dict[str, Any]:
        if self.adapter_z is None or self.adapter_y is None:
            return {"has_adapter": False, "ws_sigma1": None, "ws_sv_gt1": None}
        sz = self.adapter_z.spectral_audit()
        sy = self.adapter_y.spectral_audit()
        return {
            "has_adapter": True,
            "ws_sigma1": round(max(float(sz["ws_sigma1"]), float(sy["ws_sigma1"])), 4),
            "ws_sv_gt1": int(sz["ws_sv_gt1"]) + int(sy["ws_sv_gt1"]),
        }

    def _f_net(self, h: torch.Tensor) -> torch.Tensor:
        for lyr in self.layers:
            h = lyr(h)
        return h

    def _readout(self, y: torch.Tensor, readout_idx: Optional[torch.Tensor]) -> torch.Tensor:
        h = self.head_proj(self.out_norm(y))
        if self.readout_mode == "cls":
            assert readout_idx is not None
            b_idx = torch.arange(y.shape[0], device=y.device)
            return self.out_head(h[b_idx, readout_idx])
        return self.out_head(h).squeeze(-1)

    def forward(
        self,
        x: torch.Tensor,
        node_mask: torch.Tensor,
        edge_onehot: Optional[torch.Tensor] = None,
        edge_nonedge: Optional[torch.Tensor] = None,
        readout_idx: Optional[torch.Tensor] = None,
        *,
        T_cycles: int = 2,
        collect_cycles: Optional[Tuple[int, ...]] = None,
        return_trace: bool = False,
        **kwargs,
    ) -> Dict[str, Any]:
        B = x.shape[0]
        m_f = node_mask.unsqueeze(-1).to(x.dtype)
        xe = self.x_norm((self.in_proj(x) + self.pos_emb) * m_f) * m_f
        y = self.y_init.expand(B, -1, -1).clone()
        z = self.z_init.expand(B, -1, -1).clone()

        target_cycles = set(collect_cycles) if collect_cycles else set()
        cycle_logits: Dict[int, torch.Tensor] = {}
        state_norms: List[float] = []

        for cyc in range(1, T_cycles + 1):
            for _ in range(self.n_latent):
                if self.adapter_z is not None:
                    z = self._f_net(self.adapter_z(z, xe + y)) * m_f
                else:
                    z = self._f_net(xe + y + z) * m_f
            if self.adapter_y is not None:
                y = self._f_net(self.adapter_y(y, z)) * m_f
            else:
                y = self._f_net(y + z) * m_f

            if return_trace:
                vn = y.detach().float().norm(dim=-1)
                denom = node_mask.float().sum().clamp(min=1.0)
                state_norms.append(float((vn * node_mask.float()).sum().item() / denom.item()))
            if cyc in target_cycles:
                cycle_logits[cyc] = self._readout(y, readout_idx)

        final_logits = cycle_logits[T_cycles] if T_cycles in cycle_logits else self._readout(y, readout_idx)
        out: Dict[str, Any] = {"logits": final_logits}
        if collect_cycles:
            out["cycle_logits"] = cycle_logits
        if return_trace:
            out["state_norms"] = state_norms
        return out


def build_arm5_models(
    *, readout_mode: str, num_classes: int = 3
) -> List[Tuple[str, Callable[[], nn.Module], str]]:
    """Return all 6 tightly param-matched (~480k params, <1.5% spread) Arm 5 model factories."""
    return [
        (
            "G0_S0_Dense_PreLN",
            lambda: LoopedGraph2x2(
                graph_mask=False, stab_adapter=False, readout_mode=readout_mode, num_classes=num_classes, d=160, heads=8
            ),
            "loop2x2",
        ),
        (
            "G1_S0_Graph_PreLN",
            lambda: LoopedGraph2x2(
                graph_mask=True, stab_adapter=False, readout_mode=readout_mode, num_classes=num_classes, d=160, heads=8
            ),
            "loop2x2",
        ),
        (
            "G0_S1_Dense_Stab",
            lambda: LoopedGraph2x2(
                graph_mask=False, stab_adapter=True, readout_mode=readout_mode, num_classes=num_classes, d=160, heads=8
            ),
            "loop2x2",
        ),
        (
            "G1_S1_Graph_Stab",
            lambda: LoopedGraph2x2(
                graph_mask=True, stab_adapter=True, readout_mode=readout_mode, num_classes=num_classes, d=160, heads=8
            ),
            "loop2x2",
        ),
        (
            "TRM_MLP_Base",
            lambda: TRMGraphReasoner(
                stabilized=False, readout_mode=readout_mode, num_classes=num_classes, d=152, n_layers=2, n_latent=4
            ),
            "trm",
        ),
        (
            "TRM_MLP_Stab",
            lambda: TRMGraphReasoner(
                stabilized=True, readout_mode=readout_mode, num_classes=num_classes, d=152, n_layers=2, n_latent=4
            ),
            "trm",
        ),
    ]

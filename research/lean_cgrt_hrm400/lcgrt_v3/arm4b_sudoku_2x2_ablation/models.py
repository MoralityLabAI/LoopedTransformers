"""Arm 4B Tightly Param-Matched (~945k params) Pure Raw-Clue Models for the 2x2 + Stabilized TRM Ablation.

All 6 models take STRICTLY raw 81-cell Sudoku clues (`clues in {0..9}^81`) — ZERO extra
constraint features, ZERO carry state, ZERO search:

  2x2 Factorial (`LoopedSudoku2x2`, identical embeddings, prelude, head_rank=24 readout & CE loss):
    1. `G0_S0` (`peer_graph=False, stab_adapter=False`): Dense all-to-all Pre-LN additive loop `s <- Core(s + e)`.
    2. `G1_S0` (`peer_graph=True,  stab_adapter=False`): Lean-4 4-edge peer-graph Pre-LN additive loop.
    3. `G0_S1` (`peer_graph=False, stab_adapter=True`):  Dense all-to-all `SandwichBlock + ContractiveAdapter (||W_s||_2 <= 0.92)`.
    4. `G1_S1` (`peer_graph=True,  stab_adapter=True`):  Lean-4 4-edge peer-graph `SandwichBlock + ContractiveAdapter` (`LCGRT-Raw`).

  TRM Controls (identical raw 81-cell input, dual-latent `(y, z)` MLP-Mixer recursion, `T=4, n_latent=4`):
    5. `TRM-MLP-Base`: Authentic unstabilized Jolicoeur-Martineau (2025) `TRMMLPReasoner`.
    6. `TRM-MLP-Stab`: Stabilized TRM control — 4-RMSNorm Sandwich MLP-Mixer + identity-centered
                       `ContractiveAdapter (||W_s||_2 <= 0.92)` on BOTH `z` and `y` updates +
                       RMS-normalized clue anchor `x`, eliminating norm blowup while keeping zero peer graph.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from lcgrt_v3.common import ContractiveAdapter, MultiHeadAttn, RMSNorm, SandwichBlock, SwiGLU
from lcgrt_v3.arm4_sudoku_cgrt_vs_trm.models import TRMMLPReasoner
from lcgrt_v3.arm4_sudoku_cgrt_vs_trm.sudoku_engine import NUM_EDGE_TYPES, build_sudoku_edge_multihot


class _PreLNAdditiveBlock(nn.Module):
    """Unstabilized Pre-RMSNorm residual block (NO post-sublayer RMSNorm, NO Takase shrink).

    Parameter-matched to `SandwichBlock + ContractiveAdapter` via slightly wider SwiGLU (`mlp_mult`).
    """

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


class LoopedSudoku2x2(nn.Module):
    """Unified 2x2 factorial looped Sudoku reasoner (`peer_graph in {False, True}` x `stab_adapter in {False, True}`).

    Guarantees strict isolation of the two factors:
      - Identical raw-clue input encoding (`tok_emb + row_emb + col_emb + box_emb` + prelude SwiGLU).
      - Identical `head_rank = 24` bottleneck digit readout.
      - Identical parameter count (~945k params, <0.6% spread across all 4 cells).
      - `peer_graph=True` restricts attention to the 21-cell Sudoku peer neighborhood (`SELF, ROW, COL, BOX`)
        with learned per-head edge biases; `peer_graph=False` uses dense all-to-all 81x81 attention.
      - `stab_adapter=True` uses 4-RMSNorm `SandwichBlock` + identity-centered `ContractiveAdapter`
        (`||W_s||_2 <= 0.92`, `SVs > 1 = 0`); `stab_adapter=False` uses standard additive Pre-LN `s <- Core(s + e)`.
    """

    def __init__(
        self,
        *,
        peer_graph: bool,
        stab_adapter: bool,
        d: int = 224,
        heads: int = 8,
        head_rank: int = 24,
        exec_depth: int = 16,
    ) -> None:
        super().__init__()
        self.peer_graph = peer_graph
        self.stab_adapter = stab_adapter
        self.d = d
        self.heads = heads
        self.head_rank = head_rank

        if peer_graph:
            oh_np, nonedge_np = build_sudoku_edge_multihot()
            self.register_buffer("edge_onehot", torch.from_numpy(oh_np).unsqueeze(0))
            self.register_buffer("edge_nonedge", torch.from_numpy(nonedge_np).unsqueeze(0))
        else:
            self.edge_onehot = None
            self.edge_nonedge = None

        self.tok_emb = nn.Embedding(10, d)
        self.row_emb = nn.Embedding(9, d)
        self.col_emb = nn.Embedding(9, d)
        self.box_emb = nn.Embedding(9, d)
        nn.init.normal_(self.tok_emb.weight, std=0.2)
        nn.init.normal_(self.row_emb.weight, std=0.04)
        nn.init.normal_(self.col_emb.weight, std=0.04)
        nn.init.normal_(self.box_emb.weight, std=0.04)
        self.register_buffer("cell_row_idx", torch.tensor([i // 9 for i in range(81)], dtype=torch.long))
        self.register_buffer("cell_col_idx", torch.tensor([i % 9 for i in range(81)], dtype=torch.long))
        self.register_buffer("cell_box_idx", torch.tensor([(i // 27) * 3 + (i % 9) // 3 for i in range(81)], dtype=torch.long))

        self.pre_norm = RMSNorm(d)
        self.pre_mlp = SwiGLU(d, mult=1.5)
        self.pre_norm2 = RMSNorm(d)

        edge_types = NUM_EDGE_TYPES if peer_graph else 0
        if stab_adapter:
            self.adapter: Optional[ContractiveAdapter] = ContractiveAdapter(
                d, ws_init_scale=0.75, we_init_scale=0.50, init_mode="identity"
            )
            self.adapter.enforce_ws_cap(max_sigma=0.92)
            self.core: nn.Module = SandwichBlock(d, heads, edge_types=edge_types, exec_depth=exec_depth)
        else:
            self.adapter = None
            # Match `ContractiveAdapter` (+100,352 params) via SwiGLU width (`mult=3.3333`)
            self.core = _PreLNAdditiveBlock(d, heads, edge_types=edge_types, mlp_mult=3.3333)

        self.out_norm = RMSNorm(d)
        self.head_proj = nn.Linear(d, head_rank, bias=False)
        self.digit_head = nn.Linear(head_rank, 9)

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

    def _readout(self, s: torch.Tensor) -> torch.Tensor:
        return self.digit_head(self.head_proj(self.out_norm(s)))

    def forward(
        self,
        clues: torch.Tensor,  # [B, 81] long in 0..9
        *,
        K: int = 16,
        collect_depths: Optional[Tuple[int, ...]] = None,
        return_trace: bool = False,
        **kwargs,
    ) -> Dict[str, Any]:
        B = clues.shape[0]
        e = (
            self.tok_emb(clues.long())
            + self.row_emb(self.cell_row_idx).unsqueeze(0)
            + self.col_emb(self.cell_col_idx).unsqueeze(0)
            + self.box_emb(self.cell_box_idx).unsqueeze(0)
        )
        e = self.pre_norm(e)
        e = self.pre_norm2(e + self.pre_mlp(e))

        if self.peer_graph:
            assert self.edge_onehot is not None and self.edge_nonedge is not None
            core_mask: Optional[torch.Tensor] = self.core.attn.make_edge_bias(
                self.edge_onehot, self.edge_nonedge
            ).expand(B, -1, -1, -1)
        else:
            core_mask = None

        s = torch.zeros_like(e)
        target_depths = set(collect_depths) if collect_depths else set()
        depth_logits: Dict[int, torch.Tensor] = {}
        state_norms: List[float] = []

        for r in range(1, K + 1):
            if self.adapter is not None:
                a = self.adapter(s, e)
                s = self.core(a, attn_mask=core_mask)
            else:
                s = self.core(s + e, attn_mask=core_mask)
            if return_trace:
                state_norms.append(float(s.detach().float().norm(dim=-1).mean().item()))
            if r in target_depths:
                depth_logits[r] = self._readout(s)

        final_logits = depth_logits[K] if K in depth_logits else self._readout(s)
        out: Dict[str, Any] = {"digit_logits": final_logits}
        if collect_depths:
            out["depth_logits"] = depth_logits
        if return_trace:
            out["state_norms"] = state_norms
        return out


class _SandwichTRMMLPMixerLayer(nn.Module):
    """4-RMSNorm Sandwich MLP-Mixer block (exact same ellipsoid stabilization as `SandwichBlock`)."""

    def __init__(
        self,
        d: int,
        n_tokens: int = 81,
        tok_mult: float = 2.5,
        ch_mult: float = 2.0,
        exec_depth: int = 16,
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


class TRMMLPStabilizedReasoner(nn.Module):
    """Stabilized TRM-MLP Control (`TRM-MLP-Stab`, ~940k params, ZERO peer graph!).

    Preserves the exact authentic MLP-Mixer dual-latent `(y, z)` recursion of `TRM-MLP-Base`,
    while adding the exact same LSA recurrence-stability primitives as `G0_S1` / `G1_S1`:
      1. 4-RMSNorm Sandwich MLP-Mixer layers with Takase depth scaling -> bounded ellipsoid `||h||`.
      2. RMS-normalized clue anchor `x = x_norm(tok_emb(clues) + pos_emb)` so `||x|| == ||y|| == ||z||`.
      3. Identity-centered `ContractiveAdapter` (`||W_s||_2 <= 0.92`, `SVs > 1 = 0`) on BOTH:
           - latent update: `z <- f_net(adapter_z(z, x + y))`
           - answer update: `y <- f_net(adapter_y(y, z))`
         eliminating exponential norm explosion across arbitrary outer cycles `T = 1..24+`.
    """

    def __init__(self, d: int = 232, n_layers: int = 2, n_latent: int = 4, exec_depth: int = 16) -> None:
        super().__init__()
        self.d = d
        self.n_latent = n_latent
        self.tok_emb = nn.Embedding(10, d)
        self.pos_emb = nn.Parameter(torch.randn(1, 81, d) * 0.02)
        self.x_norm = RMSNorm(d)
        self.y_init = nn.Parameter(torch.zeros(1, 81, d))
        self.z_init = nn.Parameter(torch.zeros(1, 81, d))

        self.adapter_z = ContractiveAdapter(d, ws_init_scale=0.75, we_init_scale=0.50, init_mode="identity")
        self.adapter_y = ContractiveAdapter(d, ws_init_scale=0.75, we_init_scale=0.50, init_mode="identity")
        self.adapter_z.enforce_ws_cap(max_sigma=0.92)
        self.adapter_y.enforce_ws_cap(max_sigma=0.92)

        self.layers = nn.ModuleList(
            _SandwichTRMMLPMixerLayer(d, n_tokens=81, tok_mult=2.5, ch_mult=1.85, exec_depth=exec_depth)
            for _ in range(n_layers)
        )
        self.out_norm = RMSNorm(d)
        self.digit_head = nn.Linear(d, 9)
        self.halt_head = nn.Linear(d, 1)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def enforce_stability(self, max_sigma: float = 0.92) -> None:
        self.adapter_z.enforce_ws_cap(max_sigma=max_sigma)
        self.adapter_y.enforce_ws_cap(max_sigma=max_sigma)

    @torch.no_grad()
    def spectral_audit(self) -> Dict[str, Any]:
        sz = self.adapter_z.spectral_audit()
        sy = self.adapter_y.spectral_audit()
        return {
            "has_adapter": True,
            "ws_sigma1": round(max(float(sz["ws_sigma1"]), float(sy["ws_sigma1"])), 4),
            "ws_sv_gt1": int(sz["ws_sv_gt1"]) + int(sy["ws_sv_gt1"]),
        }

    def _f_net(self, h: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            h = layer(h)
        return h

    def forward(
        self,
        clues: torch.Tensor,
        *,
        T_cycles: int = 4,
        n_latent: Optional[int] = None,
        detach_between_cycles: bool = False,
        return_all_cycles: bool = False,
        return_trace: bool = False,
        **kwargs,
    ) -> Dict[str, Any]:
        B = clues.shape[0]
        nl = n_latent if n_latent is not None else self.n_latent
        x = self.x_norm(self.tok_emb(clues.long()) + self.pos_emb)
        y = self.y_init.expand(B, -1, -1).clone()
        z = self.z_init.expand(B, -1, -1).clone()

        cycle_logits: List[torch.Tensor] = []
        cycle_halts: List[torch.Tensor] = []
        state_norms: List[float] = []

        for cyc in range(T_cycles):
            if detach_between_cycles and cyc > 0:
                y = y.detach()
                z = z.detach()
            for _ in range(nl):
                z = self._f_net(self.adapter_z(z, x + y))
            y = self._f_net(self.adapter_y(y, z))
            yn = self.out_norm(y)
            lg = self.digit_head(yn)
            hl = self.halt_head(yn.mean(dim=1)).squeeze(-1)
            cycle_logits.append(lg)
            cycle_halts.append(hl)
            if return_trace:
                state_norms.append(float(y.detach().float().norm(dim=-1).mean().item()))

        out: Dict[str, Any] = {
            "digit_logits": cycle_logits[-1],
            "halt_logit": cycle_halts[-1],
        }
        if return_all_cycles:
            out["cycle_logits"] = cycle_logits
            out["cycle_halts"] = cycle_halts
        if return_trace:
            out["state_norms"] = state_norms
        return out


def build_arm4b_models() -> List[Tuple[str, Any, str]]:
    """Return `(name, factory, family_kind)` where `family_kind` in `{'loop2x2', 'trm'}`."""
    return [
        ("G0_S0_Dense_PreLN", lambda: LoopedSudoku2x2(peer_graph=False, stab_adapter=False), "loop2x2"),
        ("G1_S0_Peer_PreLN", lambda: LoopedSudoku2x2(peer_graph=True, stab_adapter=False), "loop2x2"),
        ("G0_S1_Dense_Stab", lambda: LoopedSudoku2x2(peer_graph=False, stab_adapter=True), "loop2x2"),
        ("G1_S1_Peer_Stab", lambda: LoopedSudoku2x2(peer_graph=True, stab_adapter=True), "loop2x2"),
        ("TRM_MLP_Base", lambda: TRMMLPReasoner(), "trm"),
        ("TRM_MLP_Stab", lambda: TRMMLPStabilizedReasoner(), "trm"),
    ]

"""Param-Matched 9x9 Sudoku Recursive Reasoners: Authentic TRM vs Lean-4-Grounded CGRT (~820k params).

Four tightly param-matched architectures:
  1. `TRMMLPReasoner` (`TRM-MLP`, Jolicoeur-Martineau 2025 Sudoku-Extreme architecture):
       Shared 2-layer MLP-Mixer over 81 cells + dual-latent `(y, z)` recursion:
         inner `n` steps: `z <- f_net(x + y + z)`
         answer update:   `y <- f_net(y + z)`
       repeated over `T` outer deep-supervision cycles with ACT halting head.
  2. `TRMAttnReasoner` (`TRM-Attn`):
       Exact same dual-latent `(y, z)` TRM recursion with a shared 2-layer Transformer core.
  3. `LCGRTSudokuReasoner(use_lean_domain=False, use_carry=False)` (`LCGRT-Raw`):
       Strict apples-to-apples raw-grid input (`0..9` clues only, NO propagation features!)
       with Lean-4-derived 4-edge-type constraint graph (`SELF`, `ROW`, `COL`, `BOX` from
       `SudokuLean.noPeerConflict_iff_units`), 4-RMSNorm `SandwichBlock`, identity-centered
       `ContractiveAdapter` (`||W_s||_2 <= 0.92`, `SVs > 1 = 0`), pre-adapter radial dial,
       and exact `head_rank=24` low-rank dark-fiber bottleneck.
  4. `LCGRTSudokuReasoner(use_lean_domain=True, use_carry=True)` (`LCGRT-LeanCGRT`):
       Adds exact Lean-4 `¬ DigitBlocked` 9-bit candidate-domain features + `PerNodeOrthogonalCarry`
       (`d_carry=32`, exact unitary `Q` with `sigma_i == 1.0`) injected into prelude `e` so
       refuted `(cell, digit)` guesses are remembered across recursive backtracking branches.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from lcgrt_v3.common import ContractiveAdapter, RMSNorm, SandwichBlock, SwiGLU
from lcgrt_v3.gleaned_kit import PerNodeOrthogonalCarry
from .sudoku_engine import NUM_EDGE_TYPES, build_sudoku_edge_multihot


class _TRMMLPMixerLayer(nn.Module):
    """Single MLP-Mixer block over `[B, 81, D]` (token-mixing over 81 cells + channel SwiGLU)."""

    def __init__(self, d: int, n_tokens: int = 81, tok_mult: float = 2.0, ch_mult: float = 2.0) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d)
        h_tok = max(n_tokens, int(round(n_tokens * tok_mult)))
        self.tok_w1 = nn.Linear(n_tokens, h_tok, bias=False)
        self.tok_w2 = nn.Linear(h_tok, n_tokens, bias=False)
        self.norm2 = RMSNorm(d)
        self.ch_mlp = SwiGLU(d, mult=ch_mult)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Token mixing across 81 cells
        t = self.norm1(x).transpose(1, 2)  # [B, D, 81]
        t = self.tok_w2(F.silu(self.tok_w1(t))).transpose(1, 2)
        x = x + t
        # Channel mixing
        x = x + self.ch_mlp(self.norm2(x))
        return x


class TRMMLPReasoner(nn.Module):
    """Authentic Tiny Recursive Model (TRM-MLP, Jolicoeur-Martineau 2025) for 9x9 Sudoku.

    Maintains `(y_ans, z_lat)`:
      - `n_latent` steps: `z <- f_net(x + y + z)`
      - 1 answer update:  `y <- f_net(y + z)`
    Repeated across `T_cycles` outer deep-supervision cycles (detaching `(y, z)` between outer cycles
    during training when `detach_cycles=True`, matching the TRM algorithm exactly).
    """

    def __init__(self, d: int = 240, n_layers: int = 2, n_latent: int = 4) -> None:
        super().__init__()
        self.d = d
        self.n_latent = n_latent
        self.tok_emb = nn.Embedding(10, d)
        self.pos_emb = nn.Parameter(torch.randn(1, 81, d) * 0.02)
        self.y_init = nn.Parameter(torch.zeros(1, 81, d))
        self.z_init = nn.Parameter(torch.zeros(1, 81, d))
        self.layers = nn.ModuleList(
            _TRMMLPMixerLayer(d, n_tokens=81, tok_mult=2.5, ch_mult=2.3333) for _ in range(n_layers)
        )
        self.out_norm = RMSNorm(d)
        self.digit_head = nn.Linear(d, 9)
        self.halt_head = nn.Linear(d, 1)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _f_net(self, h: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            h = layer(h)
        return h

    def forward(
        self,
        clues: torch.Tensor,          # [B, 81] long in 0..9
        *,
        T_cycles: int = 3,
        n_latent: Optional[int] = None,
        detach_between_cycles: bool = False,
        ptrm_noise_std: float = 0.0,
        return_all_cycles: bool = False,
        return_trace: bool = False,
        **kwargs,
    ) -> Dict[str, Any]:
        B = clues.shape[0]
        nl = n_latent if n_latent is not None else self.n_latent
        x = self.tok_emb(clues.long()) + self.pos_emb
        y = self.y_init.expand(B, -1, -1).clone()
        z = self.z_init.expand(B, -1, -1).clone()

        cycle_logits: List[torch.Tensor] = []
        cycle_halts: List[torch.Tensor] = []
        state_norms: List[float] = []

        for cyc in range(T_cycles):
            if detach_between_cycles and cyc > 0:
                y = y.detach()
                z = z.detach()
            if ptrm_noise_std > 0.0:
                z = z + torch.randn_like(z) * ptrm_noise_std
            for _ in range(nl):
                z = self._f_net(x + y + z)
            y = self._f_net(y + z)
            yn = self.out_norm(y)
            lg = self.digit_head(yn)
            hl = self.halt_head(yn.mean(dim=1)).squeeze(-1)
            cycle_logits.append(lg)
            cycle_halts.append(hl)
            if return_trace:
                state_norms.append(float(y.detach().norm(dim=-1).mean().item()))

        out: Dict[str, Any] = {
            "digit_logits": cycle_logits[-1],
            "halt_logit": cycle_halts[-1],
            "y_state": y,
            "z_state": z,
        }
        if return_all_cycles:
            out["cycle_logits"] = cycle_logits
            out["cycle_halts"] = cycle_halts
        if return_trace:
            out["state_norms"] = state_norms
        return out


class _TRMTransformerLayer(nn.Module):
    """Standard Pre-RMSNorm Transformer layer for `TRM-Attn`."""

    def __init__(self, d: int, heads: int = 6, mlp_mult: float = 2.667) -> None:
        super().__init__()
        self.h = heads
        self.hd = d // heads
        self.norm1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.norm2 = RMSNorm(d)
        self.mlp = SwiGLU(d, mult=mlp_mult)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).view(B, N, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D)
        x = x + self.o(y)
        x = x + self.mlp(self.norm2(x))
        return x


class TRMAttnReasoner(nn.Module):
    """Authentic 2-layer Transformer TRM (`TRM-Attn`) with exact `(y, z)` dual-latent recursion."""

    def __init__(self, d: int = 192, heads: int = 6, n_layers: int = 2, n_latent: int = 4) -> None:
        super().__init__()
        self.d = d
        self.n_latent = n_latent
        self.tok_emb = nn.Embedding(10, d)
        self.pos_emb = nn.Parameter(torch.randn(1, 81, d) * 0.02)
        self.y_init = nn.Parameter(torch.zeros(1, 81, d))
        self.z_init = nn.Parameter(torch.zeros(1, 81, d))
        self.layers = nn.ModuleList(
            _TRMTransformerLayer(d, heads=heads, mlp_mult=2.667) for _ in range(n_layers)
        )
        self.out_norm = RMSNorm(d)
        self.digit_head = nn.Linear(d, 9)
        self.halt_head = nn.Linear(d, 1)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _f_net(self, h: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            h = layer(h)
        return h

    def forward(
        self,
        clues: torch.Tensor,
        *,
        T_cycles: int = 3,
        n_latent: Optional[int] = None,
        detach_between_cycles: bool = False,
        ptrm_noise_std: float = 0.0,
        return_all_cycles: bool = False,
        return_trace: bool = False,
        **kwargs,
    ) -> Dict[str, Any]:
        B = clues.shape[0]
        nl = n_latent if n_latent is not None else self.n_latent
        x = self.tok_emb(clues.long()) + self.pos_emb
        y = self.y_init.expand(B, -1, -1).clone()
        z = self.z_init.expand(B, -1, -1).clone()

        cycle_logits: List[torch.Tensor] = []
        cycle_halts: List[torch.Tensor] = []
        state_norms: List[float] = []

        for cyc in range(T_cycles):
            if detach_between_cycles and cyc > 0:
                y = y.detach()
                z = z.detach()
            if ptrm_noise_std > 0.0:
                z = z + torch.randn_like(z) * ptrm_noise_std
            for _ in range(nl):
                z = self._f_net(x + y + z)
            y = self._f_net(y + z)
            yn = self.out_norm(y)
            lg = self.digit_head(yn)
            hl = self.halt_head(yn.mean(dim=1)).squeeze(-1)
            cycle_logits.append(lg)
            cycle_halts.append(hl)
            if return_trace:
                state_norms.append(float(y.detach().norm(dim=-1).mean().item()))

        out: Dict[str, Any] = {
            "digit_logits": cycle_logits[-1],
            "halt_logit": cycle_halts[-1],
            "y_state": y,
            "z_state": z,
        }
        if return_all_cycles:
            out["cycle_logits"] = cycle_logits
            out["cycle_halts"] = cycle_halts
        if return_trace:
            out["state_norms"] = state_norms
        return out


class LCGRTSudokuReasoner(nn.Module):
    """Lean-4-Grounded LSA Contractive Looped Constraint-Graph Reasoner (`LCGRT-Sudoku`).

    Architectural link to `SudokuLean/Sudoku.lean`:
      - `edge_onehot [81, 81, 4]` implements `SudokuLean.noPeerConflict_iff_units` directly:
        attention is restricted strictly to the peer graph with distinct learned per-head biases
        for `(SELF, SAME_ROW, SAME_COL, SAME_BOX)`.
      - Identity-centered `ContractiveAdapter` (`W_s = 0.75 I`, `W_e = 0.50 I`, `||W_s||_2 <= 0.92`,
        `SVs > 1 = 0`) + 4-RMSNorm `SandwichBlock` core -> bounded norms across arbitrary loop depth!
      - Exact `head_rank = 24` bottleneck readout (`im(P_head)` vs `(D-24)`D dark fiber `ker(P_head)`).
      - Optional `use_lean_domain=True` adds exact `¬ DigitBlocked` 9-bit domain features from
        the Lean 4 model; optional `use_carry=True` adds `PerNodeOrthogonalCarry` (`d_carry=32`,
        exact unitary `Q`) injected into prelude `e` for contradiction-memory backtracking!
    """

    def __init__(
        self,
        d: int = 224,
        heads: int = 8,
        head_rank: int = 24,
        exec_depth: int = 16,
        *,
        use_lean_domain: bool = False,
        use_carry: bool = False,
        d_carry: int = 32,
    ) -> None:
        super().__init__()
        self.d = d
        self.heads = heads
        self.head_rank = head_rank
        self.use_lean_domain = use_lean_domain
        self.use_carry = use_carry
        self.d_carry = d_carry

        oh_np, nonedge_np = build_sudoku_edge_multihot()
        self.register_buffer("edge_onehot", torch.from_numpy(oh_np).unsqueeze(0))   # [1, 81, 81, 4]
        self.register_buffer("edge_nonedge", torch.from_numpy(nonedge_np).unsqueeze(0))  # [1, 81, 81]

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

        if use_lean_domain:
            # 9-bit legal domain mask + 1 normalized domain count + 1 is_empty flag = 11 dims
            self.dom_proj = nn.Linear(11, d, bias=False)
        else:
            self.dom_proj = None

        self.pre_norm = RMSNorm(d)
        self.pre_mlp = SwiGLU(d, mult=1.5)
        self.pre_norm2 = RMSNorm(d)

        self.adapter = ContractiveAdapter(
            d, ws_init_scale=0.75, we_init_scale=0.50, init_mode="identity"
        )
        self.adapter.enforce_ws_cap(max_sigma=0.92)
        self.core = SandwichBlock(d, heads, edge_types=NUM_EDGE_TYPES, exec_depth=exec_depth)

        # Exact low-rank readout bottleneck (`head_rank=24` visible vs `D-24` dark fiber)
        self.out_norm = RMSNorm(d)
        self.head_proj = nn.Linear(d, head_rank, bias=False)
        self.digit_head = nn.Linear(head_rank, 9)
        self.lyap_head = nn.Linear(head_rank * 2, 1)
        self.bot_head = nn.Linear(head_rank * 2, 1)

        if use_carry:
            self.carry = PerNodeOrthogonalCarry(
                d_model=d, d_carry=d_carry, n_outcomes=4, n_node_events=4, normalize_state=False
            )
            self.carry_to_e = nn.Linear(d_carry, d, bias=False)
            nn.init.normal_(self.carry_to_e.weight, std=0.05)
        else:
            self.carry = None
            self.carry_to_e = None

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def eff_head_weight(self) -> torch.Tensor:
        return self.head_proj.weight.detach() * self.out_norm.weight.detach()[None, :]

    def shared_core_params(self) -> List[nn.Parameter]:
        return list(self.adapter.parameters()) + list(self.core.parameters())

    def init_carry(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> Optional[torch.Tensor]:
        if self.carry is None:
            return None
        return self.carry.init_state(batch_size, 81, device=device, dtype=dtype)

    def update_carry(
        self,
        m_prev: torch.Tensor,
        h_nodes: torch.Tensor,
        outcome_id: torch.Tensor,
        node_event: torch.Tensor,
        *,
        gamma_cap: float = 0.35,
    ) -> torch.Tensor:
        assert self.carry is not None
        return self.carry(m_prev, h_nodes, outcome_id, node_event, gamma_cap=gamma_cap)

    def _readout(self, s: torch.Tensor) -> Dict[str, torch.Tensor]:
        z = self.head_proj(self.out_norm(s))  # [B, 81, r]
        digit_logits = self.digit_head(z)     # [B, 81, 9]
        z_mean = z.mean(dim=1)
        z_max = z.max(dim=1).values
        g_feat = torch.cat([z_mean, z_max], dim=-1)
        v_pred = F.softplus(self.lyap_head(g_feat).squeeze(-1))
        bot_logit = self.bot_head(g_feat).squeeze(-1)
        return {"digit_logits": digit_logits, "v_pred": v_pred, "bot_logit": bot_logit}

    def forward(
        self,
        clues: torch.Tensor,                          # [B, 81] long in 0..9
        *,
        domain_mask: Optional[torch.Tensor] = None,   # [B, 81, 9] float (optional Lean domain)
        carry_state: Optional[torch.Tensor] = None,   # [B, 81, d_carry]
        K: int = 12,
        radial_scale: float = 1.0,
        patch_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        patch_step: Optional[int] = None,
        collect_depths: Optional[Tuple[int, ...]] = None,
        collect_late_from: Optional[int] = None,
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
        if self.dom_proj is not None and domain_mask is not None:
            dom_cnt = domain_mask.sum(dim=-1, keepdim=True) / 9.0
            is_empty = (clues == 0).float().unsqueeze(-1)
            dom_feat = torch.cat([domain_mask.float(), dom_cnt, is_empty], dim=-1)
            e = e + self.dom_proj(dom_feat)

        e = self.pre_norm(e)
        e = self.pre_norm2(e + self.pre_mlp(e))
        if self.carry_to_e is not None and carry_state is not None:
            e = e + self.carry_to_e(carry_state)

        # Build exact typed peer-graph attention bias [1, H, 81, 81] -> broadcast across B
        core_mask = self.core.attn.make_edge_bias(self.edge_onehot, self.edge_nonedge).expand(B, -1, -1, -1)

        s = torch.zeros_like(e)
        depth_outputs: Dict[int, Dict[str, torch.Tensor]] = {}
        late_states: List[torch.Tensor] = []
        state_norms: List[float] = []
        target_depths = set(collect_depths) if collect_depths else set()
        eff_patch_step = patch_step if patch_step is not None else max(1, K // 2)

        for r in range(1, K + 1):
            a = self.adapter(s, e, radial_scale=(radial_scale if r >= 2 else 1.0))
            s = self.core(a, attn_mask=core_mask)
            if r == eff_patch_step and patch_fn is not None:
                s = patch_fn(s)
            if collect_late_from is not None and r >= collect_late_from:
                late_states.append(s)
            if return_trace:
                state_norms.append(float(s.detach().norm(dim=-1).mean().item()))
            if r in target_depths:
                depth_outputs[r] = self._readout(s)

        ro = self._readout(s)
        out: Dict[str, Any] = {**ro, "loop_state": s}
        if collect_depths:
            out["depth_outputs"] = depth_outputs
        if collect_late_from is not None:
            out["late_states"] = late_states
        if return_trace:
            out["state_norms"] = state_norms
        return out

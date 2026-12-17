"""Param-matched Structured Mathlib Proof-State Graph Reasoners built on lcgrt_v3/common.py.

Models (~294k–322k params, CPU FP32):
  1. FlatStructReasoner  : 4 untied graph-aware SandwichBlocks (d=80, heads=4).
  2. LegacyLoopReasoner  : c3's unnormalized pre-LN LegacyPreLNBlock loop x = blk(x + x0) (d=88, heads=4).
  3. LCGRTv3LoopReasoner : Prelude (SandwichBlock) + ContractiveAdapter([s, e])
                           + tied SandwichBlock core + Coda (SandwichBlock) (d=88, heads=4).
"""
from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from lcgrt_v3.common import ContractiveAdapter, LegacyPreLNBlock, RMSNorm, SandwichBlock
from .data_graph import FEAT_DIM, NODE_TYPE_PAD, NUM_EDGE_TYPES, NUM_FAMILIES, NUM_NODE_TYPES


def build_edge_tensors(edge_types: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert uint8/long edge_types [B, N, N] (255=nonedge) -> (onehot [B, N, N, E], nonedge [B, N, N])."""
    nonedge = edge_types == 255
    safe = torch.where(nonedge, torch.zeros_like(edge_types), edge_types).long()
    onehot = F.one_hot(safe, NUM_EDGE_TYPES).float()
    onehot = onehot * (~nonedge).unsqueeze(-1).float()
    return onehot, nonedge


class BaseGraphReasoner(nn.Module):
    def __init__(self, d: int, heads: int = 4):
        super().__init__()
        self.d = d
        self.heads = heads
        self.in_proj = nn.Linear(FEAT_DIM, d)
        self.type_emb = nn.Embedding(NUM_NODE_TYPES, d)
        self.in_norm = RMSNorm(d)
        # Readout heads operating on 2D features so BPD null-space edits have rich d_in = 2*d
        self.fam_head = nn.Linear(2 * d, NUM_FAMILIES)
        self.prem_head = nn.Linear(2 * d, 1)

    def encode_inputs(self, node_feats: torch.Tensor, node_types: torch.Tensor) -> torch.Tensor:
        return self.in_norm(self.in_proj(node_feats.float()) + self.type_emb(node_types.long()))

    def readout_features(self, h: torch.Tensor, node_types: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute linear readout feature vectors:
          phi_fam  [B, 2D] = [h_target, valid_mean_pool(h)]
          phi_prem [B, N, 2D] = [h_cand, h_cand * h_target]
        """
        valid = (node_types != NODE_TYPE_PAD).float().unsqueeze(-1)  # [B, N, 1]
        h_tgt = h[:, 0, :]  # [B, D]
        h_mean = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)  # [B, D]
        phi_fam = torch.cat([h_tgt, h_mean], dim=-1)  # [B, 2D]
        h_tgt_exp = h_tgt.unsqueeze(1).expand_as(h)
        phi_prem = torch.cat([h, h * h_tgt_exp], dim=-1)  # [B, N, 2D]
        return phi_fam, phi_prem

    def readout(self, h: torch.Tensor, node_types: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        phi_fam, phi_prem = self.readout_features(h, node_types)
        fam_logits = self.fam_head(phi_fam)  # [B, 8]
        prem_logits = self.prem_head(phi_prem).squeeze(-1)  # [B, N]
        return fam_logits, prem_logits

    def head_subspace_weight_d(self) -> torch.Tensor:
        """Combined readout weight slice on direct node representation R^D: shape [9, D]."""
        return torch.cat([self.fam_head.weight[:, : self.d], self.prem_head.weight[:, : self.d]], dim=0)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class FlatStructReasoner(BaseGraphReasoner):
    """4 untied graph-aware SandwichBlocks (parameter-matched baseline, ~204k params)."""

    def __init__(self, d: int = 64, heads: int = 4, n_layers: int = 4):
        super().__init__(d=d, heads=heads)
        self.blocks = nn.ModuleList(
            SandwichBlock(d, heads, edge_types=NUM_EDGE_TYPES, exec_depth=max(4, n_layers * 2))
            for _ in range(n_layers)
        )

    def forward(
        self,
        node_feats: torch.Tensor,
        node_types: torch.Tensor,
        edge_types: torch.Tensor,
        K: int = 4,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        onehot, nonedge = build_edge_tensors(edge_types)
        h = self.encode_inputs(node_feats, node_types)
        for blk in self.blocks:
            mask = blk.attn.make_edge_bias(onehot, nonedge)
            h = blk(h, attn_mask=mask)
        fam_logits, prem_logits = self.readout(h, node_types)
        return {"fam_logits": fam_logits, "prem_logits": prem_logits, "coda_h": h}


class LegacyLoopReasoner(BaseGraphReasoner):
    """Reproduces c3/RLT-02 pre-LN unnormalized x = core(x + x0) looped encoder (~199k params)."""

    def __init__(self, d: int = 72, heads: int = 4):
        super().__init__(d=d, heads=heads)
        self.prelude = LegacyPreLNBlock(d, heads, edge_types=NUM_EDGE_TYPES)
        self.core = LegacyPreLNBlock(d, heads, edge_types=NUM_EDGE_TYPES)
        self.coda = LegacyPreLNBlock(d, heads, edge_types=NUM_EDGE_TYPES)
        self.final_ln = nn.LayerNorm(d)

    def forward(
        self,
        node_feats: torch.Tensor,
        node_types: torch.Tensor,
        edge_types: torch.Tensor,
        K: int = 4,
        *,
        return_trace: bool = False,
        prelude_delta: torch.Tensor | None = None,
        collect_depths: tuple[int, ...] | None = None,
    ) -> dict:
        onehot, nonedge = build_edge_tensors(edge_types)
        x_in = self.encode_inputs(node_feats, node_types)
        e = self.prelude(x_in, attn_mask=self.prelude.attn.make_edge_bias(onehot, nonedge))
        if prelude_delta is not None:
            e = e + prelude_delta

        core_mask = self.core.attn.make_edge_bias(onehot, nonedge)
        coda_mask = self.coda.attn.make_edge_bias(onehot, nonedge)

        x = torch.zeros_like(e)
        state_norms: list[float] = []
        depth_outputs: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        target_depths = set(collect_depths) if collect_depths else set()

        for r in range(1, K + 1):
            x = self.core(x + e, attn_mask=core_mask)
            if return_trace:
                state_norms.append(float(x.detach().norm(dim=-1).mean().item()))
            if r in target_depths:
                h_r = self.final_ln(self.coda(x, attn_mask=coda_mask))
                depth_outputs[r] = self.readout(h_r, node_types)

        h = self.final_ln(self.coda(x, attn_mask=coda_mask))
        fam_logits, prem_logits = self.readout(h, node_types)
        out: dict = {
            "fam_logits": fam_logits,
            "prem_logits": prem_logits,
            "coda_h": h,
            "loop_state": x,
        }
        if return_trace:
            out["state_norms"] = state_norms
        if collect_depths:
            out["depth_outputs"] = depth_outputs
        return out


class LCGRTv3LoopReasoner(BaseGraphReasoner):
    """LSA-principled Prelude + ContractiveAdapter + tied SandwichBlock Core + Coda (~208k params)."""

    def __init__(self, d: int = 72, heads: int = 4, exec_depth: int = 16):
        super().__init__(d=d, heads=heads)
        self.prelude = SandwichBlock(d, heads, edge_types=NUM_EDGE_TYPES, exec_depth=exec_depth)
        self.adapter = ContractiveAdapter(d, ws_init_scale=0.65, we_init_scale=0.80)
        self.core = SandwichBlock(d, heads, edge_types=NUM_EDGE_TYPES, exec_depth=exec_depth)
        self.coda = SandwichBlock(d, heads, edge_types=NUM_EDGE_TYPES, exec_depth=exec_depth)

    def forward(
        self,
        node_feats: torch.Tensor,
        node_types: torch.Tensor,
        edge_types: torch.Tensor,
        K: int = 6,
        *,
        radial_scale: float = 1.0,
        patch_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        patch_step: int | None = None,
        return_trace: bool = False,
        record_bpd_acts: bool = False,
        prelude_delta: torch.Tensor | None = None,
        collect_depths: tuple[int, ...] | None = None,
    ) -> dict:
        onehot, nonedge = build_edge_tensors(edge_types)
        x_in = self.encode_inputs(node_feats, node_types)
        e = self.prelude(x_in, attn_mask=self.prelude.attn.make_edge_bias(onehot, nonedge))
        if prelude_delta is not None:
            e = e + prelude_delta

        core_mask = self.core.attn.make_edge_bias(onehot, nonedge)
        coda_mask = self.coda.attn.make_edge_bias(onehot, nonedge)

        s = torch.zeros_like(e)
        state_norms: list[float] = []
        attn_in_acts: list[torch.Tensor] = []
        mlp_in_acts: list[torch.Tensor] = []
        mid_state: torch.Tensor | None = None
        depth_outputs: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        target_depths = set(collect_depths) if collect_depths else set()
        eff_patch_step = patch_step if patch_step is not None else max(1, K // 2)

        for r in range(1, K + 1):
            a = self.adapter(s, e, radial_scale=(radial_scale if r >= 2 else 1.0))
            if record_bpd_acts:
                # Record pre-o-proj and pre-w3 activations for BPD pass-component audit
                n1 = self.core.norm1(a)
                B, N, D = n1.shape
                q, k_t, v = self.core.attn.qkv(n1).view(B, N, 3, self.core.attn.h, self.core.attn.hd).permute(2, 0, 3, 1, 4)
                y_attn = F.scaled_dot_product_attention(q, k_t, v, attn_mask=core_mask.to(q.dtype))
                y_cat = y_attn.transpose(1, 2).reshape(B, N, D)
                attn_in_acts.append(y_cat.detach())
                x_mid = self.core.norm2(a + self.core.attn.o(y_cat))
                n3 = self.core.norm3(x_mid)
                ga, gb = self.core.mlp.w12(n3).chunk(2, dim=-1)
                mlp_act = F.silu(ga) * gb
                mlp_in_acts.append(mlp_act.detach())
                s = self.core.norm4(x_mid + self.core.mlp.w3(mlp_act))
            else:
                s = self.core(a, attn_mask=core_mask)

            if r == eff_patch_step:
                mid_state = s
                if patch_fn is not None:
                    s = patch_fn(s)

            if return_trace:
                state_norms.append(float(s.detach().norm(dim=-1).mean().item()))

            if r in target_depths:
                h_r = self.coda(s, attn_mask=coda_mask)
                depth_outputs[r] = self.readout(h_r, node_types)

        h = self.coda(s, attn_mask=coda_mask)
        fam_logits, prem_logits = self.readout(h, node_types)
        out: dict = {
            "fam_logits": fam_logits,
            "prem_logits": prem_logits,
            "coda_h": h,
            "loop_state": s,
            "mid_state": mid_state if mid_state is not None else s,
        }
        if return_trace:
            out["state_norms"] = state_norms
        if record_bpd_acts:
            out["attn_in_acts"] = attn_in_acts
            out["mlp_in_acts"] = mlp_in_acts
        if collect_depths:
            out["depth_outputs"] = depth_outputs
        return out

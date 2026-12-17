"""Param-matched Structured Mathlib Proof-State Graph Reasoners (Arm 3B, ~218k params each).

Ports Arm 2's winning LSA/BPD architecture stack onto Arm 3B's 28-node in-file + global graph:
  - TokenPrelude (0-hop token-local prelude so K core loops == exact K graph hops).
  - Exact low-rank bottleneck readout (`head_rank=16`, NO post-loop coda block), giving an exact
    16D observable subspace `im(P_head)` and `(D-16)`D dark fiber `ker(P_head)` (`<1e-5` final-loop
    invariance under `fiber_preserving_dark_patch`), plus exact 96D linear `fam_head` and `prem_head`
    layers for machine-precision `bpd_nullspace_update`.
  - Three tightly param-matched architectures (~218k params, <0.5% spread):
      1. `FlatStructReasoner`  (`Flat-Struct`, d=64, 4 untied typed-graph `SandwichBlock`s).
      2. `LCGRTv3LoopReasoner(..., init_mode="orthogonal")` (`LCGRT-v3-Haar`, d=96, Arm 3 init ablation).
      3. `LCGRTv3LoopReasoner(..., init_mode="identity", ws_init_scale=0.75, we_init_scale=0.50)`
         (`LCGRT-v3B-Loop`, d=96, Arm 2 identity-centered contractive adapter + `enforce_ws_cap(0.92)`).
"""
from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from lcgrt_v3.common import (
    ContractiveAdapter,
    RMSNorm,
    SandwichBlock,
    SwiGLU,
    VisitDecoupledAdapter,
)
from .data_graph import (
    FEAT_DIM,
    NODE_TYPE_GLOBAL,
    NODE_TYPE_HYP,
    NODE_TYPE_INFILE,
    NODE_TYPE_PAD,
    NUM_EDGE_TYPES,
    NUM_FAMILIES,
    NUM_NODE_TYPES,
)


def build_edge_tensors(edge_types: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert uint8/long edge_types [B, N, N] (255=nonedge) -> (onehot [B, N, N, E], nonedge [B, N, N])."""
    nonedge = edge_types == 255
    safe = torch.where(nonedge, torch.zeros_like(edge_types), edge_types).long()
    onehot = F.one_hot(safe, NUM_EDGE_TYPES).float()
    onehot = onehot * (~nonedge).unsqueeze(-1).float()
    return onehot, nonedge


class TokenPrelude(nn.Module):
    """0-hop token-local prelude embedding so `K` core loops == exact `K` graph message-passing hops."""

    def __init__(self, d: int, use_mlp: bool = True, mlp_mult: float = 2.667):
        super().__init__()
        self.in_proj = nn.Linear(FEAT_DIM, d)
        self.type_emb = nn.Embedding(NUM_NODE_TYPES, d)
        self.norm1 = RMSNorm(d)
        self.mlp = SwiGLU(d, mult=mlp_mult) if use_mlp else None
        self.norm2 = RMSNorm(d) if use_mlp else None

    def forward(self, node_feats: torch.Tensor, node_types: torch.Tensor) -> torch.Tensor:
        h = self.norm1(self.in_proj(node_feats.float()) + self.type_emb(node_types.long()))
        if self.mlp is not None and self.norm2 is not None:
            h = self.norm2(h + self.mlp(h))
        return h


class StructuredGraphReadout(nn.Module):
    """Exact rank-`head_rank` readout bottleneck (`im(P_head)` vs `ker(P_head)` dark fiber)
    with exact 96D linear `fam_head` and `prem_head` layers for `bpd_nullspace_update`.
    """

    def __init__(self, d: int, head_rank: int = 16):
        super().__init__()
        self.d = d
        self.head_rank = head_rank
        self.out_norm = RMSNorm(d)
        self.head_proj = nn.Linear(d, head_rank, bias=False)
        self.fam_in_dim = 6 * head_rank   # 96
        self.prem_in_dim = 6 * head_rank  # 96
        self.fam_head = nn.Linear(self.fam_in_dim, NUM_FAMILIES)
        self.prem_head = nn.Linear(self.prem_in_dim, 1)

    @torch.no_grad()
    def eff_head_weight(self) -> torch.Tensor:
        """Exact effective linear readout map [head_rank, D] on s / rms(s)."""
        return self.head_proj.weight.detach() * self.out_norm.weight.detach()[None, :]

    def readout_features(self, s: torch.Tensor, node_types: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Project `s` [B, N, D] strictly through `head_proj(out_norm(s))` -> (phi_fam [B, 96], phi_prem [B, N, 96])."""
        z = self.head_proj(self.out_norm(s))  # [B, N, r]
        nt = node_types.long()
        z_tgt = z[:, 0, :]  # [B, r]

        def _masked_mean(mask: torch.Tensor) -> torch.Tensor:
            m = mask.float().unsqueeze(-1)
            return (z * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)

        z_hyp = _masked_mean(nt == NODE_TYPE_HYP)
        z_inf = _masked_mean(nt == NODE_TYPE_INFILE)
        z_glb = _masked_mean(nt == NODE_TYPE_GLOBAL)

        valid = nt != NODE_TYPE_PAD  # [B, N]
        z_masked = z.masked_fill(~valid.unsqueeze(-1), -1e4)
        z_max = z_masked.max(dim=1).values
        has_any = valid.any(dim=1, keepdim=True)
        z_max = torch.where(has_any, z_max, torch.zeros_like(z_max))

        phi_fam = torch.cat([z_tgt, z_hyp, z_inf, z_glb, z_max, z_tgt * z_max], dim=-1)  # [B, 6r]
        z_tgt_e = z_tgt.unsqueeze(1).expand_as(z)
        z_max_e = z_max.unsqueeze(1).expand_as(z)
        phi_prem = torch.cat([z, z_tgt_e, z * z_tgt_e, z - z_tgt_e, z_max_e, z * z_max_e], dim=-1)  # [B, N, 6r]
        return phi_fam, phi_prem

    def forward(
        self,
        s: torch.Tensor,
        node_types: torch.Tensor,
        *,
        return_phi: bool = False,
    ) -> dict[str, torch.Tensor]:
        phi_fam, phi_prem = self.readout_features(s, node_types)
        fam_logits = self.fam_head(phi_fam)
        prem_logits = self.prem_head(phi_prem).squeeze(-1)
        out: dict[str, torch.Tensor] = {"fam_logits": fam_logits, "prem_logits": prem_logits}
        if return_phi:
            out["phi_fam"] = phi_fam
            out["phi_prem"] = phi_prem
        return out


class BaseGraphReasonerV2(nn.Module):
    def __init__(self, d: int, heads: int = 4, head_rank: int = 16):
        super().__init__()
        self.d = d
        self.heads = heads
        self.head_rank = head_rank
        self.readout = StructuredGraphReadout(d, head_rank=head_rank)

    @property
    def fam_head(self) -> nn.Linear:
        return self.readout.fam_head

    @property
    def prem_head(self) -> nn.Linear:
        return self.readout.prem_head

    def eff_head_weight(self) -> torch.Tensor:
        return self.readout.eff_head_weight()

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class FlatStructReasoner(BaseGraphReasonerV2):
    """4 untied graph-aware SandwichBlocks + TokenPrelude (~218k params, exact 4-hop receptive field)."""

    def __init__(self, d: int = 64, heads: int = 4, n_layers: int = 4, head_rank: int = 16):
        super().__init__(d=d, heads=heads, head_rank=head_rank)
        self.prelude = TokenPrelude(d, use_mlp=True, mlp_mult=1.0)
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
        *,
        return_phi: bool = False,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        onehot, nonedge = build_edge_tensors(edge_types)
        h = self.prelude(node_feats, node_types)
        for blk in self.blocks:
            mask = blk.attn.make_edge_bias(onehot, nonedge)
            h = blk(h, attn_mask=mask)
        ro = self.readout(h, node_types, return_phi=return_phi)
        ro["loop_state"] = h
        return ro


class LCGRTv3LoopReasoner(BaseGraphReasonerV2):
    """Arm 2-stacked LSA/BPD Looped Reasoner (~218k params):
      TokenPrelude (0-hop) + ContractiveAdapter (identity or orthogonal) + tied SandwichBlock Core
      + exact low-rank StructuredGraphReadout (head_rank=16).
    """

    def __init__(
        self,
        d: int = 96,
        heads: int = 4,
        head_rank: int = 16,
        exec_depth: int = 16,
        *,
        init_mode: str = "identity",
        ws_init_scale: float = 0.75,
        we_init_scale: float = 0.50,
    ):
        super().__init__(d=d, heads=heads, head_rank=head_rank)
        self.init_mode = init_mode
        self.prelude = TokenPrelude(d, use_mlp=True, mlp_mult=2.667)
        self.adapter = ContractiveAdapter(
            d,
            ws_init_scale=ws_init_scale,
            we_init_scale=we_init_scale,
            init_mode=init_mode,
        )
        self.core = SandwichBlock(d, heads, edge_types=NUM_EDGE_TYPES, exec_depth=exec_depth)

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
        visit_adapter: VisitDecoupledAdapter | None = None,
        return_trace: bool = False,
        record_bpd_acts: bool = False,
        prelude_delta: torch.Tensor | None = None,
        collect_depths: tuple[int, ...] | None = None,
        return_phi: bool = False,
    ) -> dict:
        onehot, nonedge = build_edge_tensors(edge_types)
        e = self.prelude(node_feats, node_types)
        if prelude_delta is not None:
            e = e + prelude_delta

        core_mask = self.core.attn.make_edge_bias(onehot, nonedge)
        s = torch.zeros_like(e)
        state_norms: list[float] = []
        state_hist: list[torch.Tensor] = []
        attn_qkv_acts: list[torch.Tensor] = []
        attn_o_acts: list[torch.Tensor] = []
        mlp_w3_acts: list[torch.Tensor] = []
        mid_state: torch.Tensor | None = None
        depth_outputs: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        target_depths = set(collect_depths) if collect_depths else set()
        eff_patch_step = patch_step if patch_step is not None else max(1, K // 2)

        for r in range(1, K + 1):
            a = self.adapter(s, e, radial_scale=(radial_scale if r >= 2 else 1.0))
            if record_bpd_acts:
                n1 = self.core.norm1(a)
                attn_qkv_acts.append(n1.detach())
                B, N, D = n1.shape
                q, k_t, v = (
                    self.core.attn.qkv(n1)
                    .view(B, N, 3, self.core.attn.h, self.core.attn.hd)
                    .permute(2, 0, 3, 1, 4)
                )
                y_attn = F.scaled_dot_product_attention(q, k_t, v, attn_mask=core_mask.to(q.dtype))
                y_cat = y_attn.transpose(1, 2).reshape(B, N, D)
                attn_o_acts.append(y_cat.detach())
                x_mid = self.core.norm2(a + self.core.attn.o(y_cat))
                n3 = self.core.norm3(x_mid)
                ga, gb = self.core.mlp.w12(n3).chunk(2, dim=-1)
                mlp_act = F.silu(ga) * gb
                mlp_w3_acts.append(mlp_act.detach())
                s = self.core.norm4(x_mid + self.core.mlp.w3(mlp_act))
            else:
                s = self.core(a, attn_mask=core_mask)

            if visit_adapter is not None:
                s = visit_adapter(s, r - 1, K)

            if r == eff_patch_step:
                mid_state = s
                if patch_fn is not None:
                    s = patch_fn(s)

            if return_trace:
                s_det = s.detach()
                state_norms.append(float(s_det.norm(dim=-1).mean().item()))
                state_hist.append(s_det)

            if r in target_depths:
                ro_r = self.readout(s, node_types, return_phi=False)
                depth_outputs[r] = (ro_r["fam_logits"], ro_r["prem_logits"])

        ro = self.readout(s, node_types, return_phi=return_phi)
        out: dict = {
            **ro,
            "loop_state": s,
            "mid_state": mid_state if mid_state is not None else s,
        }
        if return_trace:
            out["state_norms"] = state_norms
            # Contraction curves: cos(s_r, s_{r-1}) and cos(s_r, s_K)
            s_final = state_hist[-1]
            cos_to_final = []
            cos_adj = []
            for idx_h, sh in enumerate(state_hist):
                c_fin = float(F.cosine_similarity(sh, s_final, dim=-1).mean().item())
                cos_to_final.append(round(c_fin, 5))
                if idx_h > 0:
                    c_prev = float(F.cosine_similarity(sh, state_hist[idx_h - 1], dim=-1).mean().item())
                    cos_adj.append(round(c_prev, 5))
            out["cos_to_final"] = cos_to_final
            out["cos_adjacent"] = cos_adj
        if record_bpd_acts:
            out["attn_qkv_acts"] = attn_qkv_acts
            out["attn_o_acts"] = attn_o_acts
            out["mlp_w3_acts"] = mlp_w3_acts
        if collect_depths:
            out["depth_outputs"] = depth_outputs
        return out

"""Arm 3C Param-Matched Proof-DAG Reasoners: Flat-4L, LCGRT-v3B, LCGRT-v4-Core, LCGRT-v4-Full (+Carry).

Integrates every verified LSA + BPD + `gleaned_kit.py` primitive cleanly:
  - `TokenPrelude` (0-hop token-local prelude so K core loops == exact K graph message-passing hops).
  - Identity-centered `ContractiveAdapter` (`W_s = 0.75 I`, `W_e = 0.50 I`, `enforce_ws_cap(0.92)`).
  - Tied 4-RMSNorm `SandwichBlock` core with typed 8-edge proof-DAG attention bias.
  - Exact low-rank bottleneck readout (`head_rank=16`, NO post-loop coda) preserving an exact
    16D visible subspace `im(P_head)` vs `(D-16)`D dark fiber `ker(P_head)` (`|Δ|=0` at final pass),
    plus 4 heads:
      * `fam_head`  [B, 7]   (tactic family logits)
      * `prem_head` [B, N]   (per-node causal premise logits, trained with `NonNegativePUPolicyLoss`)
      * `lyap_head` [B]      (unbounded `F.softplus` remaining-step potential for `UnboundedLyapunovLoss`)
      * `bot_head`  [B]      (dead-end probability logit for `SoftQuarantineFrontier`)
  - `PerNodeOrthogonalCarry` (`d_carry=32`, exact unitary `Q` with `sigma_i == 1`) injected via
    prelude anchor `e_eff = e + carry_to_e(m_prev)` so slow per-node memory never decays through
    contractive `W_s` across inner loops.
  - `forward_adaptive` backed directly by `gleaned_kit.run_adaptive_loop` (active-row batch slicing).
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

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
from lcgrt_v3.gleaned_kit import (
    AdaptiveLoopResult,
    AdaptiveStopConfig,
    PerNodeOrthogonalCarry,
    run_adaptive_loop,
)
from .data_dag import (
    FEAT_DIM,
    NODE_TYPE_CROSS,
    NODE_TYPE_HYP,
    NODE_TYPE_INFILE,
    NODE_TYPE_PAD,
    NUM_EDGE_TYPES,
    NUM_FAMILIES,
    NUM_NODE_TYPES,
)


def build_edge_tensors(edge_types: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert uint8/long `edge_types [B, N, N]` (255=nonedge) -> `(onehot, nonedge)`."""
    nonedge = edge_types == 255
    safe = torch.where(nonedge, torch.zeros_like(edge_types), edge_types).long()
    onehot = F.one_hot(safe, NUM_EDGE_TYPES).float()
    onehot = onehot * (~nonedge).unsqueeze(-1).float()
    return onehot, nonedge


class DAGTokenPrelude(nn.Module):
    """0-hop token-local prelude embedding so `K` core loops == exact `K` graph hops."""

    def __init__(self, d: int, use_mlp: bool = True, mlp_mult: float = 2.667) -> None:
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


class StructuredDAGReadout(nn.Module):
    """Exact rank-`head_rank` readout bottleneck (`im(P_head)` vs `ker(P_head)` dark fiber).

    Outputs:
      - `fam_logits`  [B, 7]
      - `prem_logits` [B, N]
      - `v_pred`      [B]  unbounded `F.softplus(...)` remaining-steps Lyapunov potential
      - `bot_logit`   [B]  dead-end probability logit
    """

    def __init__(self, d: int, head_rank: int = 16) -> None:
        super().__init__()
        self.d = d
        self.head_rank = head_rank
        self.out_norm = RMSNorm(d)
        self.head_proj = nn.Linear(d, head_rank, bias=False)
        self.fam_in_dim = 6 * head_rank   # 96
        self.prem_in_dim = 6 * head_rank  # 96
        self.fam_head = nn.Linear(self.fam_in_dim, NUM_FAMILIES)
        self.prem_head = nn.Linear(self.prem_in_dim, 1)
        self.lyap_head = nn.Linear(self.fam_in_dim, 1)
        self.bot_head = nn.Linear(self.fam_in_dim, 1)

    @torch.no_grad()
    def eff_head_weight(self) -> torch.Tensor:
        """Exact effective linear readout map `[head_rank, D]` on `s / rms(s)`."""
        return self.head_proj.weight.detach() * self.out_norm.weight.detach()[None, :]

    def readout_features(self, s: torch.Tensor, node_types: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.head_proj(self.out_norm(s))  # [B, N, r]
        nt = node_types.long()
        z_tgt = z[:, 0, :]

        def _masked_mean(mask: torch.Tensor) -> torch.Tensor:
            m = mask.float().unsqueeze(-1)
            return (z * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)

        z_hyp = _masked_mean(nt == NODE_TYPE_HYP)
        z_inf = _masked_mean(nt == NODE_TYPE_INFILE)
        z_crs = _masked_mean(nt == NODE_TYPE_CROSS)

        valid = nt != NODE_TYPE_PAD
        z_masked = z.masked_fill(~valid.unsqueeze(-1), -1e4)
        z_max = z_masked.max(dim=1).values
        has_any = valid.any(dim=1, keepdim=True)
        z_max = torch.where(has_any, z_max, torch.zeros_like(z_max))

        phi_fam = torch.cat([z_tgt, z_hyp, z_inf, z_crs, z_max, z_tgt * z_max], dim=-1)
        z_tgt_e = z_tgt.unsqueeze(1).expand_as(z)
        z_max_e = z_max.unsqueeze(1).expand_as(z)
        phi_prem = torch.cat([z, z_tgt_e, z * z_tgt_e, z - z_tgt_e, z_max_e, z * z_max_e], dim=-1)
        return phi_fam, phi_prem

    def forward(
        self,
        s: torch.Tensor,
        node_types: torch.Tensor,
        *,
        return_phi: bool = False,
    ) -> Dict[str, torch.Tensor]:
        phi_fam, phi_prem = self.readout_features(s, node_types)
        fam_logits = self.fam_head(phi_fam)
        prem_logits = self.prem_head(phi_prem).squeeze(-1)
        v_pred = F.softplus(self.lyap_head(phi_fam).squeeze(-1))
        bot_logit = self.bot_head(phi_fam).squeeze(-1)
        out: Dict[str, torch.Tensor] = {
            "fam_logits": fam_logits,
            "prem_logits": prem_logits,
            "v_pred": v_pred,
            "bot_logit": bot_logit,
        }
        if return_phi:
            out["phi_fam"] = phi_fam
            out["phi_prem"] = phi_prem
        return out


class BaseDAGReasoner(nn.Module):
    def __init__(self, d: int, heads: int = 4, head_rank: int = 16) -> None:
        super().__init__()
        self.d = d
        self.heads = heads
        self.head_rank = head_rank
        self.readout = StructuredDAGReadout(d, head_rank=head_rank)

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


class FlatDAGReasoner(BaseDAGReasoner):
    """4 untied graph-aware SandwichBlocks + DAGTokenPrelude (~225k params, 4-hop receptive field)."""

    def __init__(self, d: int = 64, heads: int = 4, n_layers: int = 4, head_rank: int = 16) -> None:
        super().__init__(d=d, heads=heads, head_rank=head_rank)
        self.prelude = DAGTokenPrelude(d, use_mlp=True, mlp_mult=1.0)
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
    ) -> Dict[str, torch.Tensor]:
        onehot, nonedge = build_edge_tensors(edge_types)
        h = self.prelude(node_feats, node_types)
        for blk in self.blocks:
            mask = blk.attn.make_edge_bias(onehot, nonedge)
            h = blk(h, attn_mask=mask)
        ro = self.readout(h, node_types, return_phi=return_phi)
        ro["loop_state"] = h
        return ro


class LCGRTv4DAGReasoner(BaseDAGReasoner):
    """LCGRT-v3B / LCGRT-v4 Looped Proof-DAG Reasoner.

    - `use_carry=False`: exact Arm 3B/v4-Core looped architecture (~225k params).
    - `use_carry=True`: adds `PerNodeOrthogonalCarry(d=96, d_carry=32)` injected into prelude `e`
      via `carry_to_e` so exact unitary slow per-node memory survives arbitrary inner loops.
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
        use_carry: bool = False,
        d_carry: int = 32,
    ) -> None:
        super().__init__(d=d, heads=heads, head_rank=head_rank)
        self.init_mode = init_mode
        self.use_carry = use_carry
        self.d_carry = d_carry
        self.prelude = DAGTokenPrelude(d, use_mlp=True, mlp_mult=2.667)
        self.adapter = ContractiveAdapter(
            d,
            ws_init_scale=ws_init_scale,
            we_init_scale=we_init_scale,
            init_mode=init_mode,
        )
        self.core = SandwichBlock(d, heads, edge_types=NUM_EDGE_TYPES, exec_depth=exec_depth)

        if use_carry:
            self.carry = PerNodeOrthogonalCarry(
                d_model=d,
                d_carry=d_carry,
                n_outcomes=4,
                n_node_events=4,
                normalize_state=False,
            )
            self.carry_to_e = nn.Linear(d_carry, d, bias=False)
            nn.init.normal_(self.carry_to_e.weight, std=0.05)
        else:
            self.carry = None
            self.carry_to_e = None

    def init_carry(
        self, batch_size: int, n_nodes: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> Optional[torch.Tensor]:
        if self.carry is None:
            return None
        return self.carry.init_state(batch_size, n_nodes, device=device, dtype=dtype)

    def update_carry(
        self,
        m_prev: torch.Tensor,
        h_nodes: torch.Tensor,
        outcome_id: torch.Tensor,
        node_event: torch.Tensor,
        *,
        gamma_cap: float = 0.35,
        node_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert self.carry is not None
        return self.carry(
            m_prev=m_prev,
            h_nodes=h_nodes,
            outcome_id=outcome_id,
            node_event=node_event,
            gamma_cap=gamma_cap,
            node_mask=node_mask,
        )

    def shared_core_params(self) -> List[nn.Parameter]:
        """Parameters shared across all inner loop iterations (target of PCGrad depth projection)."""
        return list(self.adapter.parameters()) + list(self.core.parameters())

    def forward(
        self,
        node_feats: torch.Tensor,
        node_types: torch.Tensor,
        edge_types: torch.Tensor,
        K: int = 6,
        *,
        carry_state: Optional[torch.Tensor] = None,
        radial_scale: float = 1.0,
        patch_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        patch_step: Optional[int] = None,
        visit_adapter: Optional[VisitDecoupledAdapter] = None,
        return_trace: bool = False,
        collect_depths: Optional[Tuple[int, ...]] = None,
        collect_late_from: Optional[int] = None,
        return_phi: bool = False,
    ) -> Dict[str, object]:
        onehot, nonedge = build_edge_tensors(edge_types)
        e = self.prelude(node_feats, node_types)
        if self.carry_to_e is not None and carry_state is not None:
            e = e + self.carry_to_e(carry_state)

        core_mask = self.core.attn.make_edge_bias(onehot, nonedge)
        s = torch.zeros_like(e)
        state_norms: List[float] = []
        state_hist: List[torch.Tensor] = []
        late_states: List[torch.Tensor] = []
        mid_state: Optional[torch.Tensor] = None
        depth_outputs: Dict[int, Dict[str, torch.Tensor]] = {}
        target_depths = set(collect_depths) if collect_depths else set()
        eff_patch_step = patch_step if patch_step is not None else max(1, K // 2)

        for r in range(1, K + 1):
            a = self.adapter(s, e, radial_scale=(radial_scale if r >= 2 else 1.0))
            s = self.core(a, attn_mask=core_mask)
            if visit_adapter is not None:
                s = visit_adapter(s, r - 1, K)
            if r == eff_patch_step:
                mid_state = s
                if patch_fn is not None:
                    s = patch_fn(s)
            if collect_late_from is not None and r >= collect_late_from:
                late_states.append(s)
            if return_trace:
                s_det = s.detach()
                state_norms.append(float(s_det.norm(dim=-1).mean().item()))
                state_hist.append(s_det)
            if r in target_depths:
                depth_outputs[r] = self.readout(s, node_types, return_phi=False)

        ro = self.readout(s, node_types, return_phi=return_phi)
        out: Dict[str, object] = {
            **ro,
            "loop_state": s,
            "mid_state": mid_state if mid_state is not None else s,
        }
        if collect_late_from is not None:
            out["late_states"] = late_states
        if collect_depths:
            out["depth_outputs"] = depth_outputs
        if return_trace:
            out["state_norms"] = state_norms
            s_final = state_hist[-1]
            cos_fin = [round(float(F.cosine_similarity(sh, s_final, dim=-1).mean().item()), 5) for sh in state_hist]
            cos_adj = [
                round(float(F.cosine_similarity(state_hist[i], state_hist[i - 1], dim=-1).mean().item()), 5)
                for i in range(1, len(state_hist))
            ]
            out["cos_to_final"] = cos_fin
            out["cos_adjacent"] = cos_adj
        return out

    @torch.inference_mode()
    def forward_adaptive(
        self,
        node_feats: torch.Tensor,
        node_types: torch.Tensor,
        edge_types: torch.Tensor,
        cfg: AdaptiveStopConfig,
        *,
        carry_state: Optional[torch.Tensor] = None,
        radial_scale: float = 1.0,
    ) -> Tuple[AdaptiveLoopResult, Dict[str, torch.Tensor]]:
        """Active-row slicing adaptive-K rollout via `gleaned_kit.run_adaptive_loop`."""
        onehot, nonedge = build_edge_tensors(edge_types)
        e = self.prelude(node_feats, node_types)
        if self.carry_to_e is not None and carry_state is not None:
            e = e + self.carry_to_e(carry_state)
        core_mask = self.core.attn.make_edge_bias(onehot, nonedge)
        valid_mask = node_types != NODE_TYPE_PAD
        step_counter = {"n": 0}

        def step_fn(s_sub: torch.Tensor, e_sub: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
            step_counter["n"] += 1
            rscale = radial_scale if step_counter["n"] >= 2 else 1.0
            a = self.adapter(s_sub, e_sub, radial_scale=rscale)
            return self.core(a, attn_mask=core_mask[idx])

        def readout_fn(s_sub: torch.Tensor, idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            ro = self.readout(s_sub, node_types[idx], return_phi=False)
            return ro["fam_logits"], ro["v_pred"], torch.sigmoid(ro["bot_logit"])

        res = run_adaptive_loop(
            e=e,
            step_fn=step_fn,
            readout_fn=readout_fn,
            cfg=cfg,
            valid_mask=valid_mask,
        )
        final_ro = self.readout(res.state, node_types, return_phi=False)
        return res, final_ro

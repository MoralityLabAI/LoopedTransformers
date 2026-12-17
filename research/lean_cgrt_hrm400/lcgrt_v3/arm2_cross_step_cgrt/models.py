"""Param-matched typed-graph architectures for Arm 2 built on `lcgrt_v3/common.py`.

Four architectures matched tightly around ~165k-180k parameters:
  1. `Flat4LNet`: token-wise prelude + 4 untied typed-graph `SandwichBlock`s
     (exact 4-hop receptive field; cannot resolve depth 10-14 mirrors in one shot).
  2. `ResetLoopV3Net`: token-wise prelude + `ContractiveAdapter` + 1 tied
     typed-graph `SandwichBlock` (`K_train in {4,6,8}`, `K_eval in {4,8,12,16,24}`).
     Resets recurrent state `s = 0` at every proof step.
  3. `NaiveWarmStartNet`: exact same architecture/params as `ResetLoopV3Net`,
     except initializes `s_0 = detach(s_{prev_step})` across search steps (directly
     tests Huginn Probe 5: does `||W_s||_2 < 1` erase carried state as K grows?).
  4. `LCGRTv3CarryNet` (`Protected-CrossStep-Carry`): adds an explicit per-token
     persistent memory register `m_step` updated across search transitions via a
     gated near-unitary residual update:
         m_step = (1 - g) * m_{step-1} + g * Write(m_{step-1}, h_{step-1}, trans)
     and read into the fast core via the non-contracted prelude anchor `e + W_m m_step`
     so `ContractiveAdapter`'s `W_s` never erases cross-step memory even at K = 24.

Readout design (`GraphReadout`):
  - Exact low-rank bottleneck `head_proj: Linear(D, head_rank)` (`head_rank=16`),
    creating an exact 16D observable subspace `im(P_head)` and `(D-16)`D dark fiber
    `ker(P_head)` for LSA `split_head_fiber` + `sphere_preserving_patch` audits.
  - Exact linear final candidate scorer `cand_linear: Linear(5*head_rank, 1)` (`80D`),
    enabling exact zero-approximation `bpd_nullspace_update` edits.
"""
from __future__ import annotations

import collections
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lcgrt.encode import (
    ATOM,
    CONJ,
    CTOR,
    E_CJ_CTOR,
    E_CJ_DOWN,
    E_CJ_UP,
    E_CONS,
    E_CTOR_CJ,
    E_HEAD,
    E_PREM,
    E_PROD,
    E_SELF,
    FACT,
    RULE,
    Graph,
    build_graph,
    key_token,
    tactic_token,
)
from lcgrt_v3.common import (
    ContractiveAdapter,
    RMSNorm,
    SandwichBlock,
    SwiGLU,
    sphere_preserving_patch,
    split_head_fiber,
)

# Extended edge types: 0 = no edge, 1..9 from lcgrt.encode, 10..11 unary atom dependency shortcuts
E_DEP_UP = 10      # prem_atom -> head_atom (for unary rules only: exact 1-hop Bellman-Ford!)
E_DEP_DOWN = 11    # head_atom -> prem_atom (for unary rules only)
N_EDGE_TYPES = 12
N_TOK_TYPES = 5

# Per-token dynamic features (NO oracle F_FAILED / F_PREM_FAILED!)
# Channels 0..9: local graph & goal state (100% Lean context)
# Channels 10..14: 1-step transient Lean transition feedback (identical for ALL 4 models!)
(
    AF_BIAS,
    AF_IS_MAIN,
    AF_IN_GOALS,
    AF_GOAL_POS,
    AF_ON_PATH,
    AF_LEGAL,
    AF_PRUNED,
    AF_HEAD_MAIN,
    AF_ARITY,
    AF_IS_FACT,
    AF_LAST_TAC,
    AF_LAST_OPENED,
    AF_LAST_DEAD,
    AF_WAS_BACKTRACK,
    AF_WAS_PROGRESS,
) = range(15)
N_ARM2_FEATS = 15
N_TRANS_FEATS = 5  # last 5 channels: AF_LAST_TAC .. AF_WAS_PROGRESS


@dataclass
class Arm2Graph:
    base: Graph
    n_tok: int
    tok_type: np.ndarray          # [n_tok] int8
    edges: np.ndarray             # [E, 3] int16
    fact_atoms: set[int]          # atom token indices with Lean fact hypotheses
    atom_adj: dict[int, list[int]]  # undirected atom-level adjacency for POMDP distance


def build_arm2_graph(rec: dict) -> Arm2Graph:
    """Build extended Lean-context graph with unary atom-dependency edges."""
    g = build_graph(rec)
    extra_edges: list[tuple[int, int, int]] = []
    fact_atoms: set[int] = set()
    atom_adj: dict[int, list[int]] = collections.defaultdict(list)

    for tok, head_atom in g.hyp_head.items():
        prems = g.hyp_prem[tok]
        if g.tok_type[tok] == FACT:
            fact_atoms.add(head_atom)
        elif g.tok_type[tok] == RULE:
            for p in prems:
                atom_adj[head_atom].append(p)
                atom_adj[p].append(head_atom)
            if len(prems) == 1:
                p = prems[0]
                extra_edges.append((p, head_atom, E_DEP_UP))
                extra_edges.append((head_atom, p, E_DEP_DOWN))

    edges = g.edges
    if extra_edges:
        edges = np.concatenate([edges, np.array(extra_edges, dtype=np.int16)], axis=0)
    return Arm2Graph(
        base=g,
        n_tok=g.n_tok,
        tok_type=g.tok_type,
        edges=edges,
        fact_atoms=fact_atoms,
        atom_adj=dict(atom_adj),
    )


def _atom_distances(ag: Arm2Graph, start_atom: int, max_dist: int) -> dict[int, int]:
    """BFS hop distance from `start_atom` on the atom dependency graph."""
    dist = {start_atom: 0}
    q = collections.deque([start_atom])
    while q:
        u = q.popleft()
        d = dist[u]
        if d >= max_dist:
            continue
        for v in ag.atom_adj.get(u, ()):
            if v not in dist:
                dist[v] = d + 1
                q.append(v)
    return dist


@dataclass
class TransitionFeedback:
    """Strictly 1-step transient feedback from Lean's immediately preceding transition."""
    last_tactic_tok: int | None = None
    last_opened_toks: tuple[int, ...] = ()
    last_dead_tok: int | None = None
    was_backtrack: bool = False
    was_progress: bool = False


EMPTY_FEEDBACK = TransitionFeedback()


def encode_arm2_state(
    ag: Arm2Graph,
    goals: list[str],
    ancestors: set[str] | frozenset[str],
    legal_children: dict[str, list[str]],
    *,
    feedback: TransitionFeedback = EMPTY_FEEDBACK,
    obs_radius: int | None = None,
) -> tuple[np.ndarray, int]:
    """Encode a Lean proof state into `[n_tok, N_ARM2_FEATS]` with NO oracle dead-set.

    If `obs_radius` is set (POMDP mode for `val_backtrack`), leaf fact indicators
    (`AF_IS_FACT` on fact atoms and `FACT` token visibility via feature zeroing)
    are only exposed for atoms within `obs_radius` dependency hops of `main`.
    """
    g = ag.base
    x = np.zeros((ag.n_tok, N_ARM2_FEATS), dtype=np.float32)
    x[:, AF_BIAS] = 1.0
    main = key_token(g, goals[0])
    x[main, AF_IS_MAIN] = 1.0

    for pos, k in enumerate(goals):
        t = key_token(g, k)
        x[t, AF_IN_GOALS] += 0.25
        if x[t, AF_GOAL_POS] == 0.0:
            x[t, AF_GOAL_POS] = 1.0 - pos / max(1, len(goals))

    path = {key_token(g, k) for k in ancestors} | {main}
    for t in path:
        x[t, AF_ON_PATH] = 1.0

    # Fact visibility (full graph when obs_radius is None; local horizon in POMDP mode)
    if obs_radius is None:
        visible_facts = ag.fact_atoms
    else:
        dists = _atom_distances(ag, main, obs_radius)
        visible_facts = {a for a in ag.fact_atoms if a in dists}

    for a in visible_facts:
        x[a, AF_IS_FACT] = 1.0

    for t, h in g.hyp_head.items():
        x[t, AF_ARITY] = len(g.hyp_prem[t]) / 3.0
        x[t, AF_HEAD_MAIN] = float(h == main)
        if g.tok_type[t] == FACT:
            x[t, AF_IS_FACT] = 1.0 if h in visible_facts else 0.0

    for tac, new in legal_children.items():
        t = tactic_token(g, tac)
        x[t, AF_LEGAL] = 1.0
        if any(k in ancestors or k == goals[0] for k in new):
            x[t, AF_PRUNED] = 1.0

    # Strictly 1-step transient Lean transition feedback
    if feedback.last_tactic_tok is not None and 0 <= feedback.last_tactic_tok < ag.n_tok:
        x[feedback.last_tactic_tok, AF_LAST_TAC] = 1.0
    for ot in feedback.last_opened_toks:
        if 0 <= ot < ag.n_tok:
            x[ot, AF_LAST_OPENED] = 1.0
    if feedback.last_dead_tok is not None and 0 <= feedback.last_dead_tok < ag.n_tok:
        x[feedback.last_dead_tok, AF_LAST_DEAD] = 1.0
    if feedback.was_backtrack:
        x[:, AF_WAS_BACKTRACK] = 1.0
    if feedback.was_progress:
        x[:, AF_WAS_PROGRESS] = 1.0

    return x, main


def make_graph_tensors(ag: Arm2Graph, obs_radius: int | None = None, main_tok: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return `(tok_type_eff, etype_dense [N, N])`.

    In POMDP mode (`obs_radius is not None`), `FACT` tokens whose head atom lies
    outside `obs_radius` have their `FACT` token type masked to `ATOM` and their
    `FACT <-> ATOM` edges masked out so the network genuinely cannot peek at
    distant leaf facts through the static graph topology either!
    """
    n = ag.n_tok
    ttype = ag.tok_type.copy()
    hidden_fact_toks: set[int] = set()
    if obs_radius is not None and main_tok is not None:
        dists = _atom_distances(ag, main_tok, obs_radius)
        for tok, head_atom in ag.base.hyp_head.items():
            if ag.tok_type[tok] == FACT and head_atom not in dists:
                hidden_fact_toks.add(tok)
                ttype[tok] = ATOM

    etype = np.zeros((n, n), dtype=np.int64)
    edges = ag.edges
    if hidden_fact_toks:
        for s, d, et in edges:
            si, di, eti = int(s), int(d), int(et)
            if (si in hidden_fact_toks or di in hidden_fact_toks) and si != di:
                continue
            etype[si, di] = eti
    else:
        etype[edges[:, 0], edges[:, 1]] = edges[:, 2]
    return ttype.astype(np.int64), etype


@dataclass
class Arm2Example:
    ag: Arm2Graph
    x: np.ndarray            # [n_tok, N_ARM2_FEATS]
    ttype: np.ndarray        # [n_tok] int64
    etype: np.ndarray        # [n_tok, n_tok] int64
    main: int
    legal: np.ndarray        # [n_tok] bool
    optimal: np.ndarray      # [n_tok] bool
    atom_label: np.ndarray   # [n_tok] int8 (1 provable, 0 unprovable/dead, -1 ignore)
    depth: int = 0
    tid: str = ""


def collate_arm2(exs: list[Arm2Example], device: str = "cpu") -> dict[str, torch.Tensor]:
    B = len(exs)
    N = max(e.ag.n_tok for e in exs)
    x = torch.zeros(B, N, N_ARM2_FEATS, dtype=torch.float32)
    ttype = torch.zeros(B, N, dtype=torch.long)
    etype = torch.zeros(B, N, N, dtype=torch.long)
    tok_mask = torch.zeros(B, N, dtype=torch.bool)
    legal = torch.zeros(B, N, dtype=torch.bool)
    opt = torch.zeros(B, N, dtype=torch.bool)
    alab = torch.full((B, N), -1, dtype=torch.long)
    main = torch.zeros(B, dtype=torch.long)

    for i, e in enumerate(exs):
        n = e.ag.n_tok
        x[i, :n] = torch.from_numpy(e.x)
        ttype[i, :n] = torch.from_numpy(e.ttype)
        etype[i, :n, :n] = torch.from_numpy(e.etype)
        tok_mask[i, :n] = True
        legal[i, :n] = torch.from_numpy(e.legal)
        opt[i, :n] = torch.from_numpy(e.optimal)
        alab[i, :n] = torch.from_numpy(e.atom_label.astype(np.int64))
        main[i] = e.main
        if n < N:
            idx = torch.arange(n, N)
            etype[i, idx, idx] = E_SELF

    return {
        "x": x.to(device),
        "ttype": ttype.to(device),
        "etype": etype.to(device),
        "tok_mask": tok_mask.to(device),
        "legal": legal.to(device),
        "optimal": opt.to(device),
        "atom_label": alab.to(device),
        "main": main.to(device),
    }


# ---------------------------------------------------------------------------
# Shared Prelude, Readout, and BPD Visit-Decoupled Low-Rank Residual Adapter
# ---------------------------------------------------------------------------

class TokenPrelude(nn.Module):
    """0-hop token-local prelude embedding so `K` core loops == exact `K` graph hops."""
    def __init__(self, d: int, use_mlp: bool = True):
        super().__init__()
        self.feat = nn.Linear(N_ARM2_FEATS, d)
        self.ttype = nn.Embedding(N_TOK_TYPES, d)
        self.norm1 = RMSNorm(d)
        self.mlp = SwiGLU(d, mult=2.0) if use_mlp else None
        self.norm2 = RMSNorm(d) if use_mlp else None

    def forward(self, x: torch.Tensor, ttype: torch.Tensor) -> torch.Tensor:
        h = self.norm1(self.feat(x) + self.ttype(ttype))
        if self.mlp is not None:
            h = self.norm2(h + self.mlp(h))
        return h


class GraphReadout(nn.Module):
    """Exact rank-`head_rank` readout bottleneck (`im(P_head)` vs `ker(P_head)` dark fiber)
    with exact linear final candidate layer `cand_linear` for BPD null-space updates.
    """
    def __init__(self, d: int, head_rank: int = 16):
        super().__init__()
        self.d = d
        self.head_rank = head_rank
        self.norm = RMSNorm(d)
        self.head_proj = nn.Linear(d, head_rank, bias=False)
        self.pair_mlp = nn.Sequential(
            nn.Linear(3 * head_rank, 2 * head_rank),
            nn.SiLU(),
        )
        self.cand_linear = nn.Linear(5 * head_rank, 1)
        self.atom_linear = nn.Linear(head_rank, 1)

    def forward(
        self,
        s: torch.Tensor,
        main: torch.Tensor,
        legal: torch.Tensor,
        *,
        return_phi: bool = False,
    ) -> dict[str, torch.Tensor]:
        h = self.norm(s)
        p = self.head_proj(h)  # [B, N, r]
        B = p.shape[0]
        p_main = p[torch.arange(B, device=p.device), main][:, None].expand_as(p)
        pair_raw = torch.cat([p, p_main, p * p_main], dim=-1)  # [B, N, 3*r]
        pair_nl = self.pair_mlp(pair_raw)                      # [B, N, 2*r]
        phi = torch.cat([pair_raw, pair_nl], dim=-1)           # [B, N, 5*r]
        raw_logits = self.cand_linear(phi).squeeze(-1).float()
        logits = raw_logits.masked_fill(~legal, -1e4)
        atom = self.atom_linear(p).squeeze(-1).float()
        out = {"logits": logits, "raw_logits": raw_logits, "atom": atom}
        if return_phi:
            out["cand_phi"] = phi
        return out


class VisitDecoupledAdapter(nn.Module):
    """Tiny low-rank residual adapter applied selectively by loop index (BPD visit decoupling).

    mode:
      - 'late_only': active only for loop r >= K // 2
      - 'early_only': active only for loop r < K // 2
      - 'shared_all': active on all loops 0 <= r < K
    """
    def __init__(self, d: int, rank: int = 8, mode: str = "late_only"):
        super().__init__()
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


@dataclass
class SteeringSpec:
    """LSA sphere-preserving steering configuration injected at loop `loop_idx`.

    If `fiber_head_weight` is provided, performs an exact fiber-preserving rotation
    within `ker(P_head)` (`s_obs + sphere_preserving_patch(s_dark, dir, c)`), which
    simultaneously preserves ||s||_2 AND leaves P_head(s) identically invariant!
    """
    direction: torch.Tensor      # [D] or broadcastable
    chord_frac: float = 0.25
    loop_idx: int | None = None  # defaults to K // 2
    pure_radial: bool = False
    fiber_head_weight: torch.Tensor | None = None


# ---------------------------------------------------------------------------
# Architecture 1: Flat-4L (4 untied SandwichBlocks, max 4 graph hops)
# ---------------------------------------------------------------------------

class Flat4LNet(nn.Module):
    name = "Flat-4L"

    def __init__(self, d: int = 56, heads: int = 4, layers: int = 4, head_rank: int = 16):
        super().__init__()
        self.d = d
        self.layers = layers
        self.prelude = TokenPrelude(d, use_mlp=False)
        self.blocks = nn.ModuleList(
            SandwichBlock(d, heads, edge_types=N_EDGE_TYPES, exec_depth=layers)
            for _ in range(layers)
        )
        self.readout = GraphReadout(d, head_rank=head_rank)

    def make_core_mask(self, etype: torch.Tensor) -> list[torch.Tensor]:
        onehot = F.one_hot(etype, N_EDGE_TYPES).float()
        nonedge = etype == 0
        return [blk.attn.make_edge_bias(onehot, nonedge) for blk in self.blocks]

    def forward(
        self,
        b: dict[str, torch.Tensor],
        *,
        K: int = 4,
        prev_carry: torch.Tensor | None = None,
        radial_scale: float = 1.0,
        steer: SteeringSpec | None = None,
        visit_adapter: VisitDecoupledAdapter | None = None,
        zero_carry: bool = False,
        record_loop_acts: bool = False,
        return_phi: bool = False,
        precomputed_mask: list[torch.Tensor] | None = None,
    ) -> dict:
        x = self.prelude(b["x"], b["ttype"])
        if precomputed_mask is None:
            onehot = F.one_hot(b["etype"], N_EDGE_TYPES).to(x.dtype)
            nonedge = b["etype"] == 0
        acts = []
        for idx, blk in enumerate(self.blocks):
            mask = precomputed_mask[idx] if precomputed_mask is not None else blk.attn.make_edge_bias(onehot, nonedge)
            if record_loop_acts:
                acts.append(x.detach())
            x = blk(x, attn_mask=mask)
        ro = self.readout(x, b["main"], b["legal"], return_phi=return_phi)
        ro["state"] = x
        ro["carry"] = None
        ro["steps"] = self.layers
        if record_loop_acts:
            ro["loop_acts"] = acts
        return ro


# ---------------------------------------------------------------------------
# Architecture 2 & 3: Reset-Loop-v3 & Naive-WarmStart-Carry
# ---------------------------------------------------------------------------

class ResetLoopV3Net(nn.Module):
    name = "Reset-Loop-v3"

    def __init__(self, d: int = 84, heads: int = 4, head_rank: int = 16, warm_start: bool = False):
        super().__init__()
        self.d = d
        self.warm_start = warm_start
        if warm_start:
            self.name = "Naive-WarmStart-Carry"
        self.prelude = TokenPrelude(d, use_mlp=True)
        # Identity-centered contractive init (||W_s||_2 ~= 0.75 < 1.0, ||W_e||_2 ~= 0.50):
        # preserves strict contraction while preventing Haar-random basis spinning across loops!
        self.adapter = ContractiveAdapter(d, ws_init_scale=0.75, we_init_scale=0.50)
        with torch.no_grad():
            eye = torch.eye(d)
            self.adapter.weight[:, :d].copy_(0.75 * eye + 0.02 * torch.randn(d, d))
            self.adapter.weight[:, d:].copy_(0.50 * eye + 0.02 * torch.randn(d, d))
        self.core = SandwichBlock(d, heads, edge_types=N_EDGE_TYPES, exec_depth=6)
        self.readout = GraphReadout(d, head_rank=head_rank)

    def make_core_mask(self, etype: torch.Tensor) -> torch.Tensor:
        onehot = F.one_hot(etype, N_EDGE_TYPES).float()
        return self.core.attn.make_edge_bias(onehot, etype == 0)

    def _run_core(
        self,
        e_eff: torch.Tensor,
        s0: torch.Tensor,
        etype: torch.Tensor,
        K: int,
        *,
        radial_scale: float = 1.0,
        steer: SteeringSpec | None = None,
        visit_adapter: VisitDecoupledAdapter | None = None,
        record_loop_acts: bool = False,
        precomputed_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], dict]:
        if precomputed_mask is not None:
            mask = precomputed_mask
        else:
            onehot = F.one_hot(etype, N_EDGE_TYPES).to(e_eff.dtype)
            nonedge = etype == 0
            mask = self.core.attn.make_edge_bias(onehot, nonedge)

        s = s0
        acts: list[torch.Tensor] = []
        steer_stats: dict = {}
        inject_at = None
        if steer is not None:
            inject_at = steer.loop_idx if steer.loop_idx is not None else max(0, K // 2 - 1)

        for r in range(K):
            a = self.adapter(s, e_eff, radial_scale=radial_scale)
            if record_loop_acts:
                acts.append(a.detach())
            s = self.core(a, attn_mask=mask)
            if visit_adapter is not None:
                s = visit_adapter(s, r, K)
            if steer is not None and r == inject_at:
                if steer.pure_radial:
                    s = s * (1.0 + float(steer.chord_frac))
                    steer_stats = {"mode": "pure_radial", "chord_frac": float(steer.chord_frac)}
                elif steer.fiber_head_weight is not None:
                    r_orig = s.norm(dim=-1)
                    s_obs, s_dark = split_head_fiber(s, steer.fiber_head_weight.to(s.device, dtype=s.dtype))
                    s_dark_new, st = sphere_preserving_patch(
                        s_dark, steer.direction.to(s.device, dtype=s.dtype), steer.chord_frac
                    )
                    s_new = s_obs + s_dark_new
                    rad_err = float(((s_new.norm(dim=-1) - r_orig).abs() / r_orig.clamp(min=1e-8)).max().item())
                    steer_stats = {"radius_rel_err": rad_err, "mean_chord_frac": st["mean_chord_frac"], "fiber_preserved": True}
                    s = s_new
                else:
                    s, steer_stats = sphere_preserving_patch(
                        s, steer.direction.to(s.device, dtype=s.dtype), steer.chord_frac
                    )
        return s, acts, steer_stats

    def forward(
        self,
        b: dict[str, torch.Tensor],
        *,
        K: int = 8,
        prev_carry: torch.Tensor | None = None,
        radial_scale: float = 1.0,
        steer: SteeringSpec | None = None,
        visit_adapter: VisitDecoupledAdapter | None = None,
        zero_carry: bool = False,
        record_loop_acts: bool = False,
        return_phi: bool = False,
        precomputed_mask: torch.Tensor | None = None,
    ) -> dict:
        e = self.prelude(b["x"], b["ttype"])
        if self.warm_start and prev_carry is not None and not zero_carry:
            # Huginn Probe 5 test: warm-start s_0 from detached previous step state
            s0 = prev_carry.detach()
        else:
            s0 = torch.zeros_like(e)
        s, acts, steer_stats = self._run_core(
            e, s0, b["etype"], K,
            radial_scale=radial_scale,
            steer=steer,
            visit_adapter=visit_adapter,
            record_loop_acts=record_loop_acts,
            precomputed_mask=precomputed_mask,
        )
        ro = self.readout(s, b["main"], b["legal"], return_phi=return_phi)
        ro["state"] = s
        ro["carry"] = s.detach() if self.warm_start else None
        ro["steps"] = K
        if steer_stats:
            ro["steer_stats"] = steer_stats
        if record_loop_acts:
            ro["loop_acts"] = acts
        return ro


# ---------------------------------------------------------------------------
# Architecture 4: Protected-CrossStep-Carry (LCGRT-v3-Carry)
# ---------------------------------------------------------------------------

class LCGRTv3CarryNet(ResetLoopV3Net):
    """Protected near-unitary cross-step persistent memory register `m_step`.

    Update across proof steps:
        trans = x[..., -N_TRANS_FEATS:]
        u     = cat([m_prev, h_prev, trans], dim=-1)
        g     = sigmoid(carry_gate(u))            # bias init -2.5 -> (1-g) ~ 0.92
        w     = tanh(carry_write(u))              # bounded write candidate
        m_new = (1 - g) * m_prev + g * w          # protected near-unitary carry

    Read inside K inner loops:
        e_eff = e + carry_read(m_new)
        a_r   = W_s s_r + W_e e_eff               # injected via W_e, NEVER erased by W_s!
    """
    name = "LCGRT-v3-Carry"

    def __init__(self, d: int = 76, heads: int = 4, head_rank: int = 16):
        super().__init__(d=d, heads=heads, head_rank=head_rank, warm_start=False)
        self.name = "LCGRT-v3-Carry"
        in_dim = 2 * d + N_TRANS_FEATS
        self.carry_gate = nn.Linear(in_dim, d)
        self.carry_write = nn.Linear(in_dim, d)
        self.carry_read = nn.Linear(d, d, bias=False)
        # Initialize gate bias negatively so untouched tokens preserve m_{step-1} with (1-g) ~ 0.92
        with torch.no_grad():
            nn.init.constant_(self.carry_gate.bias, -2.5)
            nn.init.normal_(self.carry_read.weight, std=0.05)

    def update_carry(
        self,
        m_prev: torch.Tensor | None,
        h_prev: torch.Tensor | None,
        x_cur: torch.Tensor,
        *,
        zero_carry: bool = False,
    ) -> tuple[torch.Tensor, dict]:
        B, N, _ = x_cur.shape
        if zero_carry:
            z = torch.zeros(B, N, self.d, dtype=x_cur.dtype, device=x_cur.device)
            return z, {"mean_keep_gate_non_dead": 0.0, "mean_write_gate_dead": 0.0}
        if m_prev is None:
            m_prev = torch.zeros(B, N, self.d, dtype=x_cur.dtype, device=x_cur.device)
        if h_prev is None:
            h_prev = torch.zeros(B, N, self.d, dtype=x_cur.dtype, device=x_cur.device)
        trans = x_cur[..., -N_TRANS_FEATS:]
        u = torch.cat([m_prev, h_prev, trans], dim=-1)
        g = torch.sigmoid(self.carry_gate(u))
        w = torch.tanh(self.carry_write(u))
        m_new = (1.0 - g) * m_prev + g * w

        with torch.no_grad():
            dead_mask = x_cur[..., AF_LAST_DEAD] > 0.5
            non_dead = ~dead_mask
            keep_non_dead = float((1.0 - g[non_dead]).mean().item()) if non_dead.any() else 1.0
            write_dead = float(g[dead_mask].mean().item()) if dead_mask.any() else 0.0
        return m_new, {"mean_keep_gate_non_dead": keep_non_dead, "mean_write_gate_dead": write_dead}

    def forward(
        self,
        b: dict[str, torch.Tensor],
        *,
        K: int = 8,
        prev_carry: tuple[torch.Tensor, torch.Tensor] | None = None,
        radial_scale: float = 1.0,
        steer: SteeringSpec | None = None,
        visit_adapter: VisitDecoupledAdapter | None = None,
        zero_carry: bool = False,
        record_loop_acts: bool = False,
        return_phi: bool = False,
        precomputed_mask: torch.Tensor | None = None,
    ) -> dict:
        e = self.prelude(b["x"], b["ttype"])
        m_prev, h_prev = (prev_carry if prev_carry is not None else (None, None))
        # Update carry only when either we have a previous step OR non-zero transition feedback
        has_trans = bool((b["x"][..., -N_TRANS_FEATS:].abs().sum() > 0).item())
        if prev_carry is not None or has_trans:
            m_step, gate_stats = self.update_carry(m_prev, h_prev, b["x"], zero_carry=zero_carry)
        else:
            m_step = torch.zeros_like(e)
            gate_stats = {"mean_keep_gate_non_dead": 1.0, "mean_write_gate_dead": 0.0}

        if zero_carry:
            e_eff = e
        else:
            e_eff = e + self.carry_read(m_step)

        s0 = torch.zeros_like(e)
        s, acts, steer_stats = self._run_core(
            e_eff, s0, b["etype"], K,
            radial_scale=radial_scale,
            steer=steer,
            visit_adapter=visit_adapter,
            record_loop_acts=record_loop_acts,
            precomputed_mask=precomputed_mask,
        )
        ro = self.readout(s, b["main"], b["legal"], return_phi=return_phi)
        ro["state"] = s
        ro["carry"] = (m_step, s)
        ro["carry_detached"] = (m_step.detach(), s.detach())
        ro["gate_stats"] = gate_stats
        ro["steps"] = K
        if steer_stats:
            ro["steer_stats"] = steer_stats
        if record_loop_acts:
            ro["loop_acts"] = acts
        return ro


def build_model(arch: str) -> nn.Module:
    """Factory returning param-matched (~157k-164k) Arm 2 models."""
    if arch == "Flat-4L":
        return Flat4LNet(d=56, heads=4, layers=4, head_rank=16)
    if arch == "Reset-Loop-v3":
        return ResetLoopV3Net(d=88, heads=4, head_rank=16, warm_start=False)
    if arch == "Naive-WarmStart-Carry":
        return ResetLoopV3Net(d=88, heads=4, head_rank=16, warm_start=True)
    if arch == "LCGRT-v3-Carry":
        return LCGRTv3CarryNet(d=80, heads=4, head_rank=16)
    raise ValueError(f"Unknown arch: {arch}")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())

"""Structured equality-transport reasoners: LCGRT-v3-Loop, Flat-Matched, and Legacy-Loop.

All three models share the exact same 23-token structured graph representation over
(CLS, current word tokens [8], target word tokens [8], 6 pair-equation tokens)
with public syntactic edge-type biases, exact S4+orientation train-only symmetry
augmentation, and factored move-ranking + remaining-distance heads.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lcgrt_v3.common import ContractiveAdapter, LegacyPreLNBlock, SandwichBlock
from ppt_gym.equality_suite import ALPHABET, RULE_COUNT, Move, neighbors
from .dataset import MAX_WORD_LEN, StepFrame

CHAR2ID = {c: i for i, c in enumerate(ALPHABET)}
PAD_CHAR = 4
NONE_BIGRAM = 16
SEQ_LEN = 1 + MAX_WORD_LEN + MAX_WORD_LEN + RULE_COUNT  # 1 + 8 + 8 + 6 = 23
EDGE_TYPES = 8
MAX_CANDS = 32  # upper bound on neighbors(word, 6 rules) for len <= 8
MOVE_PROJ_DIM = 16
MOVE_FEAT_DIM = 128


def _bigram_id(c0: str, c1: str) -> int:
    return CHAR2ID[c0] * 4 + CHAR2ID[c1]


def encode_single_state(
    curr: str,
    goal: str,
    equations: tuple[tuple[str, str], ...],
    cands: tuple[Move, ...] | None = None,
) -> dict[str, np.ndarray]:
    """Encode a single public equality-transport state into compact structured numpy arrays."""
    L = len(curr)
    assert L == len(goal) and 6 <= L <= MAX_WORD_LEN
    if cands is None:
        cands = neighbors(curr, equations)

    curr_chars = np.full(MAX_WORD_LEN, PAD_CHAR, dtype=np.int64)
    goal_chars = np.full(MAX_WORD_LEN, PAD_CHAR, dtype=np.int64)
    curr_rbg = np.full(MAX_WORD_LEN, NONE_BIGRAM, dtype=np.int64)
    curr_lbg = np.full(MAX_WORD_LEN, NONE_BIGRAM, dtype=np.int64)
    goal_rbg = np.full(MAX_WORD_LEN, NONE_BIGRAM, dtype=np.int64)
    goal_lbg = np.full(MAX_WORD_LEN, NONE_BIGRAM, dtype=np.int64)
    match_flags = np.full(MAX_WORD_LEN, 2, dtype=np.int64)  # 0=mismatch, 1=match, 2=pad

    hamming = 0
    for p in range(L):
        curr_chars[p] = CHAR2ID[curr[p]]
        goal_chars[p] = CHAR2ID[goal[p]]
        m = int(curr[p] == goal[p])
        match_flags[p] = m
        hamming += 1 - m
    for p in range(L - 1):
        cb = _bigram_id(curr[p], curr[p + 1])
        gb = _bigram_id(goal[p], goal[p + 1])
        curr_rbg[p] = cb
        curr_lbg[p + 1] = cb
        goal_rbg[p] = gb
        goal_lbg[p + 1] = gb

    rule_chars = np.zeros((RULE_COUNT, 4), dtype=np.int64)  # l0, l1, r0, r1
    rule_bgs = np.zeros((RULE_COUNT, 2), dtype=np.int64)  # lbg, rbg
    rule_bg_sets: list[set[str]] = []
    rule_char_sets: list[set[str]] = []
    for r, (lhs, rhs) in enumerate(equations):
        rule_chars[r, 0] = CHAR2ID[lhs[0]]
        rule_chars[r, 1] = CHAR2ID[lhs[1]]
        rule_chars[r, 2] = CHAR2ID[rhs[0]]
        rule_chars[r, 3] = CHAR2ID[rhs[1]]
        rule_bgs[r, 0] = _bigram_id(lhs[0], lhs[1])
        rule_bgs[r, 1] = _bigram_id(rhs[0], rhs[1])
        rule_bg_sets.append({lhs, rhs})
        rule_char_sets.append(set(lhs + rhs))

    # Compact public syntactic edge-type graph [23, 23] uint8
    valid = np.ones(SEQ_LEN, dtype=bool)
    for p in range(L, MAX_WORD_LEN):
        valid[1 + p] = False
        valid[9 + p] = False
    nonedge = ~(valid[:, None] & valid[None, :])

    edge_idx = np.full((SEQ_LEN, SEQ_LEN), 7, dtype=np.uint8)
    edge_idx[0, :] = 6
    edge_idx[:, 0] = 6
    for p in range(L - 1):
        edge_idx[1 + p, 1 + p + 1] = 1
        edge_idx[1 + p + 1, 1 + p] = 1
        edge_idx[9 + p, 9 + p + 1] = 1
        edge_idx[9 + p + 1, 9 + p] = 1
    for p in range(L):
        edge_idx[1 + p, 9 + p] = 2
        edge_idx[9 + p, 1 + p] = 2
    for r1 in range(RULE_COUNT):
        for r2 in range(r1 + 1, RULE_COUNT):
            if (rule_bg_sets[r1] & rule_bg_sets[r2]) or (rule_char_sets[r1] & rule_char_sets[r2]):
                edge_idx[17 + r1, 17 + r2] = 5
                edge_idx[17 + r2, 17 + r1] = 5
    for p in range(L - 1):
        cb_str = curr[p : p + 2]
        gb_str = goal[p : p + 2]
        for r in range(RULE_COUNT):
            if cb_str in rule_bg_sets[r]:
                edge_idx[1 + p, 17 + r] = 3
                edge_idx[17 + r, 1 + p] = 3
                edge_idx[1 + p + 1, 17 + r] = 3
                edge_idx[17 + r, 1 + p + 1] = 3
            if gb_str in rule_bg_sets[r]:
                edge_idx[9 + p, 17 + r] = 4
                edge_idx[17 + r, 9 + p] = 4
                edge_idx[9 + p + 1, 17 + r] = 4
                edge_idx[17 + r, 9 + p + 1] = 4
    np.fill_diagonal(edge_idx, 0)

    # Candidate move descriptors (direction + local match indicators + position)
    n_cands = min(len(cands), MAX_CANDS)
    cand_pos = np.zeros(MAX_CANDS, dtype=np.int64)
    cand_rule = np.zeros(MAX_CANDS, dtype=np.int64)
    cand_local = np.zeros((MAX_CANDS, 7), dtype=np.float32)
    cand_mask = np.zeros(MAX_CANDS, dtype=bool)
    denom_pos = float(max(1, L - 2))
    for i in range(n_cands):
        m = cands[i]
        p = m.position
        cand_pos[i] = p
        cand_rule[i] = m.rule
        cand_mask[i] = True
        old_m0 = float(curr[p] == goal[p])
        old_m1 = float(curr[p + 1] == goal[p + 1])
        new_m0 = float(m.next_word[p] == goal[p])
        new_m1 = float(m.next_word[p + 1] == goal[p + 1])
        cand_local[i, 0] = 0.0 if m.reverse else 1.0
        cand_local[i, 1] = 1.0 if m.reverse else 0.0
        cand_local[i, 2] = old_m0
        cand_local[i, 3] = old_m1
        cand_local[i, 4] = new_m0
        cand_local[i, 5] = new_m1
        cand_local[i, 6] = p / denom_pos

    return {
        "word_len_idx": np.int64(L - 6),
        "hamming": np.int64(min(MAX_WORD_LEN, hamming)),
        "curr_chars": curr_chars,
        "goal_chars": goal_chars,
        "curr_rbg": curr_rbg,
        "curr_lbg": curr_lbg,
        "goal_rbg": goal_rbg,
        "goal_lbg": goal_lbg,
        "match_flags": match_flags,
        "rule_chars": rule_chars,
        "rule_bgs": rule_bgs,
        "edge_idx": edge_idx,
        "nonedge": nonedge,
        "cand_pos": cand_pos,
        "cand_rule": cand_rule,
        "cand_local": cand_local,
        "cand_mask": cand_mask,
    }


def collate_frames(frames: list[StepFrame]) -> dict[str, torch.Tensor]:
    """Pre-encode StepFrames into compact contiguous CPU tensors."""
    encoded = [encode_single_state(f.current_word, f.goal_word, f.equations, f.candidates) for f in frames]
    out: dict[str, torch.Tensor] = {}
    for k in encoded[0]:
        arr = np.stack([e[k] for e in encoded], axis=0)
        out[k] = torch.from_numpy(arr)

    N = len(frames)
    teacher_idx = torch.tensor([f.teacher_idx for f in frames], dtype=torch.long)
    rem_dist = torch.tensor([float(f.rem_dist) for f in frames], dtype=torch.float32)
    total_dist = torch.tensor([int(f.total_dist) for f in frames], dtype=torch.long)
    opt_mask = torch.zeros((N, MAX_CANDS), dtype=torch.bool)
    for i, f in enumerate(frames):
        for idx in f.optimal_indices:
            if idx < MAX_CANDS:
                opt_mask[i, idx] = True
    out["teacher_idx"] = teacher_idx
    out["rem_dist"] = rem_dist
    out["total_dist"] = total_dist
    out["opt_mask"] = opt_mask
    return out


def slice_batch(tensors: dict[str, torch.Tensor], idx: torch.Tensor) -> dict[str, torch.Tensor]:
    return {k: v[idx] for k, v in tensors.items()}


def augment_batch_symmetry(batch: dict[str, torch.Tensor], rng: np.random.Generator) -> dict[str, torch.Tensor]:
    """Apply exact public grammar symmetries (S4 letter renaming + 2^6 rule orientation flips).

    Strictly train-only; preserves all distances, optimal moves, match flags, and syntactic edges.
    """
    b = dict(batch)
    perm = rng.permutation(4)
    perm5 = torch.tensor([int(perm[0]), int(perm[1]), int(perm[2]), int(perm[3]), 4], dtype=torch.long)
    perm_bg_list = [int(perm[c0] * 4 + perm[c1]) for c0 in range(4) for c1 in range(4)] + [NONE_BIGRAM]
    perm_bg = torch.tensor(perm_bg_list, dtype=torch.long)

    b["curr_chars"] = perm5[b["curr_chars"]]
    b["goal_chars"] = perm5[b["goal_chars"]]
    b["curr_rbg"] = perm_bg[b["curr_rbg"]]
    b["curr_lbg"] = perm_bg[b["curr_lbg"]]
    b["goal_rbg"] = perm_bg[b["goal_rbg"]]
    b["goal_lbg"] = perm_bg[b["goal_lbg"]]
    rc = perm5[b["rule_chars"]].clone()
    rb = perm_bg[b["rule_bgs"]].clone()

    # Random orientation flip per rule (lhs <-> rhs) + matching candidate direction swap
    flips = torch.from_numpy(rng.integers(0, 2, size=RULE_COUNT).astype(bool))
    if flips.any():
        rc_swapped = torch.cat([rc[:, :, 2:4], rc[:, :, 0:2]], dim=-1)
        rb_swapped = torch.flip(rb, dims=[-1])
        rc = torch.where(flips[None, :, None], rc_swapped, rc)
        rb = torch.where(flips[None, :, None], rb_swapped, rb)
        cl = b["cand_local"].clone()
        cand_flipped = flips[b["cand_rule"]] & b["cand_mask"]  # [B, M]
        d0 = cl[:, :, 0].clone()
        d1 = cl[:, :, 1].clone()
        cl[:, :, 0] = torch.where(cand_flipped, d1, d0)
        cl[:, :, 1] = torch.where(cand_flipped, d0, d1)
        b["cand_local"] = cl

    b["rule_chars"] = rc
    b["rule_bgs"] = rb
    return b


def state_to_batch(
    curr: str,
    goal: str,
    equations: tuple[tuple[str, str], ...],
    cands: tuple[Move, ...] | None = None,
) -> dict[str, torch.Tensor]:
    enc = encode_single_state(curr, goal, equations, cands)
    return {k: torch.from_numpy(np.asarray(v))[None] for k, v in enc.items()}


def _edge_onehot(batch: dict[str, torch.Tensor]) -> torch.Tensor:
    return F.one_hot(batch["edge_idx"].long(), num_classes=EDGE_TYPES).float()


class EqTokenEncoder(nn.Module):
    """Builds the 23-token structured input embeddings [B, 23, d_model] (order-invariant over rules)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        self.role_emb = nn.Embedding(4, d_model)
        self.char_emb = nn.Embedding(5, d_model)
        self.pos_emb = nn.Embedding(MAX_WORD_LEN, d_model)
        self.match_emb = nn.Embedding(3, d_model)
        self.len_emb = nn.Embedding(5, d_model)
        self.hamming_emb = nn.Embedding(MAX_WORD_LEN + 1, d_model)
        self.rbg_emb = nn.Embedding(17, d_model)
        self.lbg_emb = nn.Embedding(17, d_model)
        self.rule_l0 = nn.Embedding(4, d_model)
        self.rule_l1 = nn.Embedding(4, d_model)
        self.rule_r0 = nn.Embedding(4, d_model)
        self.rule_r1 = nn.Embedding(4, d_model)
        self.rule_lbg = nn.Embedding(16, d_model)
        self.rule_rbg = nn.Embedding(16, d_model)
        self.in_norm = nn.LayerNorm(d_model)
        self.register_buffer("pos_ids", torch.arange(MAX_WORD_LEN, dtype=torch.long), persistent=False)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        len_e = self.len_emb(batch["word_len_idx"].clamp(0, 4))

        cls_tok = (
            self.role_emb.weight[0][None, :]
            + len_e
            + self.hamming_emb(batch["hamming"].clamp(0, MAX_WORD_LEN))
        ).unsqueeze(1)

        pos_e = self.pos_emb(self.pos_ids)[None, :, :]
        match_e = self.match_emb(batch["match_flags"])

        curr_tok = (
            self.role_emb.weight[1][None, None, :]
            + self.char_emb(batch["curr_chars"])
            + pos_e
            + match_e
            + len_e[:, None, :]
            + self.rbg_emb(batch["curr_rbg"])
            + self.lbg_emb(batch["curr_lbg"])
        )

        goal_tok = (
            self.role_emb.weight[2][None, None, :]
            + self.char_emb(batch["goal_chars"])
            + pos_e
            + match_e
            + len_e[:, None, :]
            + self.rbg_emb(batch["goal_rbg"])
            + self.lbg_emb(batch["goal_lbg"])
        )

        rc = batch["rule_chars"]
        rb = batch["rule_bgs"]
        rule_tok = (
            self.role_emb.weight[3][None, None, :]
            + self.rule_l0(rc[:, :, 0])
            + self.rule_l1(rc[:, :, 1])
            + self.rule_r0(rc[:, :, 2])
            + self.rule_r1(rc[:, :, 3])
            + self.rule_lbg(rb[:, :, 0])
            + self.rule_rbg(rb[:, :, 1])
        )

        x = torch.cat([cls_tok, curr_tok, goal_tok, rule_tok], dim=1)
        return self.in_norm(x)


class EqReadoutHead(nn.Module):
    """Factored candidate-move scoring head + remaining-distance value head.

    Exposes:
      - `head_readout_matrix()` of shape [17, d_model] (exact linear readout from token space)
        for `split_head_fiber` observable vs dark-fiber decomposition.
      - `move_out` (nn.Linear(128, 1)) as the exact linear readout target for BPD null-space updates.
    """

    def __init__(self, d_model: int, move_proj_dim: int = MOVE_PROJ_DIM, move_feat_dim: int = MOVE_FEAT_DIM):
        super().__init__()
        self.move_proj = nn.Linear(d_model, move_proj_dim, bias=False)
        self.val_head = nn.Linear(d_model, 1, bias=True)
        raw_dim = 6 * move_proj_dim + 7  # 96 + 7 = 103
        self.move_enc = nn.Sequential(
            nn.Linear(raw_dim, move_feat_dim),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.LayerNorm(move_feat_dim),
        )
        self.move_out = nn.Linear(move_feat_dim, 1, bias=True)

    def head_readout_matrix(self) -> torch.Tensor:
        return torch.cat([self.move_proj.weight, self.val_head.weight], dim=0)

    def forward(
        self,
        h: torch.Tensor,
        batch: dict[str, torch.Tensor],
        *,
        return_move_feats: bool = False,
    ) -> dict[str, torch.Tensor]:
        B = h.shape[0]
        dist_pred = self.val_head(h[:, 0]).squeeze(-1)

        p_tok = self.move_proj(h)  # [B, 23, 16]
        M = batch["cand_pos"].shape[1]
        b_idx = torch.arange(B, device=h.device)[:, None].expand(B, M)
        pos = batch["cand_pos"]
        rule = batch["cand_rule"]

        p_cls = p_tok[:, 0:1, :].expand(B, M, -1)
        p_c0 = p_tok[b_idx, 1 + pos]
        p_c1 = p_tok[b_idx, 2 + pos]
        p_g0 = p_tok[b_idx, 9 + pos]
        p_g1 = p_tok[b_idx, 10 + pos]
        p_r = p_tok[b_idx, 17 + rule]

        cl = batch["cand_local"]
        if self.training:
            # Drop local match indicators 35% of the time during training so the looped core
            # cannot rely on a 1-step Hamming shortcut and learns multi-hop rewrite propagation.
            drop = (torch.rand((B, 1, 1), device=h.device) < 0.35).float()
            cl = cl.clone()
            cl[:, :, 2:6] = cl[:, :, 2:6] * (1.0 - drop)

        raw_m = torch.cat([p_cls, p_c0, p_c1, p_g0, p_g1, p_r, cl], dim=-1)
        move_feats = self.move_enc(raw_m)
        logits = self.move_out(move_feats).squeeze(-1)
        logits = logits.masked_fill(~batch["cand_mask"], -1e9)

        out = {"move_logits": logits, "dist_pred": dist_pred}
        if return_move_feats:
            out["move_feats"] = move_feats
        return out


class LCGRTv3Loop(nn.Module):
    """LSA-principled looped reasoner: Prelude -> ContractiveAdapter + Tied Sandwich Core x K -> Coda."""

    def __init__(self, d_model: int = 68, heads: int = 4, exec_depth: int = 8):
        super().__init__()
        self.arch_name = "LCGRT-v3-Loop"
        self.d_model = d_model
        self.encoder = EqTokenEncoder(d_model)
        self.prelude = SandwichBlock(d_model, heads, edge_types=EDGE_TYPES, exec_depth=exec_depth)
        self.adapter = ContractiveAdapter(d_model, ws_init_scale=0.80, we_init_scale=0.80)
        self.core = SandwichBlock(d_model, heads, edge_types=EDGE_TYPES, exec_depth=exec_depth)
        self.coda = SandwichBlock(d_model, heads, edge_types=EDGE_TYPES, exec_depth=exec_depth)
        self.readout = EqReadoutHead(d_model)

    def head_readout_matrix(self) -> torch.Tensor:
        return self.readout.head_readout_matrix()

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        *,
        K: int = 6,
        radial_scale: float = 1.0,
        init_state: torch.Tensor | None = None,
        patch_fn: Callable[[int, torch.Tensor], torch.Tensor] | None = None,
        return_trace: bool = False,
        return_move_feats: bool = False,
    ) -> dict[str, torch.Tensor]:
        x = self.encoder(batch)
        eo = _edge_onehot(batch)
        ne = batch["nonedge"]
        m_pre = self.prelude.attn.make_edge_bias(eo, ne)
        m_core = self.core.attn.make_edge_bias(eo, ne)
        m_coda = self.coda.attn.make_edge_bias(eo, ne)

        e = self.prelude(x, attn_mask=m_pre)
        s = torch.zeros_like(e) if init_state is None else init_state.to(e.device, dtype=e.dtype)

        loop_states: list[torch.Tensor] = []
        loop_norms: list[float] = []
        for r in range(1, K + 1):
            u = self.adapter(s, e, radial_scale=radial_scale)
            s = self.core(u, attn_mask=m_core)
            if patch_fn is not None:
                s = patch_fn(r, s)
            if return_trace:
                loop_states.append(s.detach())
                loop_norms.append(float(s.detach().float().norm(dim=-1).mean().item()))

        h = self.coda(s, attn_mask=m_coda)
        out = self.readout(h, batch, return_move_feats=return_move_feats)
        if return_trace:
            out["prelude_e"] = e.detach()
            out["loop_states"] = loop_states
            out["loop_norms"] = loop_norms
            out["coda_h"] = h.detach()
        return out


class FlatMatched(nn.Module):
    """Parameter-matched untied stack of 4 SandwichBlocks (no recurrence)."""

    def __init__(self, d_model: int = 60, heads: int = 4, n_layers: int = 4, exec_depth: int = 8):
        super().__init__()
        self.arch_name = "Flat-Matched"
        self.d_model = d_model
        self.encoder = EqTokenEncoder(d_model)
        self.blocks = nn.ModuleList(
            [SandwichBlock(d_model, heads, edge_types=EDGE_TYPES, exec_depth=exec_depth) for _ in range(n_layers)]
        )
        self.readout = EqReadoutHead(d_model)

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        *,
        K: int = 6,
        return_trace: bool = False,
        return_move_feats: bool = False,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        del K, kwargs
        x = self.encoder(batch)
        eo = _edge_onehot(batch)
        ne = batch["nonedge"]
        for blk in self.blocks:
            mask = blk.attn.make_edge_bias(eo, ne)
            x = blk(x, attn_mask=mask)
        out = self.readout(x, batch, return_move_feats=return_move_feats)
        if return_trace:
            out["coda_h"] = x.detach()
        return out


class LegacyLoop(nn.Module):
    """Reproduces c3/RLT pre-LN LegacyPreLNBlock with unnormalized additive `x = blk(x + x0)`."""

    def __init__(self, d_model: int = 68, heads: int = 4):
        super().__init__()
        self.arch_name = "Legacy-Loop"
        self.d_model = d_model
        self.encoder = EqTokenEncoder(d_model)
        self.prelude = LegacyPreLNBlock(d_model, heads, edge_types=EDGE_TYPES)
        self.core = LegacyPreLNBlock(d_model, heads, edge_types=EDGE_TYPES)
        self.coda = LegacyPreLNBlock(d_model, heads, edge_types=EDGE_TYPES)
        self.readout = EqReadoutHead(d_model)

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        *,
        K: int = 6,
        return_trace: bool = False,
        return_move_feats: bool = False,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        del kwargs
        x_in = self.encoder(batch)
        eo = _edge_onehot(batch)
        ne = batch["nonedge"]
        m_pre = self.prelude.attn.make_edge_bias(eo, ne)
        m_core = self.core.attn.make_edge_bias(eo, ne)
        m_coda = self.coda.attn.make_edge_bias(eo, ne)

        x0 = self.prelude(x_in, attn_mask=m_pre)
        x = x0
        loop_norms: list[float] = []
        loop_states: list[torch.Tensor] = []
        for _ in range(K):
            x = self.core(x + x0, attn_mask=m_core)
            if return_trace:
                loop_states.append(x.detach())
                loop_norms.append(float(x.detach().float().norm(dim=-1).mean().item()))
        h = self.coda(x, attn_mask=m_coda)
        out = self.readout(h, batch, return_move_feats=return_move_feats)
        if return_trace:
            out["loop_states"] = loop_states
            out["loop_norms"] = loop_norms
            out["coda_h"] = h.detach()
        return out


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def compute_step_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    *,
    per_example_weights: torch.Tensor | None = None,
    dist_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Multi-positive optimal-move cross-entropy + Smooth-L1 remaining-distance loss."""
    logits = out["move_logits"]
    mask = batch["cand_mask"]
    opt_mask = batch["opt_mask"] & mask

    log_probs = F.log_softmax(logits, dim=-1)
    opt_count = opt_mask.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
    target_probs = opt_mask.float() / opt_count
    n_valid = mask.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
    smooth_probs = 0.97 * target_probs + 0.03 * (mask.float() / n_valid)
    ce_per = -(smooth_probs * log_probs.masked_fill(~mask, 0.0)).sum(dim=-1)

    dist_per = F.smooth_l1_loss(out["dist_pred"], batch["rem_dist"], reduction="none", beta=1.0)
    total_per = ce_per + dist_weight * dist_per
    if per_example_weights is not None:
        w = per_example_weights / per_example_weights.mean().clamp(min=1e-6)
        loss = (total_per * w).mean()
    else:
        loss = total_per.mean()

    with torch.no_grad():
        pred = logits.argmax(dim=-1)
        acc = opt_mask[torch.arange(len(pred), device=pred.device), pred].float().mean().item()
        mae = (out["dist_pred"] - batch["rem_dist"]).abs().mean().item()
    return loss, {"loss": float(loss.item()), "move_acc": float(acc), "dist_mae": float(mae)}


@torch.no_grad()
def evaluate_frames(
    model: nn.Module,
    tensors: dict[str, torch.Tensor],
    *,
    K: int = 6,
    batch_size: int = 128,
    radial_scale: float = 1.0,
    patch_fn: Callable[[int, torch.Tensor], torch.Tensor] | None = None,
) -> dict:
    """Evaluate offline optimal-move top-1 accuracy, teacher-move acc, and remaining-distance MAE."""
    model.eval()
    N = tensors["curr_chars"].shape[0]
    n_opt_ok = 0
    n_teach_ok = 0
    abs_err_sum = 0.0
    nll_sum = 0.0
    per_item_correct: list[bool] = []
    for start in range(0, N, batch_size):
        idx = torch.arange(start, min(N, start + batch_size))
        b = slice_batch(tensors, idx)
        if isinstance(model, LCGRTv3Loop):
            out = model(b, K=K, radial_scale=radial_scale, patch_fn=patch_fn)
        else:
            out = model(b, K=K)
        logits = out["move_logits"]
        pred = logits.argmax(dim=-1)
        opt_hit = b["opt_mask"][torch.arange(len(pred)), pred]
        teach_hit = pred == b["teacher_idx"]
        n_opt_ok += int(opt_hit.sum().item())
        n_teach_ok += int(teach_hit.sum().item())
        per_item_correct.extend(bool(v) for v in opt_hit.tolist())
        abs_err_sum += float((out["dist_pred"] - b["rem_dist"]).abs().sum().item())
        lp = F.log_softmax(logits, dim=-1)
        nll_sum += float((-lp[torch.arange(len(pred)), b["teacher_idx"]]).sum().item())
    return {
        "n_frames": N,
        "move_top1_acc": round(n_opt_ok / max(1, N), 4),
        "teacher_top1_acc": round(n_teach_ok / max(1, N), 4),
        "dist_mae": round(abs_err_sum / max(1, N), 4),
        "mean_nll": round(nll_sum / max(1, N), 4),
        "per_item_correct": per_item_correct,
    }


def train_model(
    model: nn.Module,
    train_tensors: dict[str, torch.Tensor],
    *,
    seed: int = 17,
    epochs: int = 6,
    batch_size: int = 64,
    max_steps_per_epoch: int | None = 25,
    lr: float = 4.5e-3,
    weight_decay: float = 2.0e-2,
    train_depths: tuple[int, ...] = (2, 4, 6),
    use_loss_aware_depth: bool = True,
    use_symmetry_aug: bool = True,
    verbose: bool = False,
) -> dict:
    """Train model strictly on CPU with loss-aware depth weighting and S4+flip symmetry aug."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    N = train_tensors["curr_chars"].shape[0]
    raw_steps = max(1, (N + batch_size - 1) // batch_size)
    steps_per_epoch = min(raw_steps, max_steps_per_epoch) if max_steps_per_epoch else raw_steps
    total_steps = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.05)

    is_loop = isinstance(model, (LCGRTv3Loop, LegacyLoop))
    ema_loss = {k: 1.5 for k in train_depths}
    depth_probs = np.array([0.25, 0.35, 0.40], dtype=np.float64) if len(train_depths) == 3 else None
    rng = np.random.default_rng(seed + 1009)

    history: list[dict] = []
    for ep in range(1, epochs + 1):
        perm = torch.from_numpy(rng.permutation(N))
        ep_loss = 0.0
        ep_acc = 0.0
        ep_mae = 0.0
        n_batches = 0
        for step_i in range(steps_per_epoch):
            s = step_i * batch_size
            idx = perm[s : s + batch_size]
            b = slice_batch(train_tensors, idx)
            if use_symmetry_aug:
                b = augment_batch_symmetry(b, rng)
            if is_loop:
                if use_loss_aware_depth and depth_probs is not None:
                    k_val = int(rng.choice(train_depths, p=depth_probs))
                else:
                    k_val = int(rng.choice(train_depths))
            else:
                k_val = 6

            per_w = None
            depth_scale = 1.0
            if is_loop and use_loss_aware_depth:
                # LMT-03 loss-aware depth weighting: prevent shallow K=2 from hijacking deep d=6,7 gradients
                rem = b["rem_dist"]
                excess = torch.clamp(rem - float(k_val + 1), min=0.0)
                per_w = torch.exp(-0.30 * excess)
                mean_ema = sum(ema_loss.values()) / len(ema_loss)
                rel_ema = max(0.65, min(1.5, ema_loss[k_val] / max(1e-4, mean_ema)))
                depth_scale = ((k_val / float(max(train_depths))) ** 0.5) * rel_ema

            opt.zero_grad(set_to_none=True)
            out = model(b, K=k_val)
            raw_loss, stats = compute_step_loss(out, b, per_example_weights=per_w)
            (raw_loss * depth_scale).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            if is_loop:
                ema_loss[k_val] = 0.9 * ema_loss[k_val] + 0.1 * stats["loss"]
            ep_loss += stats["loss"]
            ep_acc += stats["move_acc"]
            ep_mae += stats["dist_mae"]
            n_batches += 1

        row = {
            "epoch": ep,
            "loss": round(ep_loss / n_batches, 4),
            "move_acc": round(ep_acc / n_batches, 4),
            "dist_mae": round(ep_mae / n_batches, 4),
        }
        if ep in (1, max(1, epochs // 2), epochs):
            history.append(row)
        if verbose:
            print(f"    ep {ep}/{epochs}: loss={row['loss']:.4f} acc={row['move_acc']:.4f} mae={row['dist_mae']:.3f}", flush=True)
    model.eval()
    return {
        "epochs": epochs,
        "total_optimizer_steps": total_steps,
        "ema_loss_by_depth": {str(k): round(v, 4) for k, v in ema_loss.items()},
        "history": history,
    }

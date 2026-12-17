"""Param-matched architectures for Arm 1B (`LSA-02K` Equality Transport).

Four architectures tightly matched around ~200k-220k parameters, sharing the exact
same public 23-token syntactic graph encoding, `head_rank=16` readout bottleneck
(`im(P_head)` vs `ker(P_head)` dark fiber), and Hamming-residual detour + per-move
step-reduction / delta-d heads:

  1. `FlatMatched`      : TokenPrelude + 4 untied SandwichBlocks (non-recurrent control).
  2. `HaarLoop`         : TokenPrelude + ContractiveAdapter(init_mode="orthogonal")
                          + 1 tied SandwichBlock + enforce_ws_cap(0.92).
                          (Isolates Haar-random vs identity-centered contraction!)
  3. `LCGRTv3BLoop`     : TokenPrelude + ContractiveAdapter(init_mode="identity",
                          ws_init_scale=0.75, we_init_scale=0.50) + 1 tied SandwichBlock
                          + enforce_ws_cap(0.92).
  4. `LCGRTv3BCarry`    : `LCGRTv3BLoop` + protected near-unitary cross-step carry
                          register `m_step` injected via non-contracted prelude anchor
                          `e_eff = e + carry_read(m_step)` (with `zero_carry` ablation).
"""
from __future__ import annotations

from dataclasses import dataclass
import random
import time
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lcgrt_v3.common import (
    ContractiveAdapter,
    RMSNorm,
    SandwichBlock,
    SwiGLU,
    VisitDecoupledAdapter,
    fiber_preserving_dark_patch,
    pure_radial_control,
    sphere_preserving_patch,
)
from ppt_gym.equality_suite import ALPHABET, RULE_COUNT, Move, neighbors
from .dataset import EMPTY_TRANS, MAX_WORD_LEN, SearchEpisode, StepFrame, TransitionEvent

CHAR2ID = {c: i for i, c in enumerate(ALPHABET)}
PAD_CHAR = 4
NONE_BIGRAM = 16
SEQ_LEN = 1 + MAX_WORD_LEN + MAX_WORD_LEN + RULE_COUNT  # 1 + 8 + 8 + 6 = 23
EDGE_TYPES = 8
MAX_CANDS = 32
HEAD_RANK = 16
MOVE_FEAT_DIM = 128
CAND_LOCAL_DIM = 11
N_TRANS_FEATS = 6  # last_pos, last_rule, last_dh, was_progress, was_backtrack, dead_mark


def _bigram_id(c0: str, c1: str) -> int:
    return CHAR2ID[c0] * 4 + CHAR2ID[c1]


def encode_transition_event(ev: TransitionEvent) -> np.ndarray:
    """Encode a 1-step public TransitionEvent into `[23, N_TRANS_FEATS]` (S4 & flip invariant)."""
    t = np.zeros((SEQ_LEN, N_TRANS_FEATS), dtype=np.float32)
    if ev.last_pos >= 0 and ev.last_pos + 1 < MAX_WORD_LEN:
        t[1 + ev.last_pos, 0] = 1.0
        t[2 + ev.last_pos, 0] = 1.0
        t[9 + ev.last_pos, 0] = 1.0
        t[10 + ev.last_pos, 0] = 1.0
    if 0 <= ev.last_rule < RULE_COUNT:
        t[17 + ev.last_rule, 1] = 1.0
    dh_scaled = float(max(-1.0, min(1.0, ev.last_dh / 2.0)))
    if dh_scaled != 0.0:
        t[0, 2] = dh_scaled
        if ev.last_pos >= 0 and ev.last_pos + 1 < MAX_WORD_LEN:
            t[1 + ev.last_pos, 2] = dh_scaled
            t[2 + ev.last_pos, 2] = dh_scaled
    if ev.was_progress:
        t[0, 3] = 1.0
        if 0 <= ev.last_rule < RULE_COUNT:
            t[17 + ev.last_rule, 3] = 1.0
    if ev.was_backtrack:
        t[0, 4] = 1.0
    if ev.dead_pos >= 0 and ev.dead_pos + 1 < MAX_WORD_LEN:
        t[1 + ev.dead_pos, 5] = 1.0
        t[2 + ev.dead_pos, 5] = 1.0
    if 0 <= ev.dead_rule < RULE_COUNT:
        t[17 + ev.dead_rule, 5] = 1.0
    return t


def encode_single_state(
    curr: str,
    goal: str,
    equations: tuple[tuple[str, str], ...],
    cands: tuple[Move, ...] | None = None,
    event: TransitionEvent = EMPTY_TRANS,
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

    rule_chars = np.zeros((RULE_COUNT, 4), dtype=np.int64)
    rule_bgs = np.zeros((RULE_COUNT, 2), dtype=np.int64)
    rule_bg_sets: list[set[str]] = []
    rule_char_sets: list[set[str]] = []
    all_rule_bgs: set[str] = set()
    for r, (lhs, rhs) in enumerate(equations):
        rule_chars[r, 0] = CHAR2ID[lhs[0]]
        rule_chars[r, 1] = CHAR2ID[lhs[1]]
        rule_chars[r, 2] = CHAR2ID[rhs[0]]
        rule_chars[r, 3] = CHAR2ID[rhs[1]]
        rule_bgs[r, 0] = _bigram_id(lhs[0], lhs[1])
        rule_bgs[r, 1] = _bigram_id(rhs[0], rhs[1])
        rule_bg_sets.append({lhs, rhs})
        rule_char_sets.append(set(lhs + rhs))
        all_rule_bgs.add(lhs)
        all_rule_bgs.add(rhs)

    # Compact sparse public syntactic edge-type graph [23, 23] uint8
    # Only genuine syntactic edges (0..5) connect word/goal/rule tokens so K core loops == K graph hops;
    # CLS (token 0) reads from all valid tokens (edge 6) without broadcasting back as a 2-hop shortcut.
    valid = np.ones(SEQ_LEN, dtype=bool)
    for p in range(L, MAX_WORD_LEN):
        valid[1 + p] = False
        valid[9 + p] = False
    nonedge = ~(valid[:, None] & valid[None, :])

    edge_idx = np.full((SEQ_LEN, SEQ_LEN), 7, dtype=np.uint8)
    edge_idx[0, :] = 6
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
    nonedge = nonedge | (edge_idx == 7)

    # Candidate move descriptors (100% public, S4 & flip invariant)
    n_cands = min(len(cands), MAX_CANDS)
    cand_pos = np.zeros(MAX_CANDS, dtype=np.int64)
    cand_rule = np.zeros(MAX_CANDS, dtype=np.int64)
    cand_local = np.zeros((MAX_CANDS, CAND_LOCAL_DIM), dtype=np.float32)
    cand_mask = np.zeros(MAX_CANDS, dtype=bool)
    denom_pos = float(max(1, L - 2))
    for i in range(n_cands):
        m = cands[i]
        p = m.position
        nw = m.next_word
        cand_pos[i] = p
        cand_rule[i] = m.rule
        cand_mask[i] = True
        old_m0 = float(curr[p] == goal[p])
        old_m1 = float(curr[p + 1] == goal[p + 1])
        new_m0 = float(nw[p] == goal[p])
        new_m1 = float(nw[p + 1] == goal[p + 1])
        dh_norm = ((old_m0 + old_m1) - (new_m0 + new_m1)) / 2.0  # in [-1.0, +1.0]
        left_rule = float(p > 0 and nw[p - 1 : p + 1] in all_rule_bgs)
        right_rule = float(p + 2 < L and nw[p + 1 : p + 3] in all_rule_bgs)
        adj_goal = 0.5 * (
            float(p > 0 and nw[p - 1 : p + 1] == goal[p - 1 : p + 1])
            + float(p + 2 < L and nw[p + 1 : p + 3] == goal[p + 1 : p + 3])
        )
        cand_local[i, 0] = 0.0 if m.reverse else 1.0
        cand_local[i, 1] = 1.0 if m.reverse else 0.0
        cand_local[i, 2] = old_m0
        cand_local[i, 3] = old_m1
        cand_local[i, 4] = new_m0
        cand_local[i, 5] = new_m1
        cand_local[i, 6] = p / denom_pos
        cand_local[i, 7] = dh_norm
        cand_local[i, 8] = left_rule
        cand_local[i, 9] = right_rule
        cand_local[i, 10] = adj_goal

    return {
        "word_len_idx": np.int64(L - 6),
        "hamming": np.int64(min(MAX_WORD_LEN, hamming)),
        "n_cands_idx": np.int64(min(16, n_cands)),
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
        "trans": encode_transition_event(event),
    }


def collate_frames(
    frames: list[StepFrame],
    events: list[TransitionEvent] | None = None,
    forbidden_list: list[tuple[int, ...]] | None = None,
) -> dict[str, torch.Tensor]:
    """Pre-encode StepFrames into compact contiguous CPU tensors."""
    if events is None:
        encoded = [encode_single_state(f.current_word, f.goal_word, f.equations, f.candidates) for f in frames]
    else:
        encoded = [
            encode_single_state(f.current_word, f.goal_word, f.equations, f.candidates, ev)
            for f, ev in zip(frames, events)
        ]
    out: dict[str, torch.Tensor] = {}
    for k in encoded[0]:
        arr = np.stack([e[k] for e in encoded], axis=0)
        out[k] = torch.from_numpy(arr)

    N = len(frames)
    teacher_idx = torch.tensor([f.teacher_idx for f in frames], dtype=torch.long)
    rem_dist = torch.tensor([float(f.rem_dist) for f in frames], dtype=torch.float32)
    detour = rem_dist - out["hamming"].float()
    total_dist = torch.tensor([int(f.total_dist) for f in frames], dtype=torch.long)
    opt_mask = torch.zeros((N, MAX_CANDS), dtype=torch.bool)
    cand_delta_d = torch.zeros((N, MAX_CANDS), dtype=torch.float32)
    forb_mask = torch.zeros((N, MAX_CANDS), dtype=torch.bool)
    for i, f in enumerate(frames):
        for idx in f.optimal_indices:
            if idx < MAX_CANDS:
                opt_mask[i, idx] = True
        for idx, dd in enumerate(f.cand_delta_d[:MAX_CANDS]):
            cand_delta_d[i, idx] = float(dd)
        if forbidden_list is not None:
            for idx in forbidden_list[i]:
                if idx < MAX_CANDS:
                    forb_mask[i, idx] = True

    out["teacher_idx"] = teacher_idx
    out["rem_dist"] = rem_dist
    out["detour"] = detour
    out["total_dist"] = total_dist
    out["opt_mask"] = opt_mask
    out["cand_delta_d"] = cand_delta_d
    out["forb_mask"] = forb_mask
    return out


def slice_batch(tensors: dict[str, torch.Tensor], idx: torch.Tensor) -> dict[str, torch.Tensor]:
    return {k: v[idx] for k, v in tensors.items()}


def _apply_symmetry_with_perm(
    batch: dict[str, torch.Tensor],
    perm: np.ndarray,
    flips: torch.Tensor,
) -> dict[str, torch.Tensor]:
    b = dict(batch)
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

    if flips.any():
        rc_swapped = torch.cat([rc[:, :, 2:4], rc[:, :, 0:2]], dim=-1)
        rb_swapped = torch.flip(rb, dims=[-1])
        rc = torch.where(flips[None, :, None], rc_swapped, rc)
        rb = torch.where(flips[None, :, None], rb_swapped, rb)
        cl = b["cand_local"].clone()
        cand_flipped = flips[b["cand_rule"]] & b["cand_mask"]
        d0 = cl[:, :, 0].clone()
        d1 = cl[:, :, 1].clone()
        cl[:, :, 0] = torch.where(cand_flipped, d1, d0)
        cl[:, :, 1] = torch.where(cand_flipped, d0, d1)
        b["cand_local"] = cl

    b["rule_chars"] = rc
    b["rule_bgs"] = rb
    return b


def augment_batch_symmetry(batch: dict[str, torch.Tensor], rng: np.random.Generator) -> dict[str, torch.Tensor]:
    """Exact train-only S4 letter renaming + 2^6 rule orientation flips."""
    perm = rng.permutation(4)
    flips = torch.from_numpy(rng.integers(0, 2, size=RULE_COUNT).astype(bool))
    return _apply_symmetry_with_perm(batch, perm, flips)


def _edge_onehot(batch: dict[str, torch.Tensor]) -> torch.Tensor:
    return F.one_hot(batch["edge_idx"].long(), num_classes=EDGE_TYPES).float()


# ---------------------------------------------------------------------------
# Shared Modules: TokenPrelude, Exact head_rank=16 EqReadoutHead, SteeringSpec
# ---------------------------------------------------------------------------

class EqTokenPrelude(nn.Module):
    """0-hop token-local structured prelude [B, 23, d_model] so K core loops == K graph hops."""

    def __init__(self, d_model: int, use_mlp: bool = True):
        super().__init__()
        self.d_model = d_model
        self.role_emb = nn.Embedding(4, d_model)
        self.char_emb = nn.Embedding(5, d_model)
        self.pos_emb = nn.Embedding(MAX_WORD_LEN, d_model)
        self.match_emb = nn.Embedding(3, d_model)
        self.len_emb = nn.Embedding(5, d_model)
        self.hamming_emb = nn.Embedding(MAX_WORD_LEN + 1, d_model)
        self.ncands_emb = nn.Embedding(17, d_model)
        self.rbg_emb = nn.Embedding(17, d_model)
        self.lbg_emb = nn.Embedding(17, d_model)
        self.rule_l0 = nn.Embedding(4, d_model)
        self.rule_l1 = nn.Embedding(4, d_model)
        self.rule_r0 = nn.Embedding(4, d_model)
        self.rule_r1 = nn.Embedding(4, d_model)
        self.rule_lbg = nn.Embedding(16, d_model)
        self.rule_rbg = nn.Embedding(16, d_model)
        self.norm1 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, mult=2.0) if use_mlp else None
        self.norm2 = RMSNorm(d_model) if use_mlp else None
        self.register_buffer("pos_ids", torch.arange(MAX_WORD_LEN, dtype=torch.long), persistent=False)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        len_e = self.len_emb(batch["word_len_idx"].clamp(0, 4))

        cls_tok = (
            self.role_emb.weight[0][None, :]
            + len_e
            + self.hamming_emb(batch["hamming"].clamp(0, MAX_WORD_LEN))
            + self.ncands_emb(batch["n_cands_idx"].clamp(0, 16))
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

        x = self.norm1(torch.cat([cls_tok, curr_tok, goal_tok, rule_tok], dim=1))
        if self.mlp is not None:
            x = self.norm2(x + self.mlp(x))
        return x


class EqReadoutHead(nn.Module):
    """Exact rank-`head_rank` readout bottleneck (`im(P_head)` vs `ker(P_head)` dark fiber)
    with Hamming-residual detour head and exact linear candidate-move heads for BPD null-space edits.

    ALL outputs read exclusively through `p_tok = head_proj(out_norm(s))`, so
    `head_readout_matrix() = head_proj.weight * out_norm.weight[None, :]` (`[head_rank, d_model]`)
    gives an exact sphere+fiber invariant dark subspace `ker(P_head)`!
    """

    def __init__(
        self,
        d_model: int,
        head_rank: int = HEAD_RANK,
        move_feat_dim: int = MOVE_FEAT_DIM,
    ):
        super().__init__()
        self.d_model = d_model
        self.head_rank = head_rank
        self.out_norm = RMSNorm(d_model)
        self.head_proj = nn.Linear(d_model, head_rank, bias=False)

        # Public-Hamming residual detour head: predicts d_exact(w, goal) - hamming(w, goal)
        self.detour_mlp = nn.Sequential(
            nn.Linear(head_rank, 32),
            nn.SiLU(),
        )
        self.detour_out = nn.Linear(32, 1, bias=True)

        # Factored candidate move encoder
        raw_dim = 6 * head_rank + CAND_LOCAL_DIM  # 96 + 11 = 107
        self.move_enc = nn.Sequential(
            nn.Linear(raw_dim, move_feat_dim),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.LayerNorm(move_feat_dim),
        )
        # Exact linear final scorers for BPD null-space updates!
        self.move_out = nn.Linear(move_feat_dim, 1, bias=True)
        self.step_red_out = nn.Linear(move_feat_dim, 1, bias=True)
        self.delta_d_out = nn.Linear(move_feat_dim, 1, bias=True)

    def head_readout_matrix(self) -> torch.Tensor:
        """Exact `[head_rank, d_model]` effective linear map on `s / rms(s)`."""
        return self.head_proj.weight * self.out_norm.weight[None, :]

    def forward(
        self,
        s: torch.Tensor,
        batch: dict[str, torch.Tensor],
        *,
        return_move_feats: bool = False,
    ) -> dict[str, torch.Tensor]:
        B = s.shape[0]
        p_tok = self.head_proj(self.out_norm(s))  # [B, 23, head_rank]

        detour_pred = self.detour_out(self.detour_mlp(p_tok[:, 0])).squeeze(-1)
        ham_f = batch["hamming"].float()
        dist_pred = (ham_f + detour_pred).clamp(min=0.0)

        M = batch["cand_pos"].shape[1]
        b_idx = torch.arange(B, device=s.device)[:, None].expand(B, M)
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
            # Mild 15% dropout on local Hamming channels so looped core still learns multi-hop chains
            drop = (torch.rand((B, 1, 1), device=s.device) < 0.15).float()
            cl = cl.clone()
            cl[:, :, 2:8] = cl[:, :, 2:8] * (1.0 - drop)

        raw_m = torch.cat([p_cls, p_c0, p_c1, p_g0, p_g1, p_r, cl], dim=-1)
        move_feats = self.move_enc(raw_m)
        raw_move_logits = self.move_out(move_feats).squeeze(-1)
        move_logits = raw_move_logits.masked_fill(~batch["cand_mask"], -1e9)
        step_red_logits = self.step_red_out(move_feats).squeeze(-1)
        delta_d_pred = torch.tanh(self.delta_d_out(move_feats).squeeze(-1))

        out = {
            "move_logits": move_logits,
            "raw_move_logits": raw_move_logits,
            "step_red_logits": step_red_logits,
            "delta_d_pred": delta_d_pred,
            "detour_pred": detour_pred,
            "dist_pred": dist_pred,
        }
        if return_move_feats:
            out["move_feats"] = move_feats
        return out


@dataclass
class SteeringSpec:
    """LSA sphere-preserving or exact dark-fiber steering injected at loop `loop_idx` (0-indexed)."""
    direction: torch.Tensor
    chord_frac: float = 0.25
    loop_idx: int | None = None
    pure_radial: bool = False
    fiber_head_weight: torch.Tensor | None = None


# ---------------------------------------------------------------------------
# Four Param-Matched Architectures (~200k-220k params)
# ---------------------------------------------------------------------------

class FlatMatched(nn.Module):
    """Parameter-matched non-recurrent control: TokenPrelude + 4 untied SandwichBlocks."""
    arch_name = "Flat-Matched"

    def __init__(self, d_model: int = 64, heads: int = 4, n_layers: int = 4, head_rank: int = HEAD_RANK):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.prelude = EqTokenPrelude(d_model, use_mlp=False)
        self.blocks = nn.ModuleList(
            [SandwichBlock(d_model, heads, edge_types=EDGE_TYPES, exec_depth=n_layers) for _ in range(n_layers)]
        )
        self.readout = EqReadoutHead(d_model, head_rank=head_rank)

    def head_readout_matrix(self) -> torch.Tensor:
        return self.readout.head_readout_matrix()

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        *,
        K: int = 4,
        return_trace: bool = False,
        return_move_feats: bool = False,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        del K, kwargs
        x = self.prelude(batch)
        eo = _edge_onehot(batch)
        ne = batch["nonedge"]
        for blk in self.blocks:
            mask = blk.attn.make_edge_bias(eo, ne)
            x = blk(x, attn_mask=mask)
        out = self.readout(x, batch, return_move_feats=return_move_feats)
        out["state"] = x
        out["carry"] = None
        if return_trace:
            out["loop_states"] = [x.detach()]
        return out


class LoopedEqBase(nn.Module):
    """Shared LSA-principled looped reasoner core (`Haar-Loop` vs `LCGRT-v3B-Loop`)."""

    def __init__(
        self,
        d_model: int = 96,
        heads: int = 4,
        head_rank: int = HEAD_RANK,
        exec_depth: int = 8,
        *,
        init_mode: str = "identity",
        ws_init_scale: float = 0.75,
        we_init_scale: float = 0.50,
        arch_name: str = "LCGRT-v3B-Loop",
    ):
        super().__init__()
        self.arch_name = arch_name
        self.d_model = d_model
        self.init_mode = init_mode
        self.prelude = EqTokenPrelude(d_model, use_mlp=True)
        self.adapter = ContractiveAdapter(
            d_model,
            ws_init_scale=ws_init_scale,
            we_init_scale=we_init_scale,
            init_mode=init_mode,
        )
        self.adapter.enforce_ws_cap(0.92)
        self.core = SandwichBlock(d_model, heads, edge_types=EDGE_TYPES, exec_depth=exec_depth)
        self.readout = EqReadoutHead(d_model, head_rank=head_rank)

    def head_readout_matrix(self) -> torch.Tensor:
        return self.readout.head_readout_matrix()

    def _run_core(
        self,
        e_eff: torch.Tensor,
        s0: torch.Tensor,
        batch: dict[str, torch.Tensor],
        K: int,
        *,
        radial_scale: float = 1.0,
        steer: SteeringSpec | None = None,
        visit_adapter: VisitDecoupledAdapter | None = None,
        return_trace: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor], list[float], dict]:
        eo = _edge_onehot(batch)
        mask = self.core.attn.make_edge_bias(eo, batch["nonedge"])
        s = s0
        loop_states: list[torch.Tensor] = []
        loop_inputs: list[torch.Tensor] = []
        loop_norms: list[float] = []
        steer_stats: dict = {}

        inject_at = None
        if steer is not None:
            inject_at = steer.loop_idx if steer.loop_idx is not None else max(0, K // 2 - 1)

        for r in range(K):
            u = self.adapter(s, e_eff, radial_scale=radial_scale)
            if return_trace:
                loop_inputs.append(u.detach())
            s = self.core(u, attn_mask=mask)
            if visit_adapter is not None:
                s = visit_adapter(s, r, K)
            if steer is not None and r == inject_at:
                if steer.pure_radial:
                    s_new = pure_radial_control(s, steer.chord_frac)
                    rel_rad = float(
                        ((s_new.norm(dim=-1) - s.norm(dim=-1)).abs() / s.norm(dim=-1).clamp(min=1e-8)).mean().item()
                    )
                    steer_stats = {"radius_rel_err": rel_rad, "head_invariance_err": 0.0, "mode": "pure_radial"}
                    s = s_new
                elif steer.fiber_head_weight is not None:
                    s, steer_stats = fiber_preserving_dark_patch(
                        s,
                        steer.direction.to(s.device, dtype=s.dtype),
                        steer.fiber_head_weight.to(s.device, dtype=s.dtype),
                        steer.chord_frac,
                    )
                else:
                    s, steer_stats = sphere_preserving_patch(
                        s, steer.direction.to(s.device, dtype=s.dtype), steer.chord_frac
                    )
            if return_trace:
                loop_states.append(s.detach())
                loop_norms.append(float(s.detach().float().norm(dim=-1).mean().item()))

        return s, loop_states, loop_inputs, loop_norms, steer_stats

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        *,
        K: int = 8,
        prev_carry=None,
        radial_scale: float = 1.0,
        init_state: torch.Tensor | None = None,
        steer: SteeringSpec | None = None,
        visit_adapter: VisitDecoupledAdapter | None = None,
        zero_carry: bool = False,
        return_trace: bool = False,
        return_move_feats: bool = False,
    ) -> dict[str, torch.Tensor]:
        del prev_carry, zero_carry
        e = self.prelude(batch)
        s0 = torch.zeros_like(e) if init_state is None else init_state.to(e.device, dtype=e.dtype)
        s, loop_states, loop_inputs, loop_norms, steer_stats = self._run_core(
            e, s0, batch, K,
            radial_scale=radial_scale,
            steer=steer,
            visit_adapter=visit_adapter,
            return_trace=return_trace,
        )
        out = self.readout(s, batch, return_move_feats=return_move_feats)
        out["state"] = s
        out["carry"] = None
        if steer_stats:
            out["steer_stats"] = steer_stats
        if return_trace:
            out["prelude_e"] = e.detach()
            out["loop_states"] = loop_states
            out["loop_inputs"] = loop_inputs
            out["loop_norms"] = loop_norms
        return out


class HaarLoop(LoopedEqBase):
    """Arm 1 baseline comparator: ContractiveAdapter(init_mode='orthogonal', ws=0.65, we=0.80)
    with the same Arm 1B residual-detour & step-reduction heads (isolates Haar vs identity init)."""

    def __init__(self, d_model: int = 96, heads: int = 4, head_rank: int = HEAD_RANK):
        super().__init__(
            d_model=d_model,
            heads=heads,
            head_rank=head_rank,
            exec_depth=8,
            init_mode="orthogonal",
            ws_init_scale=0.65,
            we_init_scale=0.80,
            arch_name="Haar-Loop",
        )


class LCGRTv3BLoop(LoopedEqBase):
    """Arm 1B identity-centered ContractiveAdapter looped reasoner."""

    def __init__(self, d_model: int = 96, heads: int = 4, head_rank: int = HEAD_RANK):
        super().__init__(
            d_model=d_model,
            heads=heads,
            head_rank=head_rank,
            exec_depth=8,
            init_mode="identity",
            ws_init_scale=0.75,
            we_init_scale=0.50,
            arch_name="LCGRT-v3B-Loop",
        )


class LCGRTv3BCarry(LoopedEqBase):
    """Arm 1B looped reasoner + Arm 2 protected near-unitary cross-step carry `m_step`.

    Update across search transitions:
        u     = cat([m_prev, h_prev, trans], dim=-1)
        g     = sigmoid(carry_gate(u))             # bias init -2.2 -> (1-g) ~ 0.90
        w     = tanh(carry_write(u))
        m_new = (1 - g) * m_prev + g * w           # protected near-unitary carry
    Injection via non-contracted prelude anchor:
        e_eff = e + carry_read(m_new)
    """

    def __init__(self, d_model: int = 88, heads: int = 4, head_rank: int = HEAD_RANK):
        super().__init__(
            d_model=d_model,
            heads=heads,
            head_rank=head_rank,
            exec_depth=8,
            init_mode="identity",
            ws_init_scale=0.75,
            we_init_scale=0.50,
            arch_name="LCGRT-v3B-Carry",
        )
        in_dim = 2 * d_model + N_TRANS_FEATS
        self.carry_gate = nn.Linear(in_dim, d_model)
        self.carry_write = nn.Linear(in_dim, d_model)
        self.carry_read = nn.Linear(d_model, d_model, bias=False)
        with torch.no_grad():
            nn.init.constant_(self.carry_gate.bias, -2.2)
            nn.init.normal_(self.carry_read.weight, std=0.05)

    def update_carry(
        self,
        m_prev: torch.Tensor | None,
        h_prev: torch.Tensor | None,
        trans: torch.Tensor,
        *,
        zero_carry: bool = False,
    ) -> tuple[torch.Tensor, dict]:
        B, N, _ = trans.shape
        if zero_carry:
            z = torch.zeros(B, N, self.d_model, dtype=trans.dtype, device=trans.device)
            return z, {"mean_keep_gate": 0.0, "mean_write_gate_dead": 0.0}
        if m_prev is None:
            m_prev = torch.zeros(B, N, self.d_model, dtype=trans.dtype, device=trans.device)
        if h_prev is None:
            h_prev = torch.zeros(B, N, self.d_model, dtype=trans.dtype, device=trans.device)
        u = torch.cat([m_prev, h_prev, trans], dim=-1)
        g = torch.sigmoid(self.carry_gate(u))
        w = torch.tanh(self.carry_write(u))
        m_new = (1.0 - g) * m_prev + g * w
        with torch.no_grad():
            dead_mask = trans[..., 5] > 0.5
            non_dead = ~dead_mask
            keep_nd = float((1.0 - g[non_dead]).mean().item()) if non_dead.any() else 1.0
            write_d = float(g[dead_mask].mean().item()) if dead_mask.any() else 0.0
        return m_new, {"mean_keep_gate": keep_nd, "mean_write_gate_dead": write_d}

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        *,
        K: int = 8,
        prev_carry: tuple[torch.Tensor, torch.Tensor] | None = None,
        radial_scale: float = 1.0,
        init_state: torch.Tensor | None = None,
        steer: SteeringSpec | None = None,
        visit_adapter: VisitDecoupledAdapter | None = None,
        zero_carry: bool = False,
        return_trace: bool = False,
        return_move_feats: bool = False,
    ) -> dict[str, torch.Tensor]:
        e = self.prelude(batch)
        trans = batch["trans"].to(e.device, dtype=e.dtype)
        m_prev, h_prev = prev_carry if prev_carry is not None else (None, None)
        has_trans = bool((trans.abs().sum() > 0).item())
        if prev_carry is not None or has_trans:
            m_step, gate_stats = self.update_carry(m_prev, h_prev, trans, zero_carry=zero_carry)
        else:
            m_step = torch.zeros_like(e)
            gate_stats = {"mean_keep_gate": 1.0, "mean_write_gate_dead": 0.0}

        e_eff = e if zero_carry else (e + self.carry_read(m_step))
        s0 = torch.zeros_like(e) if init_state is None else init_state.to(e.device, dtype=e.dtype)
        s, loop_states, loop_inputs, loop_norms, steer_stats = self._run_core(
            e_eff, s0, batch, K,
            radial_scale=radial_scale,
            steer=steer,
            visit_adapter=visit_adapter,
            return_trace=return_trace,
        )
        out = self.readout(s, batch, return_move_feats=return_move_feats)
        out["state"] = s
        out["carry"] = (m_step, s)
        out["carry_detached"] = (m_step.detach(), s.detach())
        out["gate_stats"] = gate_stats
        if steer_stats:
            out["steer_stats"] = steer_stats
        if return_trace:
            out["prelude_e"] = e_eff.detach()
            out["loop_states"] = loop_states
            out["loop_inputs"] = loop_inputs
            out["loop_norms"] = loop_norms
        return out


def build_model(arch: str) -> nn.Module:
    if arch == "Flat-Matched":
        return FlatMatched(d_model=64, heads=4, n_layers=4, head_rank=HEAD_RANK)
    if arch == "Haar-Loop":
        return HaarLoop(d_model=96, heads=4, head_rank=HEAD_RANK)
    if arch == "LCGRT-v3B-Loop":
        return LCGRTv3BLoop(d_model=96, heads=4, head_rank=HEAD_RANK)
    if arch == "LCGRT-v3B-Carry":
        return LCGRTv3BCarry(d_model=88, heads=4, head_rank=HEAD_RANK)
    raise ValueError(f"Unknown arch={arch!r}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Loss, Offline Evaluation, Multi-Step Episode Eval, and CPU Training Loop
# ---------------------------------------------------------------------------

def compute_step_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    *,
    per_example_weights: torch.Tensor | None = None,
    sup_mask: torch.Tensor | None = None,
    detour_weight: float = 0.35,
    step_red_weight: float = 0.45,
    delta_d_weight: float = 0.25,
    forb_weight: float = 0.50,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Joint multi-positive move CE + step-reduction BCE + delta_d regression + detour residual."""
    logits = out["move_logits"]
    mask = batch["cand_mask"]
    opt_mask = batch["opt_mask"] & mask

    log_probs = F.log_softmax(logits, dim=-1)
    opt_count = opt_mask.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
    target_probs = opt_mask.float() / opt_count
    n_valid = mask.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
    smooth_probs = 0.97 * target_probs + 0.03 * (mask.float() / n_valid)
    ce_per = -(smooth_probs * log_probs.masked_fill(~mask, 0.0)).sum(dim=-1)

    # Per-move step-reduction BCE: P(d(nw) == d(w) - 1)
    sr_bce_all = F.binary_cross_entropy_with_logits(
        out["step_red_logits"], opt_mask.float(), reduction="none"
    )
    sr_per = (sr_bce_all * mask.float()).sum(dim=-1) / n_valid.squeeze(-1)

    # Per-move exact delta_d in {-1, 0, +1}
    dd_err_all = F.smooth_l1_loss(
        out["delta_d_pred"], batch["cand_delta_d"], reduction="none", beta=0.5
    )
    dd_per = (dd_err_all * mask.float()).sum(dim=-1) / n_valid.squeeze(-1)

    # Public-Hamming detour residual: d_exact - hamming
    det_per = F.smooth_l1_loss(out["detour_pred"], batch["detour"], reduction="none", beta=1.0)

    # Optional dead/backtracked move suppression penalty in Carry BPTT episodes
    forb_mask = batch.get("forb_mask")
    if forb_mask is not None and forb_mask.any():
        probs = log_probs.exp()
        forb_prob = (probs * forb_mask.float()).sum(dim=-1).clamp(max=0.999)
        forb_per = -torch.log1p(-forb_prob)
    else:
        forb_per = torch.zeros_like(ce_per)

    total_per = (
        ce_per
        + detour_weight * det_per
        + step_red_weight * sr_per
        + delta_d_weight * dd_per
        + forb_weight * forb_per
    )

    if sup_mask is not None:
        if sup_mask.any():
            total_per = total_per[sup_mask]
            if per_example_weights is not None:
                per_example_weights = per_example_weights[sup_mask]
        else:
            zero = logits.sum() * 0.0
            return zero, {"loss": 0.0, "move_acc": 0.0, "dist_mae": 0.0, "detour_mae": 0.0}

    if per_example_weights is not None:
        w = per_example_weights / per_example_weights.mean().clamp(min=1e-6)
        loss = (total_per * w).mean()
    else:
        loss = total_per.mean()

    with torch.no_grad():
        pred = logits.argmax(dim=-1)
        acc = opt_mask[torch.arange(len(pred), device=pred.device), pred].float().mean().item()
        dist_mae = (out["dist_pred"] - batch["rem_dist"]).abs().mean().item()
        det_mae = (out["detour_pred"] - batch["detour"]).abs().mean().item()
    return loss, {
        "loss": float(loss.item()),
        "move_acc": float(acc),
        "dist_mae": float(dist_mae),
        "detour_mae": float(det_mae),
    }


@torch.no_grad()
def evaluate_frames(
    model: nn.Module,
    tensors: dict[str, torch.Tensor],
    *,
    K: int = 8,
    batch_size: int = 128,
    radial_scale: float = 1.0,
    steer: SteeringSpec | None = None,
    visit_adapter: VisitDecoupledAdapter | None = None,
    zero_carry: bool = False,
) -> dict:
    """Evaluate offline optimal-move top-1, step-reduction accuracy, and Hamming-residual MAE."""
    model.eval()
    N = tensors["curr_chars"].shape[0]
    n_opt_ok = 0
    n_teach_ok = 0
    dist_err_sum = 0.0
    det_err_sum = 0.0
    sr_ok = 0
    sr_tot = 0
    nll_sum = 0.0
    margin_vals: list[float] = []
    per_item_correct: list[bool] = []
    logits_flat_list: list[torch.Tensor] = []
    rad_errs: list[float] = []
    head_errs: list[float] = []

    for start in range(0, N, batch_size):
        idx = torch.arange(start, min(N, start + batch_size))
        b = slice_batch(tensors, idx)
        out = model(
            b,
            K=K,
            radial_scale=radial_scale,
            steer=steer,
            visit_adapter=visit_adapter,
            zero_carry=zero_carry,
        )
        if "steer_stats" in out:
            st = out["steer_stats"]
            if "radius_rel_err" in st:
                rad_errs.append(float(st["radius_rel_err"]))
            if "head_invariance_err" in st:
                head_errs.append(float(st["head_invariance_err"]))

        logits = out["move_logits"]
        mask = b["cand_mask"]
        opt_mask = b["opt_mask"] & mask
        pred = logits.argmax(dim=-1)
        opt_hit = opt_mask[torch.arange(len(pred)), pred]
        teach_hit = pred == b["teacher_idx"]
        n_opt_ok += int(opt_hit.sum().item())
        n_teach_ok += int(teach_hit.sum().item())
        per_item_correct.extend(bool(v) for v in opt_hit.tolist())
        dist_err_sum += float((out["dist_pred"] - b["rem_dist"]).abs().sum().item())
        det_err_sum += float((out["detour_pred"] - b["detour"]).abs().sum().item())

        sr_pred = out["step_red_logits"] > 0.0
        sr_ok += int(((sr_pred == opt_mask) & mask).sum().item())
        sr_tot += int(mask.sum().item())

        lp = F.log_softmax(logits, dim=-1)
        nll_sum += float((-lp[torch.arange(len(pred)), b["teacher_idx"]]).sum().item())
        logits_flat_list.append(out["raw_move_logits"][mask].detach().cpu())

        for j in range(len(pred)):
            om = opt_mask[j]
            nm = mask[j] & (~om)
            if om.any() and nm.any():
                margin_vals.append(float(logits[j][om].max().item() - logits[j][nm].max().item()))

    return {
        "n_frames": N,
        "move_top1_acc": round(n_opt_ok / max(1, N), 4),
        "teacher_top1_acc": round(n_teach_ok / max(1, N), 4),
        "step_red_acc": round(sr_ok / max(1, sr_tot), 4),
        "dist_mae": round(dist_err_sum / max(1, N), 4),
        "detour_mae": round(det_err_sum / max(1, N), 4),
        "mean_margin": round(float(np.mean(margin_vals)), 4) if margin_vals else 0.0,
        "mean_nll": round(nll_sum / max(1, N), 4),
        "max_radius_rel_err": max(rad_errs) if rad_errs else 0.0,
        "max_head_invariance_err": max(head_errs) if head_errs else 0.0,
        "per_item_correct": per_item_correct,
        "logits_flat": torch.cat(logits_flat_list) if logits_flat_list else torch.zeros(0),
    }


@torch.no_grad()
def evaluate_episodes(
    model: nn.Module,
    episodes: list[SearchEpisode],
    *,
    K: int = 8,
    zero_carry: bool = False,
) -> dict:
    """Evaluate multi-step sequential carry accuracy & dead-branch avoidance on episodes."""
    model.eval()
    if not episodes:
        return {"n_steps": 0, "seq_top1_acc": 0.0, "backtrack_avoid_rate": 0.0, "post_bt_top1_acc": 0.0}

    n_sup = 0
    n_ok = 0
    n_bt = 0
    n_bt_avoid = 0
    n_bt_opt = 0
    keep_gates: list[float] = []
    write_gates: list[float] = []

    # Group episodes by exact length for clean batched rollouts
    by_len: dict[int, list[SearchEpisode]] = {}
    for ep in episodes:
        by_len.setdefault(len(ep.frames), []).append(ep)

    for T, grp in by_len.items():
        for start in range(0, len(grp), 32):
            sub = grp[start : start + 32]
            carry = None
            for t in range(T):
                frs = [ep.frames[t] for ep in sub]
                evs = [ep.events[t] for ep in sub]
                forbs = [ep.forbidden_cand_indices[t] for ep in sub]
                b = collate_frames(frs, events=evs, forbidden_list=forbs)
                out = model(b, K=K, prev_carry=carry, zero_carry=zero_carry)
                carry = out.get("carry_detached", out.get("carry"))
                if "gate_stats" in out:
                    keep_gates.append(out["gate_stats"]["mean_keep_gate"])
                    if any(ep.events[t].was_backtrack for ep in sub):
                        write_gates.append(out["gate_stats"]["mean_write_gate_dead"])

                preds = out["move_logits"].argmax(dim=-1).tolist()
                opt_m = b["opt_mask"]
                for i, ep in enumerate(sub):
                    if ep.supervise_mask[t]:
                        n_sup += 1
                        if bool(opt_m[i, preds[i]].item()):
                            n_ok += 1
                    if ep.forbidden_cand_indices[t]:
                        n_bt += 1
                        if preds[i] not in ep.forbidden_cand_indices[t]:
                            n_bt_avoid += 1
                        if bool(opt_m[i, preds[i]].item()):
                            n_bt_opt += 1

    return {
        "n_episodes": len(episodes),
        "n_steps": n_sup,
        "seq_top1_acc": round(n_ok / max(1, n_sup), 4),
        "n_backtrack_steps": n_bt,
        "backtrack_avoid_rate": round(n_bt_avoid / max(1, n_bt), 4),
        "post_bt_top1_acc": round(n_bt_opt / max(1, n_bt), 4),
        "mean_keep_gate": round(float(np.mean(keep_gates)), 4) if keep_gates else None,
        "mean_write_gate_dead": round(float(np.mean(write_gates)), 4) if write_gates else None,
    }


def _collate_episode_step_batches(
    ep_batch: list[SearchEpisode],
    rng: np.random.Generator,
    use_symmetry_aug: bool = True,
) -> list[tuple[dict[str, torch.Tensor], torch.Tensor]]:
    """Build synchronized T-step batches for truncated BPTT with shared S4+flip symmetry per episode."""
    T = min(len(ep.frames) for ep in ep_batch)
    perm = rng.permutation(4)
    flips = torch.from_numpy(rng.integers(0, 2, size=RULE_COUNT).astype(bool))
    out_steps = []
    for t in range(T):
        frs = [ep.frames[t] for ep in ep_batch]
        evs = [ep.events[t] for ep in ep_batch]
        forbs = [ep.forbidden_cand_indices[t] for ep in ep_batch]
        b = collate_frames(frs, events=evs, forbidden_list=forbs)
        if use_symmetry_aug:
            b = _apply_symmetry_with_perm(b, perm, flips)
        sup = torch.tensor([ep.supervise_mask[t] for ep in ep_batch], dtype=torch.bool)
        out_steps.append((b, sup))
    return out_steps


def train_model(
    model: nn.Module,
    train_tensors: dict[str, torch.Tensor],
    train_episodes: list[SearchEpisode] | None = None,
    *,
    seed: int = 17,
    steps: int = 360,
    batch_size: int = 64,
    ep_batch_size: int = 12,
    lr: float = 3.5e-3,
    weight_decay: float = 2.0e-2,
    train_depths: tuple[int, ...] = (2, 4, 6, 8),
    ws_spectral_cap: float = 0.92,
    use_loss_aware_depth: bool = True,
    use_symmetry_aug: bool = True,
    verbose: bool = False,
) -> dict:
    """Train one Arm 1B model on CPU FP32 with loss-aware depth weighting,
    strict `enforce_ws_cap(0.92)`, S4+flip symmetry aug, and truncated BPTT for Carry."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    py_rng = random.Random(seed + 313)
    rng = np.random.default_rng(seed + 1009)

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    N = train_tensors["curr_chars"].shape[0]
    is_loop = isinstance(model, LoopedEqBase)
    is_carry = isinstance(model, LCGRTv3BCarry)
    ema_loss = {k: 1.8 for k in train_depths}
    depth_probs = np.array([0.15, 0.25, 0.25, 0.35], dtype=np.float64) if len(train_depths) == 4 else None

    # Pre-group train episodes by kind so carry sees both forward detour chains and dead-end backtracks
    fwd_eps = [e for e in (train_episodes or []) if e.kind == "forward_chain"]
    bt_eps = [e for e in (train_episodes or []) if e.kind == "wrong_turn_backtrack"]

    loss_hist: list[float] = []
    acc_hist: list[float] = []
    det_mae_hist: list[float] = []
    ep_loss_hist: list[float] = []
    max_ws_pre_cap = 0.0

    for step in range(1, steps + 1):
        idx = torch.from_numpy(rng.integers(0, N, size=min(batch_size, N)))
        b = slice_batch(train_tensors, idx)
        if use_symmetry_aug:
            b = augment_batch_symmetry(b, rng)

        if is_loop:
            if use_loss_aware_depth and depth_probs is not None:
                k_val = int(rng.choice(train_depths, p=depth_probs))
            else:
                k_val = int(rng.choice(train_depths))
        else:
            k_val = 4

        per_w = None
        depth_scale = 1.0
        if is_loop and use_loss_aware_depth:
            # LMT-03 loss-aware depth weighting: protect deep d=7,8 gradients from shallow K=2 conflict
            rem = b["rem_dist"]
            excess = torch.clamp(rem - float(k_val + 1), min=0.0)
            per_w = torch.exp(-0.28 * excess)
            mean_ema = sum(ema_loss.values()) / len(ema_loss)
            rel_ema = max(0.65, min(1.5, ema_loss[k_val] / max(1e-4, mean_ema)))
            depth_scale = ((k_val / float(max(train_depths))) ** 0.5) * rel_ema

        opt.zero_grad(set_to_none=True)
        out = model(b, K=k_val)
        raw_loss, stats = compute_step_loss(out, b, per_example_weights=per_w)
        total_loss = raw_loss * depth_scale

        # Truncated BPTT over multi-step search trajectories for LCGRT-v3B-Carry (every 3rd step)
        if is_carry and (fwd_eps or bt_eps) and (step % 3 == 0):
            ep_pool = bt_eps if (bt_eps and (step % 6 == 0 or not fwd_eps)) else fwd_eps
            ep_batch = [py_rng.choice(ep_pool) for _ in range(min(ep_batch_size, len(ep_pool)))]
            step_batches = _collate_episode_step_batches(ep_batch, rng, use_symmetry_aug=use_symmetry_aug)
            k_ep = int(rng.choice((4, 6)))
            carry = None
            ep_losses = []
            for b_t, sup_t in step_batches:
                out_t = model(b_t, K=k_ep, prev_carry=carry)
                carry = out_t["carry"]  # full BPTT through m_step across search transitions!
                if sup_t.any():
                    lt, _ = compute_step_loss(out_t, b_t, sup_mask=sup_t, forb_weight=0.75)
                    ep_losses.append(lt)
            if ep_losses:
                loss_ep = torch.stack(ep_losses).mean()
                total_loss = total_loss + 0.85 * loss_ep
                ep_loss_hist.append(float(loss_ep.item()))

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        # Enforce strict ContractiveAdapter spectral norm cap ||W_s||_2 <= 0.92 on identity-centered models
        if hasattr(model, "adapter") and ws_spectral_cap > 0.0 and getattr(model, "init_mode", "") == "identity":
            s1_pre = model.adapter.enforce_ws_cap(ws_spectral_cap)
            if s1_pre > max_ws_pre_cap:
                max_ws_pre_cap = s1_pre

        sched.step()

        if is_loop:
            ema_loss[k_val] = 0.9 * ema_loss[k_val] + 0.1 * stats["loss"]
        loss_hist.append(stats["loss"])
        acc_hist.append(stats["move_acc"])
        det_mae_hist.append(stats["detour_mae"])

        if verbose and (step in (1, steps // 2, steps) or step % 90 == 0):
            print(
                f"    [{model.arch_name} s={seed}] step {step}/{steps}: "
                f"loss={np.mean(loss_hist[-20:]):.4f} acc={np.mean(acc_hist[-20:]):.4f} "
                f"det_mae={np.mean(det_mae_hist[-20:]):.3f}",
                flush=True,
            )

    model.eval()
    return {
        "arch": model.arch_name,
        "seed": seed,
        "steps": steps,
        "train_seconds": round(time.perf_counter() - t0, 2),
        "final_loss": round(float(np.mean(loss_hist[-25:])), 4),
        "final_move_acc": round(float(np.mean(acc_hist[-25:])), 4),
        "final_detour_mae": round(float(np.mean(det_mae_hist[-25:])), 4),
        "final_episode_loss": round(float(np.mean(ep_loss_hist[-10:])), 4) if ep_loss_hist else None,
        "max_ws_pre_cap": round(max_ws_pre_cap, 4),
        "ema_loss_by_depth": {str(k): round(v, 4) for k, v in ema_loss.items()},
    }

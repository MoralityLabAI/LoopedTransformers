"""Bounded search engines for Arm 1B (`LSA-02K` Equality Transport).

Includes:
  - Model-free baselines:
      1. `search_hamming_best_first` (`h(nw) + 0.10 * g`, exact Arm 1 baseline: 14/32 on val_ood @64)
      2. `search_hamming_astar`      (`g + h(nw)`)
      3. `search_bibfs_capped`       (`ppt_gym.equality_search.plan`, exact Arm 1 baseline: 3/32 on val_ood @64)
  - Neural lockstep-batched search (`batch_search_neural`):
      - `mode="policy_bf"`           : pure move-policy best-first via relative sibling regret
      - `mode="residual_astar"`      : neural Hamming-residual A* (`g_weight*g + h_neural - policy_tie*lp`)
        with exact public lower bound `0.5 * h(nw)` and per-move `delta_d`/`step_red` child estimate
      - `mode="strict_astar"`        : unweighted `1.0*g + h_neural - policy_tie*lp`
      - Full cross-step `m_step` carry propagation + backtrack feedback for `LCGRT-v3B-Carry`
        (and exact `zero_carry=True` causal ablation!)
  - Real CGRT v3 multi-context batched search (`batch_search_cgrt_v3`) + `cgrt_shuf` control.

Every found candidate proof is registered into `LeanBatchCertifier` for independent
native Lean 4.19.0 axiom-free verification.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
import random
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lcgrt_v3.common import VisitDecoupledAdapter
from ppt_gym.equality_search import plan
from ppt_gym.equality_suite import EqCase, Move, neighbors
from .dataset import EMPTY_TRANS, TransitionEvent, hamming_dist
from .lean_cert import LeanBatchCertifier
from .models import LCGRTv3BCarry, SteeringSpec, encode_single_state


CGRT_FEATURES = (
    "mean_logp",
    "max_logp",
    "min_logp",
    "ctx2_minus_ctx1",
    "ctx3_minus_ctx1",
    "agree_top1",
    "mean_step_red",
    "ctx2_sr_minus_ctx1",
    "ctx3_sr_minus_ctx1",
    "mean_delta_d",
    "dh_norm",
    "bias",
)


@dataclass
class ContextConfig:
    name: str
    K: int = 8
    radial_scale: float = 1.0
    steer: SteeringSpec | None = None
    visit_adapter: VisitDecoupledAdapter | None = None


def _reconstruct_words(parents: dict[str, str | None], end_word: str) -> list[str]:
    path = [end_word]
    while parents[path[-1]] is not None:
        path.append(parents[path[-1]])
    path.reverse()
    return path


def _collate_encoded(encs: list[dict[str, np.ndarray]]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k in encs[0]:
        out[k] = torch.from_numpy(np.stack([e[k] for e in encs], axis=0))
    return out


# ---------------------------------------------------------------------------
# 1. Model-Free Baselines (Hamming Best-First, Hamming A*, Capped BiBFS)
# ---------------------------------------------------------------------------

def search_hamming_best_first(case: EqCase, cap: int) -> dict:
    """Model-free Hamming best-first (`h(nw) + 0.10 * g`), identical to Arm 1."""
    start, goal = case.target, case.source
    if start == goal:
        return {"found": True, "expansions": 0, "words": [start], "path_len": 0}
    parents: dict[str, str | None] = {start: None}
    heap: list[tuple[float, int, str]] = [(float(hamming_dist(start, goal)), 0, start)]
    expanded: set[str] = set()
    expansions = 0

    while heap and expansions < cap:
        _, g, w = heapq.heappop(heap)
        if w in expanded:
            continue
        expanded.add(w)
        expansions += 1
        for m in neighbors(w, case.equations):
            nw = m.next_word
            if nw == goal:
                parents[nw] = w
                words = _reconstruct_words(parents, nw)
                return {"found": True, "expansions": expansions, "words": words, "path_len": len(words) - 1}
            if nw not in parents:
                parents[nw] = w
                ng = g + 1
                prio = float(hamming_dist(nw, goal)) + 0.10 * ng
                heapq.heappush(heap, (prio, ng, nw))
    return {"found": False, "expansions": expansions, "words": [], "path_len": None}


def search_hamming_astar(case: EqCase, cap: int) -> dict:
    """Model-free Hamming A* (`g + h(nw)`)."""
    start, goal = case.target, case.source
    if start == goal:
        return {"found": True, "expansions": 0, "words": [start], "path_len": 0}
    parents: dict[str, str | None] = {start: None}
    best_g: dict[str, int] = {start: 0}
    heap: list[tuple[float, int, str]] = [(float(hamming_dist(start, goal)), 0, start)]
    expanded: set[str] = set()
    expansions = 0

    while heap and expansions < cap:
        _, g, w = heapq.heappop(heap)
        if w in expanded:
            continue
        expanded.add(w)
        expansions += 1
        for m in neighbors(w, case.equations):
            nw = m.next_word
            if nw == goal:
                parents[nw] = w
                words = _reconstruct_words(parents, nw)
                return {"found": True, "expansions": expansions, "words": words, "path_len": len(words) - 1}
            ng = g + 1
            if ng < best_g.get(nw, 10**9):
                best_g[nw] = ng
                parents[nw] = w
                prio = float(ng) + float(hamming_dist(nw, goal))
                heapq.heappush(heap, (prio, ng, nw))
    return {"found": False, "expansions": expansions, "words": [], "path_len": None}


def search_bibfs_capped(case: EqCase, cap: int) -> dict:
    """Model-free exact bidirectional BFS capped at `cap` expansions via `ppt_gym.equality_search.plan`."""
    res = plan(case, cap=cap)
    return {
        "found": bool(res["found"]),
        "expansions": int(res["expansions"]),
        "words": list(res["words"]),
        "path_len": res["rewrite_distance"],
    }


# ---------------------------------------------------------------------------
# 2. Lockstep-Batched Neural Search (Policy BF, Residual-A*, Carry Support)
# ---------------------------------------------------------------------------

def _stack_carries(
    carry_list: list[tuple[torch.Tensor, torch.Tensor] | None],
    d_model: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if not any(c is not None for c in carry_list):
        return None
    ms = []
    hs = []
    for c in carry_list:
        if c is None:
            ms.append(torch.zeros((23, d_model), dtype=torch.float32))
            hs.append(torch.zeros((23, d_model), dtype=torch.float32))
        else:
            ms.append(c[0])
            hs.append(c[1])
    return torch.stack(ms, dim=0), torch.stack(hs, dim=0)


@torch.no_grad()
def batch_search_neural(
    model: nn.Module,
    cases: list[EqCase],
    cap: int,
    *,
    K: int = 8,
    mode: str = "residual_astar",
    radial_scale: float = 1.0,
    steer: SteeringSpec | None = None,
    visit_adapter: VisitDecoupledAdapter | None = None,
    zero_carry: bool = False,
    g_weight: float = 0.20,
    policy_tie_weight: float = 0.45,
    temperature: float = 1.0,
) -> list[dict]:
    """Lockstep batched neural search with exact per-case independence and optional cross-step carry.

    Modes:
      - `policy_bf`: pure move-policy best-first using relative sibling regret (zero value/Hamming term)
      - `residual_astar`: weighted neural Hamming-residual A* (`g_weight*g + h_neural(nw) - policy_tie*lp`)
      - `strict_astar`: unweighted `1.0*g + h_neural(nw) - 0.35*lp`
    """
    model.eval()
    is_carry = isinstance(model, LCGRTv3BCarry) and (not zero_carry)
    eff_gw = 1.0 if mode == "strict_astar" else g_weight
    eff_tie = 0.35 if mode == "strict_astar" else policy_tie_weight

    n = len(cases)
    results: list[dict | None] = [None] * n
    parents_list: list[dict[str, str | None]] = []
    best_g_list: list[dict[str, int]] = []
    heaps: list[list[tuple[float, int, float, int, str]]] = []
    expanded_list: list[set[str]] = []
    expansions_list = [0] * n
    push_ids = [0] * n

    # Per-node carry & transition event maps for LCGRT-v3B-Carry
    node_carries: list[dict[str, tuple[torch.Tensor, torch.Tensor] | None]] = []
    node_events: list[dict[str, TransitionEvent]] = []
    node_in_moves: list[dict[str, Move | None]] = []
    last_exp_word: list[str | None] = [None] * n
    last_exp_move: list[Move | None] = [None] * n

    for i, c in enumerate(cases):
        if c.target == c.source:
            results[i] = {"found": True, "expansions": 0, "words": [c.target], "path_len": 0}
            parents_list.append({c.target: None})
            best_g_list.append({c.target: 0})
            heaps.append([])
            expanded_list.append(set())
        else:
            parents_list.append({c.target: None})
            best_g_list.append({c.target: 0})
            heaps.append([(0.0, 0, 0.0, 0, c.target)])
            expanded_list.append(set())
        node_carries.append({c.target: None})
        node_events.append({c.target: EMPTY_TRANS})
        node_in_moves.append({c.target: None})

    while True:
        to_eval_meta: list[tuple[int, str, int, float, tuple[Move, ...]]] = []
        encs: list[dict[str, np.ndarray]] = []
        eval_carries: list[tuple[torch.Tensor, torch.Tensor] | None] = []

        for i in range(n):
            if results[i] is not None:
                continue
            c = cases[i]
            heap = heaps[i]
            expanded = expanded_list[i]
            popped = None
            while heap and expansions_list[i] < cap:
                item = heapq.heappop(heap)
                if item[4] not in expanded:
                    popped = item
                    break
            if popped is None:
                results[i] = {"found": False, "expansions": expansions_list[i], "words": [], "path_len": None}
                continue

            _, g, cum_regret, _, w = popped
            expanded.add(w)
            expansions_list[i] += 1
            cands = neighbors(w, c.equations)
            if not cands:
                if not heap or expansions_list[i] >= cap:
                    results[i] = {"found": False, "expansions": expansions_list[i], "words": [], "path_len": None}
                continue

            hit_goal = False
            for m in cands:
                if m.next_word == c.source:
                    parents_list[i][c.source] = w
                    words = _reconstruct_words(parents_list[i], c.source)
                    results[i] = {
                        "found": True,
                        "expansions": expansions_list[i],
                        "words": words,
                        "path_len": len(words) - 1,
                    }
                    hit_goal = True
                    break
            if hit_goal:
                continue

            if expansions_list[i] >= cap:
                results[i] = {"found": False, "expansions": expansions_list[i], "words": [], "path_len": None}
                continue

            ev = node_events[i].get(w, EMPTY_TRANS)
            # Detect real search backtrack (heap switched away from previous branch!)
            if is_carry and last_exp_word[i] is not None and parents_list[i].get(w) != last_exp_word[i]:
                dead_m = last_exp_move[i]
                ev = TransitionEvent(
                    last_pos=ev.last_pos,
                    last_rule=ev.last_rule,
                    last_dh=ev.last_dh,
                    was_progress=False,
                    was_backtrack=True,
                    dead_pos=dead_m.position if dead_m is not None else -1,
                    dead_rule=dead_m.rule if dead_m is not None else -1,
                )
            last_exp_word[i] = w
            last_exp_move[i] = node_in_moves[i].get(w)

            to_eval_meta.append((i, w, g, cum_regret, cands))
            encs.append(encode_single_state(w, c.source, c.equations, cands, event=ev))
            if is_carry:
                eval_carries.append(node_carries[i].get(w))

        if not to_eval_meta:
            if not any(r is None for r in results):
                break
            continue

        batch = _collate_encoded(encs)
        prev_carry_t = _stack_carries(eval_carries, model.d_model) if is_carry else None
        out = model(
            batch,
            K=K,
            prev_carry=prev_carry_t,
            radial_scale=radial_scale,
            steer=steer,
            visit_adapter=visit_adapter,
            zero_carry=zero_carry,
        )

        logits_all = out["move_logits"]
        sr_all = torch.sigmoid(out["step_red_logits"])
        dd_all = out["delta_d_pred"]
        det_all = out["detour_pred"].tolist()
        next_carry_pair = out.get("carry_detached") if is_carry else None
        inv_t = 1.0 / max(1e-3, temperature)

        for b_pos, (i, w, g, cum_regret, cands) in enumerate(to_eval_meta):
            c = cases[i]
            n_c = len(cands)
            lp_list = F.log_softmax(logits_all[b_pos, :n_c] * inv_t, dim=-1).tolist()
            max_lp = max(lp_list)
            sr_list = sr_all[b_pos, :n_c].tolist()
            dd_list = dd_all[b_pos, :n_c].tolist()
            h_w = hamming_dist(w, c.source)
            det_w = float(det_all[b_pos])
            d_est_w = max(0.5 * float(h_w), float(h_w) + det_w)

            parents = parents_list[i]
            best_g = best_g_list[i]
            heap = heaps[i]
            c_pair = (
                (next_carry_pair[0][b_pos].cpu(), next_carry_pair[1][b_pos].cpu())
                if next_carry_pair is not None
                else None
            )

            for m, lp, p_red, dd in zip(cands, lp_list, sr_list, dd_list):
                nw = m.next_word
                ng = g + 1
                if nw not in parents or ng < best_g.get(nw, 10**9):
                    parents[nw] = w
                    best_g[nw] = ng
                    new_regret = cum_regret + (max_lp - lp)
                    h_nw = hamming_dist(nw, c.source)
                    if mode == "policy_bf":
                        prio = new_regret + 0.08 * ng
                    else:
                        step_delta = 0.5 * float(dd) + 0.5 * (1.0 - 2.0 * float(p_red))
                        h_child = max(0.5 * float(h_nw), d_est_w + step_delta)
                        prio = eff_gw * float(ng) + h_child - eff_tie * float(lp)

                    if is_carry:
                        dh = float(h_nw - h_w)
                        node_carries[i][nw] = c_pair
                        node_events[i][nw] = TransitionEvent(
                            last_pos=m.position,
                            last_rule=m.rule,
                            last_dh=dh,
                            was_progress=(dh < 0),
                            was_backtrack=False,
                        )
                        node_in_moves[i][nw] = m

                    push_ids[i] += 1
                    heapq.heappush(heap, (prio, ng, new_regret, push_ids[i], nw))

    return [r if r is not None else {"found": False, "expansions": cap, "words": [], "path_len": None} for r in results]


# ---------------------------------------------------------------------------
# 3. Real CGRT v3 Multi-Context Lockstep Search (+ Sibling-Shuffled Control)
# ---------------------------------------------------------------------------

def build_cgrt_candidate_features(
    ctx_lps: np.ndarray,      # [C, n_cands]
    ctx_srs: np.ndarray,      # [C, n_cands]
    ctx_dds: np.ndarray,      # [C, n_cands]
    dh_norms: list[float],    # [n_cands]
) -> list[dict[str, float]]:
    """Compute CGRT_FEATURES for every candidate move of a state across C contexts."""
    C, n_c = ctx_lps.shape
    top_per_ctx = ctx_lps.argmax(axis=1)
    feats: list[dict[str, float]] = []
    for j in range(n_c):
        lp1 = float(ctx_lps[0, j])
        lp2 = float(ctx_lps[1, j]) if C > 1 else lp1
        lp3 = float(ctx_lps[2, j]) if C > 2 else lp2
        sr1 = float(ctx_srs[0, j])
        sr2 = float(ctx_srs[1, j]) if C > 1 else sr1
        sr3 = float(ctx_srs[2, j]) if C > 2 else sr2
        feats.append(
            {
                "mean_logp": float(ctx_lps[:, j].mean()),
                "max_logp": float(ctx_lps[:, j].max()),
                "min_logp": float(ctx_lps[:, j].min()),
                "ctx2_minus_ctx1": lp2 - lp1,
                "ctx3_minus_ctx1": lp3 - lp1,
                "agree_top1": float((top_per_ctx == j).mean()),
                "mean_step_red": float(ctx_srs[:, j].mean()),
                "ctx2_sr_minus_ctx1": sr2 - sr1,
                "ctx3_sr_minus_ctx1": sr3 - sr1,
                "mean_delta_d": float(ctx_dds[:, j].mean()),
                "dh_norm": float(dh_norms[j]),
                "bias": 1.0,
            }
        )
    return feats


@torch.no_grad()
def batch_search_cgrt_v3(
    model: nn.Module,
    cases: list[EqCase],
    cap: int,
    *,
    contexts: list[ContextConfig],
    branch_w: dict[str, float] | None = None,
    shuffle_siblings: bool = False,
    seed: int = 17,
    g_weight: float = 0.20,
    policy_tie_weight: float = 0.45,
) -> list[dict]:
    """Lockstep batched CGRT v3 search combining mechanistically distinct contexts via learned branch scorer."""
    model.eval()
    rng = random.Random(seed)
    n = len(cases)
    results: list[dict | None] = [None] * n
    parents_list: list[dict[str, str | None]] = []
    best_g_list: list[dict[str, int]] = []
    heaps: list[list[tuple[float, int, int, str]]] = []
    expanded_list: list[set[str]] = []
    expansions_list = [0] * n
    push_ids = [0] * n

    for i, c in enumerate(cases):
        if c.target == c.source:
            results[i] = {"found": True, "expansions": 0, "words": [c.target], "path_len": 0}
            parents_list.append({c.target: None})
            best_g_list.append({c.target: 0})
            heaps.append([])
            expanded_list.append(set())
        else:
            parents_list.append({c.target: None})
            best_g_list.append({c.target: 0})
            heaps.append([(0.0, 0, 0, c.target)])
            expanded_list.append(set())

    while True:
        to_eval_meta: list[tuple[int, str, int, tuple[Move, ...]]] = []
        encs: list[dict[str, np.ndarray]] = []

        for i in range(n):
            if results[i] is not None:
                continue
            c = cases[i]
            heap = heaps[i]
            expanded = expanded_list[i]
            popped = None
            while heap and expansions_list[i] < cap:
                item = heapq.heappop(heap)
                if item[3] not in expanded:
                    popped = item
                    break
            if popped is None:
                results[i] = {"found": False, "expansions": expansions_list[i], "words": [], "path_len": None}
                continue

            _, g, _, w = popped
            expanded.add(w)
            expansions_list[i] += 1
            cands = neighbors(w, c.equations)
            if not cands:
                if not heap or expansions_list[i] >= cap:
                    results[i] = {"found": False, "expansions": expansions_list[i], "words": [], "path_len": None}
                continue

            hit_goal = False
            for m in cands:
                if m.next_word == c.source:
                    parents_list[i][c.source] = w
                    words = _reconstruct_words(parents_list[i], c.source)
                    results[i] = {
                        "found": True,
                        "expansions": expansions_list[i],
                        "words": words,
                        "path_len": len(words) - 1,
                    }
                    hit_goal = True
                    break
            if hit_goal:
                continue

            if expansions_list[i] >= cap:
                results[i] = {"found": False, "expansions": expansions_list[i], "words": [], "path_len": None}
                continue

            to_eval_meta.append((i, w, g, cands))
            encs.append(encode_single_state(w, c.source, c.equations, cands))

        if not to_eval_meta:
            if not any(r is None for r in results):
                break
            continue

        batch = _collate_encoded(encs)
        ctx_outs = [
            model(
                batch,
                K=cfg.K,
                radial_scale=cfg.radial_scale,
                steer=cfg.steer,
                visit_adapter=cfg.visit_adapter,
            )
            for cfg in contexts
        ]

        for b_pos, (i, w, g, cands) in enumerate(to_eval_meta):
            c = cases[i]
            n_c = len(cands)
            h_w = hamming_dist(w, c.source)
            ctx_lps = np.stack(
                [F.log_softmax(o["move_logits"][b_pos, :n_c], dim=-1).cpu().numpy() for o in ctx_outs],
                axis=0,
            )
            ctx_srs = np.stack(
                [torch.sigmoid(o["step_red_logits"][b_pos, :n_c]).cpu().numpy() for o in ctx_outs],
                axis=0,
            )
            ctx_dds = np.stack(
                [o["delta_d_pred"][b_pos, :n_c].cpu().numpy() for o in ctx_outs],
                axis=0,
            )
            mean_det = float(np.mean([o["detour_pred"][b_pos].item() for o in ctx_outs]))
            d_est_w = max(0.5 * float(h_w), float(h_w) + mean_det)
            dh_norms = [(hamming_dist(m.next_word, c.source) - h_w) / 2.0 for m in cands]
            feats = build_cgrt_candidate_features(ctx_lps, ctx_srs, ctx_dds, dh_norms)

            scores_lp: list[float] = []
            step_deltas: list[float] = []
            for j, f in enumerate(feats):
                if branch_w is not None:
                    z = sum(branch_w[k] * f[k] for k in CGRT_FEATURES)
                    z_cl = max(-30.0, min(30.0, z))
                    p_opt = 1.0 / (1.0 + math.exp(-z_cl))
                    lp_eff = -math.log1p(math.exp(-z_cl))
                    sd_eff = 0.5 * f["mean_delta_d"] + 0.5 * (1.0 - 2.0 * p_opt)
                else:
                    lp_eff = f["mean_logp"]
                    sd_eff = 0.5 * f["mean_delta_d"] + 0.5 * (1.0 - 2.0 * f["mean_step_red"])
                scores_lp.append(lp_eff)
                step_deltas.append(sd_eff)

            if shuffle_siblings and n_c > 1:
                perm_idx = list(range(n_c))
                rng.shuffle(perm_idx)
                scores_lp = [scores_lp[p] for p in perm_idx]
                step_deltas = [step_deltas[p] for p in perm_idx]

            parents = parents_list[i]
            best_g = best_g_list[i]
            heap = heaps[i]
            for m, lp_eff, sd_eff in zip(cands, scores_lp, step_deltas):
                nw = m.next_word
                ng = g + 1
                if nw not in parents or ng < best_g.get(nw, 10**9):
                    parents[nw] = w
                    best_g[nw] = ng
                    h_nw = hamming_dist(nw, c.source)
                    h_child = max(0.5 * float(h_nw), d_est_w + sd_eff)
                    prio = g_weight * float(ng) + h_child - policy_tie_weight * float(lp_eff)
                    push_ids[i] += 1
                    heapq.heappush(heap, (prio, ng, push_ids[i], nw))

    return [r if r is not None else {"found": False, "expansions": cap, "words": [], "path_len": None} for r in results]


# ---------------------------------------------------------------------------
# 4. Multi-Cap Suite Runners & Certified Summaries
# ---------------------------------------------------------------------------

def _register_multi_cap_results(
    cases: list[EqCase],
    res_list: list[dict],
    caps: tuple[int, ...],
    certifier: LeanBatchCertifier,
) -> dict[int, list[dict]]:
    per_cap_records: dict[int, list[dict]] = {c: [] for c in caps}
    for case, res_max in zip(cases, res_list):
        cert_key_max = None
        if res_max["found"]:
            cert_key_max, _ = certifier.register(case, res_max["words"])
        for c in caps:
            found_c = bool(res_max["found"] and res_max["expansions"] <= c)
            per_cap_records[c].append(
                {
                    "root": case.root,
                    "found": found_c,
                    "expansions": min(res_max["expansions"], c),
                    "path_len": res_max["path_len"] if found_c else None,
                    "cert_key": cert_key_max if found_c else None,
                }
            )
    return per_cap_records


def run_neural_suite_multi_cap(
    model: nn.Module,
    cases: list[EqCase],
    caps: tuple[int, ...] = (16, 32, 64),
    *,
    certifier: LeanBatchCertifier,
    K: int = 8,
    mode: str = "residual_astar",
    radial_scale: float = 1.0,
    steer: SteeringSpec | None = None,
    visit_adapter: VisitDecoupledAdapter | None = None,
    zero_carry: bool = False,
) -> dict[int, list[dict]]:
    max_cap = max(caps)
    res_list = batch_search_neural(
        model,
        cases,
        max_cap,
        K=K,
        mode=mode,
        radial_scale=radial_scale,
        steer=steer,
        visit_adapter=visit_adapter,
        zero_carry=zero_carry,
    )
    return _register_multi_cap_results(cases, res_list, caps, certifier)


def run_cgrt_suite_multi_cap(
    model: nn.Module,
    cases: list[EqCase],
    caps: tuple[int, ...] = (16, 32, 64),
    *,
    certifier: LeanBatchCertifier,
    contexts: list[ContextConfig],
    branch_w: dict[str, float] | None = None,
    shuffle_siblings: bool = False,
    seed: int = 17,
) -> dict[int, list[dict]]:
    max_cap = max(caps)
    res_list = batch_search_cgrt_v3(
        model,
        cases,
        max_cap,
        contexts=contexts,
        branch_w=branch_w,
        shuffle_siblings=shuffle_siblings,
        seed=seed,
    )
    return _register_multi_cap_results(cases, res_list, caps, certifier)


def run_search_suite_multi_cap(
    cases: list[EqCase],
    caps: tuple[int, ...] = (16, 32, 64),
    *,
    search_fn: Callable[[EqCase, int], dict],
    certifier: LeanBatchCertifier,
) -> dict[int, list[dict]]:
    max_cap = max(caps)
    per_cap_records: dict[int, list[dict]] = {c: [] for c in caps}
    is_bibfs = search_fn is search_bibfs_capped
    for case in cases:
        if is_bibfs:
            for c in caps:
                res = search_fn(case, c)
                cert_key = None
                if res["found"]:
                    cert_key, _ = certifier.register(case, res["words"])
                per_cap_records[c].append(
                    {
                        "root": case.root,
                        "found": res["found"],
                        "expansions": res["expansions"],
                        "path_len": res["path_len"],
                        "cert_key": cert_key,
                    }
                )
        else:
            res_max = search_fn(case, max_cap)
            cert_key_max = None
            if res_max["found"]:
                cert_key_max, _ = certifier.register(case, res_max["words"])
            for c in caps:
                found_c = bool(res_max["found"] and res_max["expansions"] <= c)
                per_cap_records[c].append(
                    {
                        "root": case.root,
                        "found": found_c,
                        "expansions": min(res_max["expansions"], c),
                        "path_len": res_max["path_len"] if found_c else None,
                        "cert_key": cert_key_max if found_c else None,
                    }
                )
    return per_cap_records


def summarize_certified_records(records: list[dict], certifier: LeanBatchCertifier) -> dict:
    """Compute Lean-certified closure metrics AFTER `certifier.certify_all_standalone()`."""
    n = len(records)
    proposed = sum(1 for r in records if r["found"])
    certified = sum(1 for r in records if r["found"] and r["cert_key"] and certifier.is_verified(r["cert_key"]))
    cert_exps = [
        r["expansions"] for r in records if r["found"] and r["cert_key"] and certifier.is_verified(r["cert_key"])
    ]
    cert_lens = [
        r["path_len"]
        for r in records
        if r["found"] and r["cert_key"] and certifier.is_verified(r["cert_key"]) and r["path_len"] is not None
    ]
    return {
        "n_cases": n,
        "proposed_closures": proposed,
        "certified_closures": certified,
        "certified_rate": round(certified / max(1, n), 4),
        "mean_expansions_solved": round(sum(cert_exps) / len(cert_exps), 2) if cert_exps else None,
        "mean_path_len_solved": round(sum(cert_lens) / len(cert_lens), 2) if cert_lens else None,
    }

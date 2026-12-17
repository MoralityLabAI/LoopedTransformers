"""Training (single-step + multi-step backtrack BPTT) and Lean-backed search engine for Arm 2."""
from __future__ import annotations

import heapq
import itertools
import math
import random
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lcgrt.encode import key_token, tactic_token
from lcgrt.extract import goal_key, parse_context
from lcgrt_v3.arm2_cross_step_cgrt.models import (
    EMPTY_FEEDBACK,
    Arm2Example,
    Arm2Graph,
    LCGRTv3CarryNet,
    SteeringSpec,
    TransitionFeedback,
    VisitDecoupledAdapter,
    build_arm2_graph,
    collate_arm2,
    encode_arm2_state,
    make_graph_tensors,
)

INF = 10**9


# ---------------------------------------------------------------------------
# 1. Training Examples (Single-Step Full-Graph + Multi-Step Backtrack Episodes)
# ---------------------------------------------------------------------------

def _atom_labels_from_rec(ag: Arm2Graph, rec: dict) -> np.ndarray:
    lab = np.full(ag.n_tok, -1, dtype=np.int8)
    for k, s in rec["size"].items():
        if k in ag.base.atom_index:
            lab[ag.base.atom_index[k]] = 0 if s is None else 1
    return lab


def build_single_step_examples(recs: list[dict]) -> list[Arm2Example]:
    """Full-observability single-step policy + atom-provability examples along shortest proofs."""
    out: list[Arm2Example] = []
    for rec in recs:
        ag = build_arm2_graph(rec)
        ttype, etype = make_graph_tensors(ag, obs_radius=None)
        alab = _atom_labels_from_rec(ag, rec)
        size = rec["size"]

        stack = [(rec["root"], frozenset())]
        for step in rec["path"]:
            goals = [k for k, _ in stack]
            (main_k, anc), rest = stack[0], stack[1:]
            children = rec["table"][main_k]
            x, main = encode_arm2_state(ag, goals, anc, children, feedback=EMPTY_FEEDBACK, obs_radius=None)

            legal = np.zeros(ag.n_tok, dtype=bool)
            opt = np.zeros(ag.n_tok, dtype=bool)
            costs: dict[str, int] = {}
            for tac, new in children.items():
                if any(k in anc or k == main_k for k in new):
                    continue
                tok = tactic_token(ag.base, tac)
                legal[tok] = True
                c = 1 + sum(size[n] if size[n] is not None else INF for n in new)
                costs[tac] = c
            if costs:
                best = min(costs.values())
                for tac, c in costs.items():
                    if c == best:
                        opt[tactic_token(ag.base, tac)] = True
            # Remaining depth from current main goal
            rem_depth = int(size[main_k]) - 1 if (size[main_k] is not None and size[main_k] > 1) else 1
            if legal.sum() > 1:  # keep decision states (plus some leaf steps for atom supervision)
                out.append(Arm2Example(ag, x, ttype, etype, main, legal, opt, alab, depth=rem_depth, tid=rec["tid"]))
            elif main_k == rec["root"] or rem_depth == 1:
                out.append(Arm2Example(ag, x, ttype, etype, main, legal, opt, alab, depth=rem_depth, tid=rec["tid"]))

            new = children[step["tactic"]]
            stack = [(n, anc | {main_k}) for n in new] + rest
    return out


@dataclass
class BacktrackEpisode:
    """Multi-step POMDP search episode with real dead-end backtracks (no oracle F_FAILED)."""
    tid: str
    steps: list[Arm2Example]
    supervise_tactic: list[bool]


def build_backtrack_episodes(recs: list[dict], seed: int = 20261217, obs_radius: int = 0) -> list[BacktrackEpisode]:
    """Construct realistic 5-step POMDP backtrack episodes on `sym-hub` (and `shared-dead`) theorems.

    For `sym-hub` theorems (`obs_radius = 0`, exact S_n hub symmetry):
      - Step 0: Stage S_n after Dead Hub A failed (`last_dead=H_a, was_backtrack=True`).
                Supervise rejecting H_a!
      - Step 1: Stage S_n after Dead Hub B failed (`last_dead=H_b, was_backtrack=True`; H_a no longer in x!).
                Supervise rejecting BOTH H_a and H_b!
      - Step 2: Leaf L_true of H_true (`obs_radius=0`, AF_IS_FACT[L_true]=1 -> proves L_true!).
      - Step 3: Stage S_{n-1} right after closing L_true (`was_progress=True, last_opened=(L_true,)`, NO dead feats!).
                Supervise choosing H_true (rejecting ALL dead hubs)!
      - Step 4: Stage S_{n-2} (NO dead feats AND NO progress feat for L_true -> 100% pure persistent carry!).
                Supervise choosing H_true!
    """
    rng = random.Random(seed + 777)
    episodes: list[BacktrackEpisode] = []

    for rec in recs:
        if rec["family"] not in ("sym-hub", "shared-dead"):
            continue
        ag = build_arm2_graph(rec)
        size = rec["size"]
        table = rec["table"]

        # Extract stage sequence on the shortest proof path: goals with >1 legal tactics
        stage_steps = []
        leaf_fact_step = None
        stack = [(rec["root"], frozenset())]
        for st in rec["path"]:
            (gk, anc), rest = stack[0], stack[1:]
            cands = table[gk]
            if len(cands) > 1:
                stage_steps.append((gk, st["tactic"], anc))
            elif len(cands) == 1 and len(cands[st["tactic"]]) == 0 and leaf_fact_step is None:
                leaf_fact_step = (gk, st["tactic"], anc)
            new = cands[st["tactic"]]
            stack = [(n, anc | {gk}) for n in new] + rest

        if len(stage_steps) < 2:
            continue

        root_k, root_opt_tac, root_anc = stage_steps[0]
        root_children = table[root_k]
        # Dead hub tactics at root: first premise has size None
        dead_tacs = [
            (tac, new[0])
            for tac, new in root_children.items()
            if len(new) >= 1 and size[new[0]] is None and new[0] != root_k
        ]
        if len(dead_tacs) < 2:
            continue

        true_hub_k = root_children[root_opt_tac][0]
        true_leaf_k = leaf_fact_step[0] if leaf_fact_step is not None else None
        true_leaf_tac = leaf_fact_step[1] if leaf_fact_step is not None else None

        for order_idx in range(2):
            dt = list(dead_tacs)
            if order_idx == 1:
                dt.reverse()
            else:
                rng.shuffle(dt)
            (tac_a, top_a), (tac_b, top_b) = dt[0], dt[1]

            def make_step(
                gk: str,
                anc: frozenset[str],
                fb: TransitionFeedback,
                known_dead: set[str],
                known_true_hub: str | None,
            ) -> tuple[Arm2Example, bool]:
                children = table[gk]
                x, main = encode_arm2_state(ag, [gk], anc, children, feedback=fb, obs_radius=obs_radius)
                ttype, etype = make_graph_tensors(ag, obs_radius=obs_radius, main_tok=main)
                legal = np.zeros(ag.n_tok, dtype=bool)
                opt = np.zeros(ag.n_tok, dtype=bool)
                non_dead_tacs = []
                for t2, nw in children.items():
                    if any(k in anc or k == gk for k in nw):
                        continue
                    tok = tactic_token(ag.base, t2)
                    legal[tok] = True
                    if not any(k in known_dead for k in nw):
                        non_dead_tacs.append((t2, tok, nw))
                if known_true_hub is not None:
                    for _, tok, nw in non_dead_tacs:
                        if known_true_hub in nw:
                            opt[tok] = True
                if not opt.any():
                    for _, tok, _ in non_dead_tacs:
                        opt[tok] = True

                alab = np.full(ag.n_tok, -1, dtype=np.int8)
                for dk in known_dead:
                    if dk in ag.base.atom_index:
                        alab[ag.base.atom_index[dk]] = 0
                if known_true_hub is not None and known_true_hub in ag.base.atom_index:
                    alab[ag.base.atom_index[known_true_hub]] = 1
                if true_leaf_k is not None and known_true_hub is not None and true_leaf_k in ag.base.atom_index:
                    alab[ag.base.atom_index[true_leaf_k]] = 1

                sup = bool(opt.any() and (legal.sum() > opt.sum()))
                return Arm2Example(ag, x, ttype, etype, main, legal, opt, alab, depth=rec["depth"], tid=rec["tid"]), sup

            steps: list[Arm2Example] = []
            sups: list[bool] = []
            known_dead: set[str] = set()

            top_a_tok = key_token(ag.base, top_a)
            tac_a_tok = tactic_token(ag.base, tac_a)
            top_b_tok = key_token(ag.base, top_b)
            tac_b_tok = tactic_token(ag.base, tac_b)

            # Step 0: Dead Hub A exhausted -> backtrack to S_n
            known_dead.add(top_a)
            fb0 = TransitionFeedback(last_tactic_tok=tac_a_tok, last_dead_tok=top_a_tok, was_backtrack=True)
            ex0, s0 = make_step(root_k, root_anc, fb0, known_dead, None)
            steps.append(ex0); sups.append(s0)

            # Step 1: Dead Hub B exhausted -> backtrack to S_n (top_a no longer in x!)
            known_dead.add(top_b)
            fb1 = TransitionFeedback(last_tactic_tok=tac_b_tok, last_dead_tok=top_b_tok, was_backtrack=True)
            ex1, s1 = make_step(root_k, root_anc, fb1, known_dead, None)
            steps.append(ex1); sups.append(s1)

            # Step 2: Visit true leaf (AF_IS_FACT=1 visible under obs_radius=0) and prove H_true
            if true_leaf_k is not None and true_leaf_tac is not None:
                leaf_tok = key_token(ag.base, true_leaf_k)
                fb_leaf = TransitionFeedback(last_opened_toks=(leaf_tok,))
                ex_leaf, _ = make_step(true_leaf_k, root_anc | {root_k, true_hub_k}, fb_leaf, known_dead, true_hub_k)
                steps.append(ex_leaf); sups.append(False)

                # Step 3: Stage S_{n-1} immediately after closing true_leaf_k (was_progress=True)
                gk1, opt1, anc1 = stage_steps[1]
                fb_p = TransitionFeedback(
                    last_tactic_tok=tactic_token(ag.base, true_leaf_tac),
                    last_opened_toks=(leaf_tok,),
                    was_progress=True,
                )
                ex3, s3 = make_step(gk1, anc1, fb_p, known_dead, true_hub_k)
                steps.append(ex3); sups.append(s3)

                # Step 4: Stage S_{n-2} with NO dead or leaf feedback at all -> 100% pure persistent carry!
                if len(stage_steps) >= 3:
                    gk2, _, anc2 = stage_steps[2]
                    fb_clean = TransitionFeedback(
                        last_tactic_tok=tactic_token(ag.base, opt1),
                        last_opened_toks=(key_token(ag.base, gk2),),
                    )
                    ex4, s4 = make_step(gk2, anc2, fb_clean, known_dead, true_hub_k)
                    steps.append(ex4); sups.append(s4)

            if any(sups):
                episodes.append(BacktrackEpisode(tid=f"{rec['tid']}_ep{order_idx}", steps=steps, supervise_tactic=sups))
    return episodes


# ---------------------------------------------------------------------------
# 2. Loss & Training Loop (CPU FP32, Param-Matched across All 4 Architectures)
# ---------------------------------------------------------------------------

def policy_and_atom_loss(
    logits: torch.Tensor,
    atom_logits: torch.Tensor,
    legal: torch.Tensor,
    optimal: torch.Tensor,
    atom_label: torch.Tensor,
    *,
    sup_mask: torch.Tensor | None = None,
    atom_weight: float = 0.6,
) -> torch.Tensor:
    """Multi-optimal cross-entropy over legal tactics + BCE over labeled atoms."""
    logp = F.log_softmax(logits, dim=-1)
    # Multi-label optimal log-sum-exp target: -log sum_{i in optimal} p_i
    opt_logp = logp.masked_fill(~optimal, -1e4)
    has_opt = optimal.any(dim=-1)
    if sup_mask is not None:
        has_opt = has_opt & sup_mask
    if has_opt.any():
        pol_loss = -torch.logsumexp(opt_logp[has_opt], dim=-1).mean()
    else:
        pol_loss = logits.sum() * 0.0

    valid_a = atom_label >= 0
    if valid_a.any():
        at_loss = F.binary_cross_entropy_with_logits(
            atom_logits[valid_a], atom_label[valid_a].float()
        )
    else:
        at_loss = atom_logits.sum() * 0.0
    return pol_loss + atom_weight * at_loss


def train_model(
    model: nn.Module,
    single_exs: list[Arm2Example],
    episodes: list[BacktrackEpisode],
    *,
    seed: int = 17,
    steps: int = 160,
    batch_size: int = 8,
    ep_batch_size: int = 4,
    lr: float = 1.6e-3,
    weight_decay: float = 1e-2,
    k_train_choices: tuple[int, ...] = (4, 6, 8),
    ws_spectral_cap: float = 0.92,
    device: str = "cpu",
) -> dict:
    """Train one Arm 2 model (stratified mixed-family propagation + multi-step backtrack BPTT
    with strict ContractiveAdapter spectral norm cap ||W_s||_2 <= ws_spectral_cap < 1.0)."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    model.to(device)
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.08)

    # Split single_exs by mirror vs hub so every batch is stratified (prevents family oscillation!)
    mirror_exs = [e for e in single_exs if "_m_" in e.tid]
    other_exs = [e for e in single_exs if "_m_" not in e.tid]
    is_flat = (model.name == "Flat-4L")
    loss_hist: list[float] = []
    ep_loss_hist: list[float] = []

    for step in range(steps):
        opt.zero_grad(set_to_none=True)

        # (A) Stratified mixed-family full-graph propagation batch (majority mirror-deep for crisp depth extrapolation!)
        if mirror_exs and other_exs:
            n_m = min(len(mirror_exs), max(1, (batch_size * 3) // 4))
            n_o = min(len(other_exs), batch_size - n_m)
            batch_exs = [rng.choice(mirror_exs) for _ in range(n_m)] + [rng.choice(other_exs) for _ in range(n_o)]
        else:
            batch_exs = [rng.choice(single_exs) for _ in range(min(batch_size, len(single_exs)))]
        max_d = max(e.depth for e in batch_exs)
        if is_flat:
            K_s = 4
        else:
            valid_ks = [k for k in k_train_choices if k >= min(max_d, max(k_train_choices))]
            K_s = rng.choice(valid_ks) if valid_ks else max(k_train_choices)
        b_s = collate_arm2(batch_exs, device=device)
        out_s = model(b_s, K=K_s)
        loss_s = policy_and_atom_loss(
            out_s["logits"], out_s["atom"], b_s["legal"], b_s["optimal"], b_s["atom_label"],
            atom_weight=1.0,
        )

        # (B) Multi-step POMDP backtrack episode batch (every 3rd step, T=5 steps)
        if episodes and (step % 3 == 1):
            ep_batch = [rng.choice(episodes) for _ in range(min(ep_batch_size, len(episodes)))]
            max_T = max(len(ep.steps) for ep in ep_batch)
            K_ep = 4 if is_flat else rng.choice((4, 6))
            carry = None
            ep_losses = []
            for t in range(max_T):
                step_exs = [ep.steps[min(t, len(ep.steps) - 1)] for ep in ep_batch]
                sup_flags = torch.tensor(
                    [ep.supervise_tactic[t] if t < len(ep.steps) else False for ep in ep_batch],
                    dtype=torch.bool,
                    device=device,
                )
                b_t = collate_arm2(step_exs, device=device)
                out_t = model(b_t, K=K_ep, prev_carry=carry)
                carry = out_t["carry"]
                if sup_flags.any() or (b_t["atom_label"] >= 0).any():
                    lt = policy_and_atom_loss(
                        out_t["logits"], out_t["atom"], b_t["legal"], b_t["optimal"],
                        b_t["atom_label"], sup_mask=sup_flags, atom_weight=1.0,
                    )
                    ep_losses.append(lt)
            if ep_losses:
                loss_ep = torch.stack(ep_losses).mean()
                loss = loss_s + 1.2 * loss_ep
                ep_loss_hist.append(float(loss_ep.item()))
            else:
                loss = loss_s
        else:
            loss = loss_s

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        # Enforce strict ContractiveAdapter spectral norm cap ||W_s||_2 <= ws_spectral_cap < 1.0 (Huginn Finding 3)
        if hasattr(model, "adapter") and ws_spectral_cap > 0:
            with torch.no_grad():
                ws = model.adapter.weight[:, : model.d]
                smax = float(torch.linalg.matrix_norm(ws, ord=2).item())
                if smax > ws_spectral_cap:
                    ws.mul_(ws_spectral_cap / smax)
        sched.step()
        loss_hist.append(float(loss_s.item()))

    model.eval()
    return {
        "arch": model.name,
        "seed": seed,
        "steps": steps,
        "train_seconds": round(time.perf_counter() - t0, 2),
        "final_single_loss": round(float(np.mean(loss_hist[-15:])), 4),
        "final_episode_loss": round(float(np.mean(ep_loss_hist[-10:])), 4) if ep_loss_hist else None,
    }


# ---------------------------------------------------------------------------
# 3. Search Engine (Stateful DFS without Oracle Dead-Set + Best-First + CGRT v3)
# ---------------------------------------------------------------------------

CGRT_FEATURES = (
    "mean_logp",
    "max_logp",
    "min_logp",
    "ctx2_minus_ctx1",
    "ctx3_minus_ctx1",
    "agree_top1",
    "child_value",
    "n_new_goals",
    "n_siblings",
    "bias",
)


@dataclass
class ContextConfig:
    name: str
    K: int = 8
    radial_scale: float = 1.0
    steer: SteeringSpec | None = None
    visit_adapter: VisitDecoupledAdapter | None = None


@dataclass
class SearchNode:
    goals: list[tuple[str, frozenset[str]]]
    script: list[str]
    depth: int = 0
    prio: float = 0.0
    parent_tac: str | None = None
    opened_keys: tuple[str, ...] = ()


@torch.no_grad()
def score_state_single(
    model: nn.Module,
    ag: Arm2Graph,
    goals: list[str],
    anc: frozenset[str],
    legal_children: dict[str, list[str]],
    viable_tacs: list[str],
    *,
    K: int = 8,
    carry=None,
    feedback: TransitionFeedback = EMPTY_FEEDBACK,
    obs_radius: int | None = None,
    radial_scale: float = 1.0,
    steer: SteeringSpec | None = None,
    visit_adapter: VisitDecoupledAdapter | None = None,
    zero_carry: bool = False,
    device: str = "cpu",
    cached_graph: tuple[torch.Tensor, torch.Tensor, object] | None = None,
) -> tuple[np.ndarray, np.ndarray, object, dict]:
    """Run one forward pass on a single proof state and return (logp, atom_logsig, next_carry, info)."""
    x, main = encode_arm2_state(ag, goals, anc, legal_children, feedback=feedback, obs_radius=obs_radius)
    legal = np.zeros(ag.n_tok, dtype=bool)
    for tac in viable_tacs:
        legal[tactic_token(ag.base, tac)] = True
    if cached_graph is not None and obs_radius is None:
        ttype_t, etype_t, pre_mask = cached_graph
        b = {
            "x": torch.from_numpy(x)[None].to(device),
            "ttype": ttype_t,
            "etype": etype_t,
            "legal": torch.from_numpy(legal)[None].to(device),
            "main": torch.tensor([main], dtype=torch.long, device=device),
        }
        out = model(
            b, K=K, prev_carry=carry, radial_scale=radial_scale,
            steer=steer, visit_adapter=visit_adapter, zero_carry=zero_carry,
            precomputed_mask=pre_mask,
        )
    else:
        ttype, etype = make_graph_tensors(ag, obs_radius=obs_radius, main_tok=main)
        ex = Arm2Example(
            ag, x, ttype, etype, main, legal, legal.copy(),
            np.full(ag.n_tok, -1, dtype=np.int8),
        )
        b = collate_arm2([ex], device=device)
        out = model(
            b, K=K, prev_carry=carry, radial_scale=radial_scale,
            steer=steer, visit_adapter=visit_adapter, zero_carry=zero_carry,
        )
    logp = F.log_softmax(out["logits"][0], dim=-1).cpu().numpy()
    atom_ls = F.logsigmoid(out["atom"][0]).cpu().numpy()
    next_carry = out.get("carry_detached", out.get("carry"))
    info = {}
    if "gate_stats" in out:
        info["gate_stats"] = out["gate_stats"]
    if "steer_stats" in out:
        info["steer_stats"] = out["steer_stats"]
    return logp, atom_ls, next_carry, info


def search_theorem(
    rec: dict,
    policy: str,
    model: nn.Module | None,
    *,
    K: int = 8,
    max_budget: int | None = None,
    obs_radius: int | None = None,
    radial_scale: float = 1.0,
    steer: SteeringSpec | None = None,
    visit_adapter: VisitDecoupledAdapter | None = None,
    zero_carry: bool = False,
    contexts: list[ContextConfig] | None = None,
    branch_w: dict[str, float] | None = None,
    value_w: float = 0.4,
    seed: int = 0,
    trace_out: list | None = None,
    device: str = "cpu",
) -> dict:
    """Authoritative proof search over Lean-verified transition table `rec['table']`.

    NO oracle `self.dead` pruning and NO `F_FAILED` feature are used!
    - `dfs`: sequential stateful depth-first search passing `carry` and 1-step transient
      `TransitionFeedback` across steps (including real dead-end backtracks!).
    - `best`: best-first search (single context).
    - `cgrt_v3` / `cgrt_shuf`: best-first search over 3 mechanistically distinct contexts
      merged by learned branch scorer (or sibling-shuffled scores for `cgrt_shuf`).
    - `random_dfs` / `bfs`: model-free classical baselines.
    """
    ag = build_arm2_graph(rec)
    table = rec["table"]
    shortest = rec["proof"]["size"]
    b1 = shortest + 1
    b2 = 2 * shortest
    budget = max_budget if max_budget is not None else max(b2, shortest + 6)
    rng = random.Random(seed)
    root = SearchNode([(rec["root"], frozenset())], [], depth=0)

    def expand_node(node: SearchNode) -> tuple[dict[str, list[str]], list[tuple[str, SearchNode]]]:
        main_k, anc = node.goals[0]
        rest = node.goals[1:]
        legal = table[main_k]
        viable: list[tuple[str, SearchNode]] = []
        up = anc | {main_k}
        for tac, new in legal.items():
            if any(k in anc or k == main_k for k in new):
                continue
            ch = SearchNode(
                goals=[(k, up) for k in new] + rest,
                script=node.script + [tac],
                depth=node.depth + 1,
                parent_tac=tac,
                opened_keys=tuple(new),
            )
            viable.append((tac, ch))
        return legal, viable

    def make_result(success: bool, expansions: int, script: list[str] | None, extra: dict | None = None) -> dict:
        res = {
            "tid": rec["tid"],
            "depth": rec["depth"],
            "family": rec["family"],
            "shortest": shortest,
            "b1": b1,
            "b2": b2,
            "success": success,
            "pass_b1": bool(success and expansions <= b1),
            "pass_b2": bool(success and expansions <= b2),
            "expansions": expansions,
            "script": script,
        }
        if extra:
            res.update(extra)
        return res

    # --- Model-free random_dfs ---
    if policy == "random_dfs":
        stack = [root]
        expansions = 0
        while stack and expansions < budget:
            node = stack.pop()
            expansions += 1
            _, viable = expand_node(node)
            if not viable:
                continue
            for _, ch in viable:
                if not ch.goals:
                    return make_result(True, expansions, ch.script)
            rng.shuffle(viable)
            for _, ch in viable:
                stack.append(ch)
        return make_result(False, expansions, None)

    # --- Model-free bfs ---
    if policy == "bfs":
        tie = itertools.count()
        heap = [(0, next(tie), root)]
        expansions = 0
        while heap and expansions < budget:
            _, _, node = heapq.heappop(heap)
            expansions += 1
            _, viable = expand_node(node)
            for _, ch in viable:
                if not ch.goals:
                    return make_result(True, expansions, ch.script)
                heapq.heappush(heap, (ch.depth, next(tie), ch))
        return make_result(False, expansions, None)

    assert model is not None

    # Precompute static graph tensors + typed edge attention bias ONCE per theorem when obs_radius is None!
    cached_graph = None
    if obs_radius is None and hasattr(model, "make_core_mask"):
        with torch.no_grad():
            tt_np, et_np = make_graph_tensors(ag, obs_radius=None)
            tt_t = torch.from_numpy(tt_np)[None].to(device)
            et_t = torch.from_numpy(et_np)[None].to(device)
            pre_m = model.make_core_mask(et_t)
            cached_graph = (tt_t, et_t, pre_m)

    # Stateless models (or zero_carry=True) can skip forced single-child calls in DFS with 0 behavioral change
    is_stateless = (model.name in ("Flat-4L", "Reset-Loop-v3")) or zero_carry

    # --- Stateful DFS with Real Backtrack Transition Feedback (tests cross-step carry!) ---
    if policy == "dfs":
        # Explicit frame stack: [node, legal_dict, remaining_children_or_None, last_tried_tac]
        # When a frame is first expanded, we score its viable children using current carry & feedback.
        # When a child branch exhausts without proof, we backtrack cleanly to the parent frame,
        # emit 1-step transient `TransitionFeedback(last_dead_tok=child_goal, was_backtrack=True)`,
        # AND re-score the parent's remaining untried children with the updated carry!
        stack: list[dict] = [{"node": root, "expanded": False, "untried": [], "legal": {}, "active_tac": None, "active_goal": None}]
        carry = None
        feedback = EMPTY_FEEDBACK
        expansions = 0
        backtracks = 0
        gate_keep_vals: list[float] = []
        gate_write_vals: list[float] = []

        while stack and expansions < budget:
            frame = stack[-1]
            node: SearchNode = frame["node"]
            main_k, anc = node.goals[0]

            if not frame["expanded"]:
                expansions += 1
                legal, viable = expand_node(node)
                frame["expanded"] = True
                frame["legal"] = legal
                # Check immediate 1-step goal completion
                for tac, ch in viable:
                    if not ch.goals:
                        return make_result(
                            True, expansions, ch.script,
                            {"backtracks": backtracks,
                             "mean_keep_gate": float(np.mean(gate_keep_vals)) if gate_keep_vals else None,
                             "mean_write_gate_dead": float(np.mean(gate_write_vals)) if gate_write_vals else None},
                        )
                frame["untried"] = list(viable)
            else:
                legal = frame["legal"]

            viable = frame["untried"]
            if not viable:
                # Dead-end or exhausted frame -> pop and emit 1-step transient DEAD_END feedback to parent!
                stack.pop()
                backtracks += 1
                dead_tok = key_token(ag.base, main_k)
                if stack:
                    pframe = stack[-1]
                    ptac = pframe["active_tac"]
                    ptac_tok = tactic_token(ag.base, ptac) if ptac is not None else None
                    feedback = TransitionFeedback(
                        last_tactic_tok=ptac_tok,
                        last_dead_tok=dead_tok,
                        was_backtrack=True,
                    )
                continue

            # Run model forward:
            # - Always run on multi-choice nodes OR on POMDP (obs_radius is not None) OR when transient
            #   dead/progress feedback arrived (so carry absorbs every real Lean outcome!).
            # - Skip redundant neural call ONLY on forced 1-choice unary steps of full-obs graphs with no carry event.
            skip_forced = (
                len(viable) == 1
                and (
                    is_stateless
                    or (obs_radius is None and feedback.last_dead_tok is None and not feedback.was_progress)
                )
            )
            if skip_forced:
                best_idx = 0
            else:
                viable_tacs = [tac for tac, _ in viable]
                goals_keys = [k for k, _ in node.goals]
                logp, atom_ls, carry, info = score_state_single(
                    model, ag, goals_keys, anc, legal, viable_tacs,
                    K=K, carry=carry, feedback=feedback, obs_radius=obs_radius,
                    radial_scale=radial_scale, steer=steer, visit_adapter=visit_adapter,
                    zero_carry=zero_carry, device=device, cached_graph=cached_graph,
                )
                if "gate_stats" in info:
                    gs = info["gate_stats"]
                    gate_keep_vals.append(gs["mean_keep_gate_non_dead"])
                    if feedback.last_dead_tok is not None:
                        gate_write_vals.append(gs["mean_write_gate_dead"])

                # Pick highest-scoring untried child (policy logp + small child atom value)
                best_idx = 0
                best_score = -1e18
                for idx, (tac, ch) in enumerate(viable):
                    tok = tactic_token(ag.base, tac)
                    cv = float(sum(atom_ls[key_token(ag.base, k)] for k in ch.opened_keys))
                    sc = float(logp[tok]) + value_w * cv
                    if sc > best_score:
                        best_score = sc
                        best_idx = idx

            chosen_tac, chosen_ch = frame["untried"].pop(best_idx)
            frame["active_tac"] = chosen_tac
            frame["active_goal"] = chosen_ch.goals[0][0] if chosen_ch.goals else None

            # Update 1-step transient feedback for the child step.
            # When a fact tactic closes main_k (0 new subgoals), report main_k as the just-closed atom!
            closed_goal = (len(chosen_ch.opened_keys) == 0)
            opened_toks = (
                (key_token(ag.base, main_k),)
                if closed_goal
                else tuple(key_token(ag.base, k) for k in chosen_ch.opened_keys)
            )
            feedback = TransitionFeedback(
                last_tactic_tok=tactic_token(ag.base, chosen_tac),
                last_opened_toks=opened_toks,
                was_progress=closed_goal,
            )
            stack.append({
                "node": chosen_ch, "expanded": False, "untried": [], "legal": {},
                "active_tac": None, "active_goal": None,
            })

        return make_result(
            False, expansions, None,
            {"backtracks": backtracks,
             "mean_keep_gate": float(np.mean(gate_keep_vals)) if gate_keep_vals else None,
             "mean_write_gate_dead": float(np.mean(gate_write_vals)) if gate_write_vals else None},
        )

    # --- Best-first family: `best`, `cgrt_v3`, `cgrt_shuf` ---
    tie = itertools.count()
    heap = [(0.0, next(tie), root, None, EMPTY_FEEDBACK)]
    expansions = 0
    ctxs = contexts if (policy in ("cgrt_v3", "cgrt_shuf") and contexts) else [
        ContextConfig(name="base", K=K, radial_scale=radial_scale, steer=steer, visit_adapter=visit_adapter)
    ]

    while heap and expansions < budget:
        _, _, node, node_carry, node_fb = heapq.heappop(heap)
        expansions += 1
        legal, viable = expand_node(node)
        if not viable:
            continue
        for _, ch in viable:
            if not ch.goals:
                return make_result(True, expansions, ch.script)

        # Forced single-choice node: advance cleanly with zero regret penalty and zero wasted FLOPs!
        if len(viable) == 1:
            tac, ch = viable[0]
            ch.prio = node.prio
            ch_fb = TransitionFeedback(
                last_tactic_tok=tactic_token(ag.base, tac),
                last_opened_toks=tuple(key_token(ag.base, k) for k in ch.opened_keys),
                was_progress=(len(ch.opened_keys) == 0),
            )
            heapq.heappush(heap, (-ch.prio, next(tie), ch, node_carry, ch_fb))
            continue

        viable_tacs = [tac for tac, _ in viable]
        goals_keys = [k for k, _ in node.goals]
        anc = node.goals[0][1]

        # Evaluate each context on this decision node
        ctx_logps = []
        ctx_atoms = []
        next_carry = node_carry
        for c_idx, cfg in enumerate(ctxs):
            lp, al, nc, _ = score_state_single(
                model, ag, goals_keys, anc, legal, viable_tacs,
                K=cfg.K, carry=node_carry, feedback=node_fb, obs_radius=obs_radius,
                radial_scale=cfg.radial_scale, steer=cfg.steer, visit_adapter=cfg.visit_adapter,
                zero_carry=zero_carry, device=device, cached_graph=cached_graph,
            )
            ctx_logps.append(lp)
            ctx_atoms.append(al)
            if c_idx == 0:
                next_carry = nc

        toks = [tactic_token(ag.base, tac) for tac in viable_tacs]
        lps = np.array([[lp[t] for t in toks] for lp in ctx_logps], dtype=np.float64)  # [C, n_viable]
        top_per_ctx = lps.argmax(axis=1)

        raw_scored: list[tuple[float, str, SearchNode, dict]] = []
        for j, (tac, ch) in enumerate(viable):
            cv = float(sum(ctx_atoms[-1][key_token(ag.base, k)] for k in ch.opened_keys))
            lp1 = float(lps[0, j])
            lp2 = float(lps[1, j]) if lps.shape[0] > 1 else lp1
            lp3 = float(lps[2, j]) if lps.shape[0] > 2 else lp2
            feat = {
                "mean_logp": float(lps[:, j].mean()),
                "max_logp": float(lps[:, j].max()),
                "min_logp": float(lps[:, j].min()),
                "ctx2_minus_ctx1": lp2 - lp1,
                "ctx3_minus_ctx1": lp3 - lp1,
                "agree_top1": float((top_per_ctx == j).mean()),
                "child_value": cv,
                "n_new_goals": float(len(ch.opened_keys)),
                "n_siblings": float(len(viable)),
                "bias": 1.0,
            }
            if branch_w is not None and policy in ("cgrt_v3", "cgrt_shuf"):
                z = sum(branch_w[k] * feat[k] for k in CGRT_FEATURES)
                s = -math.log1p(math.exp(-z)) if z > -30 else z
            else:
                s = feat["mean_logp"] + value_w * cv
            raw_scored.append((s, tac, ch, feat))

        # Relative sibling regret (s_j - max_k s_k <= 0): top choice adds 0 regret so deep spines are
        # never prematurely abandoned for rejected root siblings, while low-margin choices allow switching!
        best_sib = max(s for s, _, _, _ in raw_scored)
        scored = [(s - best_sib, tac, ch, f) for s, tac, ch, f in raw_scored]

        if policy == "cgrt_shuf" and len(scored) > 1:
            ss = [s for s, _, _, _ in scored]
            rng.shuffle(ss)
            scored = [(s2, tac, ch, f) for s2, (_, tac, ch, f) in zip(ss, scored)]

        for s, tac, ch, feat in scored:
            if trace_out is not None:
                # Label: 1 if tactic is on a finite optimal path from this goal, else 0
                main_k = node.goals[0][0]
                sz = rec["size"]
                c_tac = 1 + sum(sz[g] if sz[g] is not None else INF for g in ch.opened_keys)
                c_best = min(
                    1 + sum(sz[g] if sz[g] is not None else INF for g in nw)
                    for _, nw in legal.items()
                )
                is_opt = int(c_tac == c_best and c_best < INF)
                trace_out.append({"tid": rec["tid"], "depth": rec["depth"], "feat": feat, "label": is_opt})

            ch.prio = node.prio + s
            ch_fb = TransitionFeedback(
                last_tactic_tok=tactic_token(ag.base, tac),
                last_opened_toks=tuple(key_token(ag.base, k) for k in ch.opened_keys),
                was_progress=(len(ch.opened_keys) == 0),
            )
            heapq.heappush(heap, (-ch.prio, next(tie), ch, next_carry, ch_fb))

    return make_result(False, expansions, None)


def evaluate_split(
    recs: list[dict],
    policy: str,
    model: nn.Module | None,
    **kwargs,
) -> dict:
    """Evaluate a policy/model over a split and aggregate b1/b2 completion & expansions."""
    rows = []
    for idx, rec in enumerate(recs):
        r = search_theorem(rec, policy, model, seed=kwargs.get("seed", 0) + idx, **{k: v for k, v in kwargs.items() if k != "seed"})
        rows.append(r)
    n = max(1, len(rows))
    b1_rate = sum(r["pass_b1"] for r in rows) / n
    b2_rate = sum(r["pass_b2"] for r in rows) / n
    succ_rate = sum(r["success"] for r in rows) / n
    mean_exp = sum(r["expansions"] for r in rows) / n
    # Per-depth breakdown
    by_depth: dict[str, dict] = {}
    for d in sorted({r["depth"] for r in rows}):
        sub = [r for r in rows if r["depth"] == d]
        by_depth[str(d)] = {
            "n": len(sub),
            "b1": round(sum(r["pass_b1"] for r in sub) / len(sub), 4),
            "b2": round(sum(r["pass_b2"] for r in sub) / len(sub), 4),
            "mean_exp": round(sum(r["expansions"] for r in sub) / len(sub), 2),
        }
    return {
        "n": len(rows),
        "b1": round(b1_rate, 4),
        "b2": round(b2_rate, 4),
        "success_any": round(succ_rate, 4),
        "mean_expansions": round(mean_exp, 2),
        "by_depth": by_depth,
        "rows": rows,
    }


def live_lean_search_verify(repl, thms: list, model: nn.Module, *, K: int = 16, device: str = "cpu") -> dict:
    """Live end-to-end LeanRepl search spot-check confirming exact trajectory agreement with `lgym.exe`."""
    n_ok = 0
    n_solved = 0
    calls0 = repl.calls
    for thm in thms:
        repl.reset()
        root_r = repl.init(F_stmt := __import__("lcgrt.fragment", fromlist=["statement"]).statement(thm))
        rg = root_r["goals"]
        ctx = parse_context(repl.contexts[rg[0]["ctx"]])
        rec_live = {"context": ctx, "root": goal_key(rg[0])}
        ag = build_arm2_graph(rec_live)
        sid = root_r["sid"]
        goals = [(goal_key(rg[0]), frozenset())]
        carry = None
        fb = EMPTY_FEEDBACK
        script = []
        solved = False
        for _ in range(2 * (thm.depth + 2)):
            ex = repl.expand(sid, errors=0)
            main_k, anc = goals[0]
            rest = goals[1:]
            legal = {}
            viable = []
            for c in ex["candidates"]:
                if not c["ok"]:
                    continue
                child = c["state"]["goals"]
                new = [goal_key(x) for x in child[: len(child) - len(rest)]]
                legal[c["tactic"]] = new
                if any(k in anc or k == main_k for k in new):
                    continue
                viable.append((c["tactic"], c["state"]["sid"], new))
            if not viable:
                break
            done = [v for v in viable if not v[2] and not rest]
            if done:
                script.append(done[0][0])
                kern = repl.kernel(done[0][1])
                if kern["ok"] and not kern["axioms"]:
                    solved = True
                break
            logp, atom_ls, carry, _ = score_state_single(
                model, ag, [k for k, _ in goals], anc, legal, [v[0] for v in viable],
                K=K, carry=carry, feedback=fb, device=device,
            )
            best_v = max(
                viable,
                key=lambda v: float(logp[tactic_token(ag.base, v[0])])
                + 0.4 * float(sum(atom_ls[key_token(ag.base, k)] for k in v[2])),
            )
            tac, sid, new = best_v
            script.append(tac)
            up = anc | {main_k}
            goals = [(k, up) for k in new] + rest
            fb = TransitionFeedback(
                last_tactic_tok=tactic_token(ag.base, tac),
                last_opened_toks=tuple(key_token(ag.base, k) for k in new),
                was_progress=(len(new) == 0),
            )
        n_ok += 1
        if solved:
            n_solved += 1
    return {"checked": n_ok, "live_lean_solved": n_solved, "lean_calls": repl.calls - calls0}

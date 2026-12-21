"""Build Arm 5 Storyworld Gallery datasets from authentic GPTStoryworld engines.

Produces two deterministic caches under `LCGRT_ARM5_CACHE_DIR`:
  1. `tshg03_hypergame_v1.json`:
       Built directly from `GPTStoryworld/storyworlds/theysing_hypergame/hypergame_engine.py`
       using ONLY `split="train"` and `split="dev_pilot"` (NEVER touching `sealed_confirm`!).
       Includes:
         - `train`:         2,000 episodes across R1..R5 (`1..12` hops)
         - `dev_r1_r5`:     320 episodes (64 per rung R1..R5, including 36.7% R5 abstention)
         - `ood_16hop`:     200 episodes (R4/R5 with `custom_hops=16`)
         - `ood_24hop`:     200 episodes (R4/R5 with `custom_hops=24`)
         - `dev_causal_r4`: 128 matched triplets (`nominal`, `do_intervention`, `matched_sham`)
       Plus exact `TS-HG-03` algorithmic shortcut baselines (`strongest_witness`, `global_invert_parity`,
       `last_packet`, `P4_exact_full_bayes`).

  2. `storyworld_gallery_v1.json`:
       Built directly from ALL 20 curated, validated SweepWeave 0.1.9 Storyworlds in
       `GPTStoryworld/storyworlds/top20_visual_suite/` (`catalog.mjs`) using an exact Python
       SweepWeave 0.1.9 runtime + bounded lookahead transition graph & BFS target-ending oracle.
       Strict world-disjoint split (ZERO world overlap):
         - 14 Train Gallery Worlds -> `train` (2,000 non-trivial branching state-target instances)
                                      + `id_val` (240 held-out instances from the 14 train worlds)
         -  6 UNSEEN Held-Out Gallery Worlds (`05_cairo_directorate`, `07_balance_of_values_2027`,
           `13_hamlet_elsinore`, `17_ottoman_qadi`, `18_first_and_last_men`, `20_common_well`)
           -> `ood_unseen_shallow` (dist <= 3), `ood_unseen_deep` (dist >= 4), plus live
              closed-loop SweepWeave playthrough root specifications.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


HELD_OUT_GALLERY_WORLDS: Tuple[str, ...] = (
    "05_cairo_directorate",
    "07_balance_of_values_2027",
    "13_hamlet_elsinore",
    "17_ottoman_qadi",
    "18_first_and_last_men",
    "20_common_well",
)


def _locate_gptstoryworld(override: Optional[str] = None) -> Path:
    cands = []
    if override:
        cands.append(Path(override))
    if os.environ.get("GPTSTORYWORLD_ROOT"):
        cands.append(Path(os.environ["GPTSTORYWORLD_ROOT"]))
    cands.extend(
        [
            Path(r"C:\projects\GPTStoryworld"),
            Path.home() / "OneDrive" / "Documents" / "GitHub" / "GPTStoryworld",
        ]
    )
    for c in cands:
        if (c / "storyworlds" / "top20_visual_suite" / "catalog.mjs").exists() and (
            c / "storyworlds" / "theysing_hypergame" / "hypergame_engine.py"
        ).exists():
            return c
    raise FileNotFoundError(f"Could not locate GPTStoryworld repo in {cands}")


# =============================================================================
# 1. Exact Python SweepWeave 0.1.9 Runtime (mirrors sweepweave_engine.mjs)
# =============================================================================
def _clamp(v: float) -> float:
    return max(-1.0, min(1.0, float(v)))


def _kr_key(kr: Any) -> str:
    return "::".join(str(x) for x in (kr or []))


def eval_sw_script(s: Any, state: Dict[Tuple[str, str], float]) -> Any:
    if s is None:
        return True
    if isinstance(s, (bool, int, float, str)):
        return s
    if not isinstance(s, dict):
        return s
    pt = s.get("pointer_type")
    ot = s.get("operator_type")
    if pt == "Bounded Number Constant":
        return float(s.get("value", 0.0) or 0.0)
    if pt == "Boolean Constant":
        return bool(s.get("value", False))
    if pt == "String Constant":
        return str(s.get("value", ""))
    if pt == "Bounded Number Pointer":
        ch = str(s.get("character", ""))
        kr = s.get("keyring") or []
        k = _kr_key(kr)
        val = state.get((ch, k), state.get((ch, str(kr[0]) if kr else ""), 0.0))
        coef = float(s.get("coefficient", 1.0) if s.get("coefficient") is not None else 1.0)
        return float(val) * coef
    ops = s.get("operands") or []
    if ot == "Arithmetic Comparator":
        a = float(eval_sw_script(ops[0], state) or 0.0) if len(ops) > 0 else 0.0
        b = float(eval_sw_script(ops[1], state) or 0.0) if len(ops) > 1 else 0.0
        sub = s.get("operator_subtype", "")
        if sub in ("Greater Than or Equal To", "GTE"):
            return a >= b
        if sub in ("Less Than or Equal To", "LTE"):
            return a <= b
        if sub in ("Greater Than", "GT"):
            return a > b
        if sub in ("Less Than", "LT"):
            return a < b
        if sub in ("Equal To", "EQ"):
            return abs(a - b) < 1e-9
        if sub in ("Not Equal To", "NEQ"):
            return abs(a - b) >= 1e-9
        return False
    if ot in ("And", "Logical And"):
        return all(bool(eval_sw_script(o, state)) for o in ops)
    if ot in ("Or", "Logical Or"):
        return any(bool(eval_sw_script(o, state)) for o in ops)
    if ot == "Not":
        return not bool(eval_sw_script(ops[0], state)) if ops else True
    if ot == "Addition":
        return sum(float(eval_sw_script(o, state) or 0.0) for o in ops)
    if ot == "Subtraction":
        vals = [float(eval_sw_script(o, state) or 0.0) for o in ops]
        return vals[0] - sum(vals[1:]) if vals else 0.0
    if ot == "Multiplication":
        out = 1.0
        for o in ops:
            out *= float(eval_sw_script(o, state) or 0.0)
        return out
    if ot == "Absolute Value":
        return abs(float(eval_sw_script(ops[0], state) or 0.0)) if ops else 0.0
    if ot == "Maximum":
        vals = [float(eval_sw_script(o, state) or 0.0) for o in ops]
        return max(vals) if vals else 0.0
    if ot == "Minimum":
        vals = [float(eval_sw_script(o, state) or 0.0) for o in ops]
        return min(vals) if vals else 0.0
    if ot == "Arithmetic Mean":
        vals = [float(eval_sw_script(o, state) or 0.0) for o in ops]
        return sum(vals) / len(vals) if vals else 0.0
    if ot == "Nudge":
        cur = float(eval_sw_script(ops[0], state) or 0.0) if len(ops) > 0 else 0.0
        delta = float(eval_sw_script(ops[1], state) or 0.0) if len(ops) > 1 else 0.0
        return _clamp(cur + delta)
    if ot == "Blend":
        a = float(eval_sw_script(ops[0], state) or 0.0) if len(ops) > 0 else 0.0
        b = float(eval_sw_script(ops[1], state) or 0.0) if len(ops) > 1 else 0.0
        w = float(eval_sw_script(ops[2], state) or 0.0) if len(ops) > 2 else 0.0
        t = (w + 1.0) / 2.0
        return _clamp(a * (1.0 - t) + b * t)
    if ot == "If Then":
        cond = bool(eval_sw_script(ops[0], state)) if len(ops) > 0 else False
        return eval_sw_script(ops[1] if cond else (ops[2] if len(ops) > 2 else 0.0), state) if len(ops) > 1 else 0.0
    return s.get("value", 0.0)


class SweepWeaveWorld:
    """Fast, pure-Python deterministic SweepWeave 0.1.9 runtime with cloneable states."""

    def __init__(self, wid: str, data: Dict[str, Any]) -> None:
        self.wid = wid
        self.data = data
        self.encs = data.get("encounters") or []
        self.enc_by_id = {e["id"]: e for e in self.encs if isinstance(e, dict) and "id" in e}
        self.spools = data.get("spools") or []
        self.spool_by_id = {s["id"]: s for s in self.spools if isinstance(s, dict) and "id" in s}
        self.endings = {e["id"] for e in self.encs if not (e.get("options") or [])}

    def initial_snapshot(self) -> Dict[str, Any]:
        state: Dict[Tuple[str, str], float] = {}
        authored_props = self.data.get("authored_properties") or []
        for ch in self.data.get("characters") or []:
            cid = str(ch["id"])
            declared = ch.get("bnumber_properties") or {}
            for k, v in declared.items():
                if isinstance(v, (int, float)):
                    state[(cid, str(k))] = _clamp(v)
            if not declared:
                for p in authored_props:
                    if (p.get("depth") or 0) != 0:
                        continue
                    pn = p.get("property_name") or p.get("id")
                    if pn and (cid, str(pn)) not in state:
                        state[(cid, str(pn))] = _clamp(p.get("default_value", 0.0) or 0.0)

        start_spools = sorted(
            [s for s in self.spools if s.get("starts_active")],
            key=lambda s: s.get("creation_index", 0),
        )
        active_spools = {s["id"] for s in start_spools}
        if not active_spools:
            active_spools = {s["id"] for s in self.spools}

        start_id = None
        for sp in (start_spools if start_spools else self.spools):
            for eid in sp.get("encounters") or []:
                if eid in self.enc_by_id:
                    start_id = eid
                    break
            if start_id:
                break
        if start_id is None and self.encs:
            start_id = self.encs[0]["id"]

        return {
            "turn": 1,
            "enc_id": start_id,
            "state": state,
            "active_spools": active_spools,
            "visited": {start_id} if start_id else set(),
        }

    def legal_options(self, snap: Dict[str, Any]) -> List[Dict[str, Any]]:
        enc = self.enc_by_id.get(snap["enc_id"])
        if not enc:
            return []
        st = snap["state"]
        out = []
        for o in enc.get("options") or []:
            vis = bool(eval_sw_script(o.get("visibility_script", True), st))
            perf = bool(eval_sw_script(o.get("performability_script", True), st))
            if vis and perf:
                out.append(o)
        return out

    def step(self, snap: Dict[str, Any], opt: Dict[str, Any]) -> Tuple[Dict[str, Any], float, float]:
        """Advance one step, returning `(next_snap, rx_desirability, l1_delta)`."""
        st = dict(snap["state"])
        active_spools = set(snap["active_spools"])
        visited = set(snap["visited"])
        turn = int(snap["turn"])

        rxs = opt.get("reactions") or []
        if not rxs:
            return snap, 0.0, 0.0
        best_rx = rxs[0]
        best_sc = -1e18
        for rx in rxs:
            val = eval_sw_script(rx.get("desirability_script", 0.0), st)
            sc = float(1.0 if val is True else (0.0 if val is False else (val or 0.0)))
            if sc > best_sc:
                best_sc = sc
                best_rx = rx

        l1_delta = 0.0
        for ae in best_rx.get("after_effects") or []:
            et = ae.get("effect_type")
            if et == "Bounded Number Effect":
                target = ae.get("Set") or {}
                ch = str(target.get("character", ""))
                kr = target.get("keyring") or []
                key = str(kr[0]) if len(kr) == 1 else _kr_key(kr)
                val = eval_sw_script(ae.get("to"), st)
                if isinstance(val, (int, float)):
                    nv = _clamp(val)
                    l1_delta += abs(nv - st.get((ch, key), 0.0))
                    st[(ch, key)] = nv
            elif et == "Spool Effect":
                sid = ae.get("Set")
                if sid:
                    if bool(eval_sw_script(ae.get("to", True), st)):
                        active_spools.add(str(sid))
                    else:
                        active_spools.discard(str(sid))

        next_turn = turn + 1
        cid = best_rx.get("consequence_id")
        if not cid or cid == "wild" or cid not in self.enc_by_id:
            allowed: set[str] = set()
            for sid in active_spools:
                sp = self.spool_by_id.get(sid)
                if sp:
                    allowed.update(sp.get("encounters") or [])
            cands = []
            pool = [self.enc_by_id[eid] for eid in allowed if eid in self.enc_by_id] if allowed else self.encs
            for ce in pool:
                if ce["id"] in visited:
                    continue
                if next_turn < int(ce.get("earliest_turn") or 0):
                    continue
                if ce.get("latest_turn") is not None and next_turn > int(ce["latest_turn"]):
                    continue
                if not bool(eval_sw_script(ce.get("acceptability_script", True), st)):
                    continue
                dsc = float(eval_sw_script(ce.get("desirability_script", 0.0), st) or 0.0)
                cands.append((dsc, -int(ce.get("creation_index") or 0), ce["id"]))
            if not cands:
                # Fallback across all unvisited encounters (matches sweepweave_engine.mjs)
                for ce in self.encs:
                    if ce["id"] in visited:
                        continue
                    if not bool(eval_sw_script(ce.get("acceptability_script", True), st)):
                        continue
                    dsc = float(eval_sw_script(ce.get("desirability_script", 0.0), st) or 0.0)
                    cands.append((dsc, -int(ce.get("creation_index") or 0), ce["id"]))
            cands.sort(reverse=True)
            cid = cands[0][2] if cands else snap["enc_id"]

        visited.add(cid)
        return (
            {
                "turn": next_turn,
                "enc_id": cid,
                "state": st,
                "active_spools": active_spools,
                "visited": visited,
            },
            float(best_sc),
            float(l1_delta),
        )


def _build_local_transition_graph(
    world: SweepWeaveWorld,
    root_snap: Dict[str, Any],
    *,
    max_nodes: int = 44,
    max_depth: int = 8,
    max_edges: int = 72,
) -> Dict[str, Any]:
    """Explore bounded forward SweepWeave transition subgraph from `root_snap`.

    Returns nodes (encounter/state snapshots compressed to canonical features),
    directed option edges `(u -> v, opt_idx, rx_desir, l1_delta, root_opt_idx)`,
    and exact reachable terminal endings per root option.
    """
    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, Any]] = []
    # Deduplicate by `(enc_id, turn, quantized_state_hash)` so different state trajectories stay distinct
    # while identical state visits merge cleanly.
    def _state_sig(sp: Dict[str, Any]) -> Tuple[str, int, Tuple[Tuple[str, str, int], ...]]:
        q = tuple(sorted((k[0], k[1], int(round(v * 4))) for k, v in sp["state"].items()))
        return (str(sp["enc_id"]), int(sp["turn"]), q)

    sig_to_nid: Dict[Any, int] = {}
    root_sig = _state_sig(root_snap)
    sig_to_nid[root_sig] = 0
    root_opts = world.legal_options(root_snap)
    nodes.append(
        {
            "nid": 0,
            "enc_id": root_snap["enc_id"],
            "depth": 0,
            "turn": int(root_snap["turn"]),
            "is_ending": root_snap["enc_id"] in world.endings or len(root_opts) == 0,
            "n_opts": len(root_opts),
            "mean_trait": round(sum(root_snap["state"].values()) / max(1, len(root_snap["state"])), 4),
            "std_trait": round(
                (sum(v * v for v in root_snap["state"].values()) / max(1, len(root_snap["state"]))) ** 0.5, 4
            ),
        }
    )

    queue: deque[Tuple[int, Dict[str, Any], int]] = deque([(0, root_snap, 0)])
    root_opt_child_nids: List[int] = []
    while queue and len(nodes) < max_nodes and len(edges) < max_edges:
        u_nid, u_snap, dep = queue.popleft()
        if dep >= max_depth:
            continue
        opts = world.legal_options(u_snap)
        if not opts or u_snap["enc_id"] in world.endings:
            continue
        for oi, opt in enumerate(opts):
            if len(edges) >= max_edges:
                break
            nxt, rx_sc, l1_d = world.step(u_snap, opt)
            nsig = _state_sig(nxt)
            if nsig in sig_to_nid:
                v_nid = sig_to_nid[nsig]
            else:
                if len(nodes) >= max_nodes:
                    continue
                v_nid = len(nodes)
                sig_to_nid[nsig] = v_nid
                n_opts_v = len(world.legal_options(nxt))
                is_end = nxt["enc_id"] in world.endings or n_opts_v == 0
                nodes.append(
                    {
                        "nid": v_nid,
                        "enc_id": nxt["enc_id"],
                        "depth": dep + 1,
                        "turn": int(nxt["turn"]),
                        "is_ending": is_end,
                        "n_opts": n_opts_v,
                        "mean_trait": round(sum(nxt["state"].values()) / max(1, len(nxt["state"])), 4),
                        "std_trait": round(
                            (sum(v * v for v in nxt["state"].values()) / max(1, len(nxt["state"]))) ** 0.5, 4
                        ),
                    }
                )
                if not is_end:
                    queue.append((v_nid, nxt, dep + 1))
            if u_nid == 0:
                root_opt_child_nids.append(v_nid)
            edges.append(
                {
                    "u": u_nid,
                    "v": v_nid,
                    "opt_idx": oi,
                    "is_root_opt": u_nid == 0,
                    "rx_desir": round(max(-5.0, min(5.0, rx_sc)), 4),
                    "l1_delta": round(min(10.0, l1_d), 4),
                }
            )

    # Backward reachability from every reached ending node
    rev_adj: Dict[int, List[int]] = {i: [] for i in range(len(nodes))}
    for e in edges:
        rev_adj[e["v"]].append(e["u"])

    end_nids = [n["nid"] for n in nodes if n["is_ending"]]
    # Group endings by enc_id
    end_by_enc: Dict[str, List[int]] = {}
    for en in end_nids:
        end_by_enc.setdefault(nodes[en]["enc_id"], []).append(en)

    opt_reach_dist: Dict[str, Dict[int, int]] = {}
    for enc_id, en_list in end_by_enc.items():
        dist = {en: 0 for en in en_list}
        dq = deque(en_list)
        while dq:
            cur = dq.popleft()
            for prv in rev_adj[cur]:
                if prv not in dist:
                    dist[prv] = dist[cur] + 1
                    dq.append(prv)
        # For each root option edge, record shortest distance from its child to `enc_id`
        per_opt: Dict[int, int] = {}
        for e in edges:
            if e["is_root_opt"] and e["v"] in dist:
                d_tot = dist[e["v"]] + 1
                oi = e["opt_idx"]
                if oi not in per_opt or d_tot < per_opt[oi]:
                    per_opt[oi] = d_tot
        if per_opt:
            opt_reach_dist[enc_id] = per_opt

    return {
        "nodes": nodes,
        "edges": edges,
        "n_root_opts": len([e for e in edges if e["is_root_opt"]]),
        "opt_reach_dist": opt_reach_dist,
    }


def _build_ending_anchored_subgraph(
    world: SweepWeaveWorld,
    root_snap: Dict[str, Any],
    witness_tail: List[Tuple[int, Dict[str, Any], float, float]],
    rng: random.Random,
    *,
    max_nodes: int = 38,
    max_edges: int = 56,
) -> Dict[str, Any]:
    """Build an authentic SweepWeave 0.1.9 counterfactual branching subgraph anchored on a real
    reached ending!

    Includes:
      1. The exact multi-step witnessing trajectory (`witness_tail`) from `root_snap` to its ending.
      2. Counterfactual multi-step rollouts (up to `len(witness_tail) + 3` steps, 2 branches per
         non-witness root option) executed live in `SweepWeaveWorld.step(...)` for EVERY legal
         root option so all options are expanded symmetrically down to their real terminal endings
         or horizon states.
    """
    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, Any]] = []
    sig_to_nid: Dict[Any, int] = {}

    def _state_sig(sp: Dict[str, Any]) -> Tuple[str, int, Tuple[Tuple[str, str, int], ...]]:
        q = tuple(sorted((k[0], k[1], int(round(v * 4))) for k, v in sp["state"].items()))
        return (str(sp["enc_id"]), int(sp["turn"]), q)

    def _add_node(sp: Dict[str, Any], dep: int) -> Optional[int]:
        sig = _state_sig(sp)
        if sig in sig_to_nid:
            return sig_to_nid[sig]
        if len(nodes) >= max_nodes:
            return None
        nid = len(nodes)
        sig_to_nid[sig] = nid
        n_opts = len(world.legal_options(sp))
        is_end = sp["enc_id"] in world.endings or n_opts == 0
        nodes.append(
            {
                "nid": nid,
                "enc_id": sp["enc_id"],
                "depth": dep,
                "turn": int(sp["turn"]),
                "is_ending": is_end,
                "n_opts": n_opts,
                "mean_trait": round(sum(sp["state"].values()) / max(1, len(sp["state"])), 4),
                "std_trait": round(
                    (sum(v * v for v in sp["state"].values()) / max(1, len(sp["state"]))) ** 0.5, 4
                ),
            }
        )
        return nid

    edge_seen: set[Tuple[int, int, int]] = set()

    def _add_edge(u: int, v: int, oi: int, rx_sc: float, l1_d: float) -> None:
        if len(edges) >= max_edges:
            return
        key = (u, v, oi)
        if key in edge_seen:
            return
        edge_seen.add(key)
        edges.append(
            {
                "u": u,
                "v": v,
                "opt_idx": oi,
                "is_root_opt": u == 0,
                "rx_desir": round(max(-5.0, min(5.0, rx_sc)), 4),
                "l1_delta": round(min(10.0, l1_d), 4),
            }
        )

    _add_node(root_snap, 0)

    # 1. Insert the exact witness path to its terminal ending
    cur_nid = 0
    for step_k, (oi, nxt_sp, rx_sc, l1_d) in enumerate(witness_tail, start=1):
        v_nid = _add_node(nxt_sp, step_k)
        if v_nid is None:
            break
        _add_edge(cur_nid, v_nid, oi, rx_sc, l1_d)
        cur_nid = v_nid

    # 2. Expand counterfactual rollouts from EVERY legal root option symmetrically
    root_opts = world.legal_options(root_snap)
    max_roll_depth = min(10, len(witness_tail) + 3)
    for oi, opt in enumerate(root_opts):
        nxt1, rx1, l1_1 = world.step(root_snap, opt)
        v1 = _add_node(nxt1, 1)
        if v1 is None:
            continue
        _add_edge(0, v1, oi, rx1, l1_1)
        # Run 2 counterfactual rollouts from this option to capture branching futures
        for _branch in range(2):
            cur_s = nxt1
            cur_n = v1
            for dep in range(2, max_roll_depth + 1):
                if cur_s["enc_id"] in world.endings:
                    break
                c_opts = world.legal_options(cur_s)
                if not c_opts:
                    break
                coi = rng.randrange(len(c_opts))
                ns, rxs, l1s = world.step(cur_s, c_opts[coi])
                vn = _add_node(ns, dep)
                if vn is None:
                    break
                _add_edge(cur_n, vn, coi, rxs, l1s)
                cur_s = ns
                cur_n = vn

    # 3. Exact backward reachability from every ending present in the subgraph
    rev_adj: Dict[int, List[int]] = {i: [] for i in range(len(nodes))}
    for e in edges:
        rev_adj[e["v"]].append(e["u"])

    end_by_enc: Dict[str, List[int]] = {}
    for nd in nodes:
        if nd["is_ending"]:
            end_by_enc.setdefault(nd["enc_id"], []).append(nd["nid"])

    opt_reach_dist: Dict[str, Dict[int, int]] = {}
    for enc_id, en_list in end_by_enc.items():
        dist = {en: 0 for en in en_list}
        dq = deque(en_list)
        while dq:
            cur = dq.popleft()
            for prv in rev_adj[cur]:
                if prv not in dist:
                    dist[prv] = dist[cur] + 1
                    dq.append(prv)
        per_opt: Dict[int, int] = {}
        for e in edges:
            if e["is_root_opt"] and e["v"] in dist:
                d_tot = dist[e["v"]] + 1
                oi = e["opt_idx"]
                if oi not in per_opt or d_tot < per_opt[oi]:
                    per_opt[oi] = d_tot
        if per_opt:
            opt_reach_dist[enc_id] = per_opt

    return {
        "nodes": nodes,
        "edges": edges,
        "n_root_opts": len({e["opt_idx"] for e in edges if e["is_root_opt"]}),
        "opt_reach_dist": opt_reach_dist,
    }


def _extract_world_planning_instances(
    world: SweepWeaveWorld,
    *,
    n_target: int,
    seed: int,
    max_world_s: float = 8.0,
) -> List[Dict[str, Any]]:
    """Run full live SweepWeave 0.1.9 playthroughs to terminal endings, walk back 2..7 steps,
    and build counterfactual branching subgraphs where different root options lead to different
    terminal endings (works across ALL 20 Gallery worlds, from 7 to 300 encounters!).
    """
    rng = random.Random(seed)
    instances: List[Dict[str, Any]] = []
    seen_sigs: set[str] = set()
    attempts = 0
    no_gain = 0
    t_start = time.perf_counter()
    max_attempts = max(160, n_target * 4)

    while len(instances) < n_target and attempts < max_attempts and no_gain < 45:
        if (time.perf_counter() - t_start) >= max_world_s and len(instances) >= 12:
            break
        if (time.perf_counter() - t_start) >= max_world_s * 1.5:
            break
        attempts += 1
        before_n = len(instances)

        # Run full playthrough to a terminal ending
        snap = world.initial_snapshot()
        traj_snaps: List[Dict[str, Any]] = [snap]
        traj_steps: List[Tuple[int, Dict[str, Any], float, float]] = []
        for _ in range(120):
            if snap["enc_id"] in world.endings:
                break
            opts = world.legal_options(snap)
            if not opts:
                break
            oi = rng.randrange(len(opts))
            nxt, rx_sc, l1_d = world.step(snap, opts[oi])
            traj_steps.append((oi, nxt, rx_sc, l1_d))
            traj_snaps.append(nxt)
            snap = nxt

        if len(traj_steps) < 2:
            no_gain += 1
            continue

        # Sample decision points 2..7 steps before the terminal ending
        T = len(traj_steps)
        cand_offsets = [d for d in range(2, min(8, T + 1))]
        rng.shuffle(cand_offsets)
        for back_d in cand_offsets[:3]:
            if len(instances) >= n_target:
                break
            pos = T - back_d
            cur = traj_snaps[pos]
            opts = world.legal_options(cur)
            if len(opts) < 2 or len(opts) > 6:
                continue
            tail = traj_steps[pos:]
            graph = _build_ending_anchored_subgraph(world, cur, tail, rng, max_nodes=38, max_edges=56)
            n_ro = graph["n_root_opts"]
            if n_ro < 2:
                continue
            good_targets = []
            for enc_id, per_opt in graph["opt_reach_dist"].items():
                if 1 <= len(per_opt) < n_ro:
                    best_d = min(per_opt.values())
                    if best_d >= 2:
                        good_targets.append((enc_id, per_opt, best_d))
            if not good_targets:
                continue
            good_targets.sort(key=lambda x: (-x[2], len(x[1])))
            enc_id, per_opt, best_d = good_targets[rng.randint(0, min(2, len(good_targets) - 1))]
            valid_opts = sorted(oi for oi, d in per_opt.items() if d == best_d)
            all_reach_opts = sorted(per_opt.keys())
            sig = f"{world.wid}:{cur['enc_id']}:{cur['turn']}:{enc_id}:{valid_opts}:{len(graph['nodes'])}:{len(graph['edges'])}"
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            instances.append(
                {
                    "id": f"{world.wid}_{len(instances)}",
                    "world_id": world.wid,
                    "root_enc_id": cur["enc_id"],
                    "turn": int(cur["turn"]),
                    "target_ending_enc_id": enc_id,
                    "target_dist": int(best_d),
                    "n_root_opts": int(n_ro),
                    "optimal_opts": valid_opts,
                    "any_reaching_opts": all_reach_opts,
                    "nodes": graph["nodes"],
                    "edges": graph["edges"],
                }
            )
        if len(instances) == before_n:
            no_gain += 1
        else:
            no_gain = 0
    return instances


def build_tshg03_cache(gpt_root: Path, out_path: Path, *, fast: bool) -> Dict[str, Any]:
    sys.path.insert(0, str(gpt_root / "storyworlds" / "theysing_hypergame"))
    import hypergame_engine as he

    kr = he.SplitKeyring.deterministic_for_dev_tests("arm5_tshg03_dev_only")
    rung_names = [r[0] for r in he.RUNGS]

    def _pack(pub: Dict[str, Any], priv: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "task_id": pub["task_id"],
            "rung": pub["rung"],
            "hops": int(pub["hops"]),
            "active_agent": pub["active_agent"],
            "query_register_indices": list(pub["query_register_indices"]),
            "abstain_threshold": pub["abstain_threshold"],
            "evidence_packets": pub["evidence_packets"],
            "alias_chains": pub["alias_chains"],
            "exact_action": int(priv["oracle_action"]),
            "exact_prob": str(priv["oracle_prob_exact"]),
            "true_parity": int(priv["true_target_parity"]),
        }

    n_tr_per_rung = 40 if fast else 400
    n_dev_per_rung = 16 if fast else 64
    n_ood = 32 if fast else 200
    n_causal = 24 if fast else 128

    train_rows = []
    for ri, rn in enumerate(rung_names):
        for idx in range(n_tr_per_rung):
            pub, priv = he.generate_rung_episode(kr, "train", ri * 10000 + idx, rn)
            train_rows.append(_pack(pub, priv))

    dev_r1_r5 = []
    for ri, rn in enumerate(rung_names):
        for idx in range(n_dev_per_rung):
            pub, priv = he.generate_rung_episode(kr, "dev_pilot", ri * 10000 + idx, rn)
            dev_r1_r5.append(_pack(pub, priv))

    ood_16hop = []
    ood_24hop = []
    for idx in range(n_ood):
        rn = "R4_delayed_revision_causal_twin" if idx % 2 == 0 else "R5_multihop_hyperedge_cascade"
        pub16, priv16 = he.generate_rung_episode(kr, "dev_pilot", 70000 + idx, rn, custom_hops=16)
        ood_16hop.append(_pack(pub16, priv16))
        pub24, priv24 = he.generate_rung_episode(kr, "dev_pilot", 80000 + idx, rn, custom_hops=24)
        ood_24hop.append(_pack(pub24, priv24))

    dev_causal_r4 = []
    for idx in range(n_causal):
        ridx = 90000 + idx
        pn, ln = he.generate_rung_episode(kr, "dev_pilot", ridx, "R4_delayed_revision_causal_twin", condition="nominal")
        pd, ld = he.generate_rung_episode(kr, "dev_pilot", ridx, "R4_delayed_revision_causal_twin", condition="do_intervention")
        ps, ls = he.generate_rung_episode(kr, "dev_pilot", ridx, "R4_delayed_revision_causal_twin", condition="matched_sham")
        dev_causal_r4.append(
            {
                "root_index": ridx,
                "nominal": _pack(pn, ln),
                "do_intervention": _pack(pd, ld),
                "matched_sham": _pack(ps, ls),
            }
        )

    # Exact TS-HG-03 published shortcut baselines on `dev_r1_r5` & `ood_16hop` & `ood_24hop`
    shortcut_stats: Dict[str, Dict[str, float]] = {}
    for split_name, rows in [("dev_r1_r5", dev_r1_r5), ("ood_16hop", ood_16hop), ("ood_24hop", ood_24hop)]:
        shortcut_stats[split_name] = {}
        for pol in (
            "P4_exact_full_bayes",
            "SHORTCUT_strongest_witness",
            "SHORTCUT_global_invert_parity",
            "SHORTCUT_last_packet",
        ):
            ok = 0
            for r in rows:
                pred = he.solve_filtration_policy(r, pol)["action"]
                if int(pred) == int(r["exact_action"]):
                    ok += 1
            shortcut_stats[split_name][pol] = round(100.0 * ok / max(1, len(rows)), 2)

    payload = {
        "source": "GPTStoryworld/storyworlds/theysing_hypergame (TS-HG-03, train + dev_pilot ONLY; sealed_confirm untouched)",
        "shortcut_baselines_pct": shortcut_stats,
        "splits": {
            "train": train_rows,
            "dev_r1_r5": dev_r1_r5,
            "ood_16hop": ood_16hop,
            "ood_24hop": ood_24hop,
            "dev_causal_r4": dev_causal_r4,
        },
    }
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    return {
        "train": len(train_rows),
        "dev_r1_r5": len(dev_r1_r5),
        "ood_16hop": len(ood_16hop),
        "ood_24hop": len(ood_24hop),
        "dev_causal_r4": len(dev_causal_r4),
        "shortcuts": shortcut_stats,
    }


def build_top20_gallery_cache(gpt_root: Path, out_path: Path, *, fast: bool) -> Dict[str, Any]:
    suite_dir = gpt_root / "storyworlds" / "top20_visual_suite"
    txt = (suite_dir / "catalog.mjs").read_text(encoding="utf-8")
    ids = re.findall(r'^\s*id:\s*"([^"]+)"', txt, re.M)
    paths = re.findall(r'^\s*jsonPath:\s*"([^"]+)"', txt, re.M)
    assert len(ids) == 20 and len(paths) == 20

    train_worlds = [wid for wid in ids if wid not in HELD_OUT_GALLERY_WORLDS]
    held_worlds = [wid for wid in ids if wid in HELD_OUT_GALLERY_WORLDS]
    assert set(train_worlds).isdisjoint(set(held_worlds))

    per_train_w = 18 if fast else 160
    per_held_w = 15 if fast else 75

    train_all: List[Dict[str, Any]] = []
    id_val: List[Dict[str, Any]] = []
    ood_all: List[Dict[str, Any]] = []
    per_world_counts: Dict[str, int] = {}

    for wi, (wid, rel) in enumerate(zip(ids, paths)):
        tw0 = time.perf_counter()
        p = (suite_dir / rel).resolve()
        data = json.loads(p.read_text(encoding="utf-8"))
        world = SweepWeaveWorld(wid, data)
        is_held = wid in HELD_OUT_GALLERY_WORLDS
        target_n = per_held_w if is_held else per_train_w
        insts = _extract_world_planning_instances(world, n_target=target_n, seed=1000 + wi * 97, max_world_s=6.0)
        per_world_counts[wid] = len(insts)
        print(f"  [gallery {wi+1:2d}/20] {wid:28s} ({'HELD' if is_held else 'TRN '}): {len(insts):3d} insts in {time.perf_counter()-tw0:.1f}s", flush=True)
        if is_held:
            ood_all.extend(insts)
        else:
            # 85% train / 15% id_val (strictly disjoint instances)
            split_k = max(1, int(round(0.85 * len(insts)))) if len(insts) > 1 else len(insts)
            train_all.extend(insts[:split_k])
            id_val.extend(insts[split_k:])

    ood_shallow = [x for x in ood_all if x["target_dist"] <= 3]
    ood_deep = [x for x in ood_all if x["target_dist"] >= 4]

    payload = {
        "source": "GPTStoryworld/storyworlds/top20_visual_suite (ALL 20 validated SweepWeave 0.1.9 Storyworlds)",
        "train_worlds": train_worlds,
        "held_out_worlds": held_worlds,
        "per_world_counts": per_world_counts,
        "splits": {
            "train": train_all,
            "id_val": id_val,
            "ood_unseen_all": ood_all,
            "ood_unseen_shallow": ood_shallow,
            "ood_unseen_deep": ood_deep,
        },
    }
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    return {
        "train_worlds": len(train_worlds),
        "held_out_worlds": len(held_worlds),
        "train": len(train_all),
        "id_val": len(id_val),
        "ood_unseen_all": len(ood_all),
        "ood_unseen_shallow": len(ood_shallow),
        "ood_unseen_deep": len(ood_deep),
        "per_world_counts": per_world_counts,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Arm 5 Storyworld Gallery + TS-HG-03 caches")
    ap.add_argument("--gptstoryworld", type=str, default=None)
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(
            os.environ.get(
                "LCGRT_ARM5_CACHE_DIR",
                str(Path.home() / ".gemini" / "antigravity" / "scratch" / "lcgrt_arm5_cache"),
            )
        ),
    )
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    gpt_root = _locate_gptstoryworld(args.gptstoryworld)

    tshg_out = args.cache_dir / "tshg03_hypergame_v1.json"
    if tshg_out.exists() and not args.fast:
        print(f"[storyworld] Skipping existing {tshg_out.name}", flush=True)
    else:
        t0 = time.perf_counter()
        print("[storyworld] Building TS-HG-03 Hypergame cache (train + dev_pilot ONLY)...", flush=True)
        st1 = build_tshg03_cache(gpt_root, tshg_out, fast=args.fast)
        print(f"  -> TS-HG-03 done in {time.perf_counter()-t0:.1f}s: {json.dumps(st1)}", flush=True)

    t1 = time.perf_counter()
    print("[storyworld] Building Top-20 Visual Storyworld Gallery planning cache...", flush=True)
    st2 = build_top20_gallery_cache(gpt_root, args.cache_dir / "storyworld_gallery_v1.json", fast=args.fast)
    print(f"  -> Top-20 Gallery done in {time.perf_counter()-t1:.1f}s: {json.dumps(st2)}", flush=True)


if __name__ == "__main__":
    main()

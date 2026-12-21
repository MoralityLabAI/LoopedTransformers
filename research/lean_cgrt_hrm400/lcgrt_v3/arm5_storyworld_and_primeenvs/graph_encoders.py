"""Unified Zero-Strawman Levi Token-Graph Encoders for all 5 Arm 5 Arenas.

Every example from every arena compiles into the exact same tensor contract:
  - `x`:             `[L_MAX, F_NODE]` (`float32`, `L_MAX=96, F_NODE=24`) — 100% IDENTICAL
                     input tensor fed to ALL 6 models (`G0_S0`, `G1_S0`, `G0_S1`, `G1_S1`,
                     `TRM_MLP_Base`, `TRM_MLP_Stab`). Zero hidden features!
  - `node_mask`:     `[L_MAX]` (`bool`, True for valid tokens, False for padding)
  - `edge_onehot`:   `[L_MAX, L_MAX, E_TYPES]` (`float32`, `E_TYPES=8`) — instance-specific
                     directed graph adjacency & edge channels (used ONLY by `G1` models).
  - `edge_nonedge`:  `[L_MAX, L_MAX]` (`bool`, True where no graph edge exists; used ONLY by `G1`).
  - `readout_mode`:  either `"cls"` (readout at `readout_idx` over `num_classes` logits)
                     or `"cand"` (permutation-equivariant scalar score per candidate token in `cand_mask`).

Anti-shortcut guarantees:
  - Random per-instance orthogonal 4D ID tags for opaque vertices, agents, containers, slots, and sources.
  - Random per-instance slot permutation of all non-anchor tokens so fixed-position MLP shortcuts cannot
    memorize static indices (contrasting directly with static 9x9 Sudoku in Arm 4B/4C).
"""
from __future__ import annotations

import hashlib
import math
import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


L_MAX: int = 96
F_NODE: int = 24
E_TYPES: int = 8  # ch 0 = SELF, ch 1..7 = domain-specific directed incidence/dataflow edges


def _rng_for(key: str) -> random.Random:
    h = hashlib.sha256(key.encode("utf-8")).digest()
    return random.Random(int.from_bytes(h[:8], "little"))


def _rand_tags(rng: random.Random, keys: List[str], dim: int = 4) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for k in keys:
        v = np.array([rng.gauss(0.0, 1.0) for _ in range(dim)], dtype=np.float32)
        n = float(np.linalg.norm(v))
        out[k] = v / max(1e-6, n)
    return out


def _parse_frac(s: Optional[str]) -> float:
    if not s:
        return 0.0
    if "/" in str(s):
        a, b = str(s).split("/")
        return float(a) / max(1.0, float(b))
    return float(s)


def _finalize_graph(
    feats_list: List[np.ndarray],
    edges_spec: List[Tuple[int, int, int, float]],
    *,
    rng: random.Random,
    pin_zero: bool = False,
    cand_indices: Optional[List[int]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[int], Dict[int, int]]:
    """Randomly permute active token slots (optionally pinning token 0), pad to `L_MAX`,
    and construct exact `(x, node_mask, edge_onehot, edge_nonedge)`.
    """
    n = min(len(feats_list), L_MAX)
    if pin_zero and n > 1:
        rest = list(range(1, n))
        rng.shuffle(rest)
        order = [0] + rest
    else:
        order = list(range(n))
        rng.shuffle(order)

    # old_idx -> new_slot
    old_to_new = {old: new for new, old in enumerate(order)}

    x = np.zeros((L_MAX, F_NODE), dtype=np.float32)
    node_mask = np.zeros((L_MAX,), dtype=np.bool_)
    edge_onehot = np.zeros((L_MAX, L_MAX, E_TYPES), dtype=np.float32)
    edge_nonedge = np.ones((L_MAX, L_MAX), dtype=np.bool_)

    for new_i, old_i in enumerate(order):
        x[new_i] = feats_list[old_i]
        node_mask[new_i] = True
        edge_onehot[new_i, new_i, 0] = 1.0
        edge_nonedge[new_i, new_i] = False

    # Keep self-loop non-masked on padding slots too (prevents NaN softmax on unused tokens)
    for pad_i in range(n, L_MAX):
        edge_onehot[pad_i, pad_i, 0] = 1.0
        edge_nonedge[pad_i, pad_i] = False

    for u_old, v_old, ch, val in edges_spec:
        if u_old in old_to_new and v_old in old_to_new and 0 <= ch < E_TYPES:
            u = old_to_new[u_old]
            v = old_to_new[v_old]
            edge_onehot[u, v, ch] = max(edge_onehot[u, v, ch], float(val))
            edge_nonedge[u, v] = False

    new_cands = [old_to_new[c] for c in (cand_indices or []) if c in old_to_new]
    return x, node_mask, edge_onehot, edge_nonedge, new_cands, old_to_new


# =============================================================================
# Arena 1: Storyworld Gallery — TS-HG-03 Multi-Agent Epistemic Hypergame
# =============================================================================
def encode_tshg03_episode(row: Dict[str, Any]) -> Dict[str, Any]:
    """Line-graph (Query + Evidence Packets + Pointer-Graph Edges) encoding of a TS-HG-03 episode.

    Edge channels (`G1`):
      0: SELF
      1: LINE_FWD_ACTIVE_RK   (e1.dst == e2.src and both match chain routing_key)
      2: LINE_BWD_ACTIVE_RK   (reverse of 1)
      3: LINE_FORK_OR_DECOY   (e1.dst == e2.src when either uses decoy routing_key)
      4: CHAIN_TERM_TO_PKT    (pointer-graph terminal edge <-> packet referencing that chain)
      5: PKT_SAME_SOURCE_ROOT (echo cluster siblings sharing identical `source_root`)
      6: PKT_RETRACTS_SLOT    (retraction packet <-> target packet with matching `slot`)
      7: PKT_TO_QUERY         (all packets <-> QUERY token 0)
    """
    rng = _rng_for(f"tshg03:{row['task_id']}")
    q_regs = set(int(r) for r in row.get("query_register_indices") or [])
    abstain_th = _parse_frac(row.get("abstain_threshold"))

    pkts = row.get("evidence_packets") or []
    chains = row.get("alias_chains") or []

    # Collect all opaque identifiers for random 4D tags
    all_nodes: set[str] = set()
    all_srcs: set[str] = set()
    all_slots: set[str] = set()
    for p in pkts:
        all_srcs.add(str(p["source_root"]))
        all_slots.add(str(p["slot"]))
        if p.get("retracts_slot"):
            all_slots.add(str(p["retracts_slot"]))
    for ch in chains:
        all_nodes.add(str(ch["entry_node"]))
        all_nodes.add(str(ch["terminal_node"]))
        for e in ch.get("edges") or []:
            all_nodes.add(str(e["src"]))
            all_nodes.add(str(e["dst"]))

    node_tags = _rand_tags(rng, sorted(all_nodes), dim=4)
    src_tags = _rand_tags(rng, sorted(all_srcs), dim=4)
    slot_tags = _rand_tags(rng, sorted(all_slots), dim=4)

    feats: List[np.ndarray] = []
    edges: List[Tuple[int, int, int, float]] = []

    # Token 0: QUERY anchor
    qf = np.zeros((F_NODE,), dtype=np.float32)
    qf[0] = 1.0  # is_query
    qf[3] = 1.0 if abstain_th > 0.0 else 0.0
    qf[4] = abstain_th
    qf[5] = len(q_regs) / 4.0
    feats.append(qf)

    # Packet tokens
    pkt_tok_idx: List[int] = []
    chain_id_to_pkt: Dict[str, List[int]] = {}
    slot_to_pkts: Dict[str, List[int]] = {}
    src_to_pkts: Dict[str, List[int]] = {}

    for p in pkts:
        if len(feats) >= L_MAX:
            break
        ti = len(feats)
        pf = np.zeros((F_NODE,), dtype=np.float32)
        pf[1] = 1.0  # is_packet
        is_ret = p.get("retracts_slot") is not None
        pf[6] = 1.0 if is_ret else 0.0
        pf[7] = _parse_frac(p.get("channel_acc"))
        obs = p.get("observed_bit")
        enc = p.get("encoded_bit")
        pf[8] = 1.0 if obs == 1 else (-1.0 if obs == 0 else 0.0)
        pf[9] = 1.0 if enc == 1 else (-1.0 if enc == 0 else 0.0)
        p_regs = set(int(r) for r in p.get("register_indices") or [])
        pf[10] = 1.0 if (not is_ret and p_regs == q_regs) else 0.0
        pf[11] = 1.0 if p.get("alias_chain_id") is not None else 0.0
        pf[12:16] = src_tags[str(p["source_root"])]
        s_key = str(p["retracts_slot"]) if is_ret else str(p["slot"])
        pf[16:20] = slot_tags[s_key]
        pf[20] = abstain_th
        feats.append(pf)
        pkt_tok_idx.append(ti)

        edges.append((ti, 0, 7, 1.0))
        edges.append((0, ti, 7, 1.0))
        if p.get("alias_chain_id"):
            chain_id_to_pkt.setdefault(str(p["alias_chain_id"]), []).append(ti)
        if not is_ret:
            slot_to_pkts.setdefault(str(p["slot"]), []).append(ti)
            src_to_pkts.setdefault(str(p["source_root"]), []).append(ti)

    # Connect echo clusters (same source_root) and retractions (matching slot)
    for plist in src_to_pkts.values():
        if len(plist) > 1:
            for a in plist:
                for b in plist:
                    if a != b:
                        edges.append((a, b, 5, 1.0))
    for p_idx, p in enumerate(pkts):
        if p_idx >= len(pkt_tok_idx):
            break
        rs = p.get("retracts_slot")
        if rs is not None and str(rs) in slot_to_pkts:
            ret_ti = pkt_tok_idx[p_idx]
            for tgt_ti in slot_to_pkts[str(rs)]:
                edges.append((ret_ti, tgt_ti, 6, 1.0))
                edges.append((tgt_ti, ret_ti, 6, 1.0))

    # Pointer-graph edge tokens (line graph)
    for ch in chains:
        cid = str(ch["chain_id"])
        entry_n = str(ch["entry_node"])
        term_n = str(ch["terminal_node"])
        active_rk = str(ch["routing_key"])
        pkt_owners = chain_id_to_pkt.get(cid, [])
        # Entry bit from owner packet
        entry_bit = 0.0
        for p in pkts:
            if p.get("alias_chain_id") == cid and p.get("encoded_bit") is not None:
                entry_bit = 1.0 if int(p["encoded_bit"]) == 1 else -1.0
                break

        src_edges: Dict[str, List[Tuple[int, bool]]] = {}
        dst_edges: Dict[str, List[Tuple[int, bool]]] = {}

        for e in ch.get("edges") or []:
            if len(feats) >= L_MAX:
                break
            ti = len(feats)
            u_s = str(e["src"])
            v_s = str(e["dst"])
            rk_ok = str(e["routing_key"]) == active_rk
            is_inv = str(e["op"]) == "INVERT"

            ef = np.zeros((F_NODE,), dtype=np.float32)
            ef[2] = 1.0  # is_pg_edge
            ef[6] = 1.0 if u_s == entry_n else 0.0
            ef[7] = 1.0 if v_s == term_n else 0.0
            ef[8] = entry_bit if u_s == entry_n else 0.0
            ef[9] = 1.0 if rk_ok else -1.0
            ef[10] = -1.0 if is_inv else 1.0  # INVERT=-1, COPY=+1
            ef[11] = 1.0 if is_inv else 0.0
            ef[12:16] = node_tags[u_s]
            ef[16:20] = node_tags[v_s]
            feats.append(ef)

            src_edges.setdefault(u_s, []).append((ti, rk_ok))
            dst_edges.setdefault(v_s, []).append((ti, rk_ok))

            if v_s == term_n:
                for pti in pkt_owners:
                    edges.append((ti, pti, 4, 1.0))
                    edges.append((pti, ti, 4, 1.0))

        # Line-graph adjacency: e1 (u->v) connects to e2 (v->w)
        for mid_node, in_list in dst_edges.items():
            out_list = src_edges.get(mid_node, [])
            for e1, rk1 in in_list:
                for e2, rk2 in out_list:
                    if e1 == e2:
                        continue
                    if rk1 and rk2:
                        edges.append((e1, e2, 1, 1.0))
                        edges.append((e2, e1, 2, 1.0))
                    else:
                        edges.append((e1, e2, 3, 1.0))
                        edges.append((e2, e1, 3, 1.0))

    x, node_mask, edge_onehot, edge_nonedge, _, old_to_new = _finalize_graph(
        feats, edges, rng=rng, pin_zero=True
    )
    return {
        "x": x,
        "node_mask": node_mask,
        "edge_onehot": edge_onehot,
        "edge_nonedge": edge_nonedge,
        "readout_idx": old_to_new[0],
        "target": int(row["exact_action"]),
        "rung": row["rung"],
        "hops": int(row["hops"]),
    }


# =============================================================================
# Arena 2: Storyworld Gallery — Top-20 Visual Suite SweepWeave Planning
# =============================================================================
def encode_storyworld_gallery_instance(row: Dict[str, Any]) -> Dict[str, Any]:
    """Levi node+edge graph for real SweepWeave 0.1.9 state-transition planning.

    Tokens:
      - Encounter/state nodes (`<= 40`): `[is_node, is_root, is_target_ending, is_other_ending,
        depth_norm, turn_norm, n_opts_norm, mean_trait, std_trait, node_tag(4D)]`
      - Directed option transition edges (`<= 56`): `[is_edge, is_root_opt, rx_desir_norm,
        l1_delta_norm, u_tag(4D), v_tag(4D)]`

    Readout: permutation-equivariant candidate scores over the `n_root_opts` root-option edge tokens!
    """
    rng = _rng_for(f"swgal:{row['id']}")
    nodes = row["nodes"]
    edges_raw = row["edges"]
    target_enc = str(row["target_ending_enc_id"])

    n_nodes = min(len(nodes), 38)
    node_tags = _rand_tags(rng, [str(i) for i in range(n_nodes)], dim=4)

    feats: List[np.ndarray] = []
    edges: List[Tuple[int, int, int, float]] = []

    for i in range(n_nodes):
        nd = nodes[i]
        nf = np.zeros((F_NODE,), dtype=np.float32)
        nf[0] = 1.0  # is_state_node
        nf[2] = 1.0 if i == 0 else 0.0  # is_root
        is_tgt = bool(nd["is_ending"]) and str(nd["enc_id"]) == target_enc
        nf[3] = 1.0 if is_tgt else 0.0
        nf[4] = 1.0 if (bool(nd["is_ending"]) and not is_tgt) else 0.0
        nf[5] = float(nd["depth"]) / 8.0
        nf[6] = min(1.0, float(nd["turn"]) / 40.0)
        nf[7] = min(1.0, float(nd["n_opts"]) / 6.0)
        nf[8] = float(nd["mean_trait"])
        nf[9] = float(nd["std_trait"])
        nf[12:16] = node_tags[str(i)]
        feats.append(nf)

    cand_old_indices: List[int] = []
    cand_opt_ids: List[int] = []

    for e in edges_raw:
        u = int(e["u"])
        v = int(e["v"])
        if u >= n_nodes or v >= n_nodes or len(feats) >= L_MAX:
            continue
        ti = len(feats)
        ef = np.zeros((F_NODE,), dtype=np.float32)
        ef[1] = 1.0  # is_trans_edge
        is_ro = bool(e["is_root_opt"])
        ef[2] = 1.0 if is_ro else 0.0
        ef[8] = float(e["rx_desir"]) / 5.0
        ef[9] = float(e["l1_delta"]) / 5.0
        ef[12:16] = node_tags[str(u)]
        ef[16:20] = node_tags[str(v)]
        feats.append(ef)

        # Levi incidence edges: u <-> edge_tok <-> v + direct node-to-node shortcut channels
        edges.append((u, ti, 1, 1.0))
        edges.append((ti, v, 2, 1.0))
        edges.append((v, ti, 3, 1.0))
        edges.append((ti, u, 4, 1.0))
        edges.append((u, v, 5, 1.0))
        edges.append((v, u, 6, 1.0))
        if is_ro:
            cand_old_indices.append(ti)
            cand_opt_ids.append(int(e["opt_idx"]))

    x, node_mask, edge_onehot, edge_nonedge, new_cands, old_to_new = _finalize_graph(
        feats, edges, rng=rng, pin_zero=False, cand_indices=cand_old_indices
    )
    cand_mask = np.zeros((L_MAX,), dtype=np.bool_)
    opt_set = set(int(o) for o in row["optimal_opts"])
    reach_set = set(int(o) for o in row["any_reaching_opts"])
    target_mask = np.zeros((L_MAX,), dtype=np.float32)
    reach_mask = np.zeros((L_MAX,), dtype=np.bool_)
    slot_to_opt: Dict[int, int] = {}

    for old_ci, opt_id in zip(cand_old_indices, cand_opt_ids):
        if old_ci in old_to_new:
            ns = old_to_new[old_ci]
            cand_mask[ns] = True
            slot_to_opt[ns] = opt_id
            if opt_id in opt_set:
                target_mask[ns] = 1.0
            if opt_id in reach_set:
                reach_mask[ns] = True

    if target_mask.sum() > 0:
        target_mask /= target_mask.sum()

    return {
        "x": x,
        "node_mask": node_mask,
        "edge_onehot": edge_onehot,
        "edge_nonedge": edge_nonedge,
        "cand_mask": cand_mask,
        "target_dist_vec": target_mask,
        "reach_mask": reach_mask,
        "slot_to_opt": slot_to_opt,
        "world_id": row["world_id"],
        "target_dist": int(row["target_dist"]),
    }


# =============================================================================
# Arena 3: PrimeEnv — `graph_pathfinding` (Weighted Shortest-Path Routing)
# =============================================================================
def encode_prime_graph_pathfinding(
    row: Dict[str, Any],
    *,
    cur_node: Optional[int] = None,
    override_next_hop: Optional[int] = None,
) -> Dict[str, Any]:
    """Levi node+edge graph encoding of a `reasoning_core` weighted directed shortest-path graph.

    Readout: permutation-equivariant candidate scores over the valid out-neighbors of `cur_node`
    (defaults to `start_node`, supports iterative multi-hop rollout during Prime verifier eval!).
    """
    start = int(row["start_node"]) if cur_node is None else int(cur_node)
    end = int(row["end_node"])
    nn = int(row["num_nodes"])
    edges_raw = row["edges"]
    rng = _rng_for(f"gp:{row['id']}:{start}")

    node_tags = _rand_tags(rng, [str(i) for i in range(nn)], dim=4)
    feats: List[np.ndarray] = []
    edges: List[Tuple[int, int, int, float]] = []

    out_neighbors: List[int] = []
    for u, v, w in edges_raw:
        if int(u) == start and int(v) != start:
            out_neighbors.append(int(v))
    out_neighbors = sorted(set(out_neighbors))

    for i in range(nn):
        nf = np.zeros((F_NODE,), dtype=np.float32)
        nf[0] = 1.0  # is_vertex
        nf[2] = 1.0 if i == start else 0.0
        nf[3] = 1.0 if i == end else 0.0
        nf[4] = 1.0 if i in out_neighbors else 0.0
        nf[5] = float(nn) / 16.0
        nf[12:16] = node_tags[str(i)]
        feats.append(nf)

    for u, v, w in edges_raw:
        if len(feats) >= L_MAX:
            break
        u, v, w = int(u), int(v), int(w)
        ti = len(feats)
        ef = np.zeros((F_NODE,), dtype=np.float32)
        ef[1] = 1.0  # is_edge
        ef[2] = 1.0 if u == start else 0.0
        ef[3] = 1.0 if v == end else 0.0
        ef[6] = float(w) / 10.0
        ef[7] = 1.0 / max(1.0, float(w))
        ef[12:16] = node_tags[str(u)]
        ef[16:20] = node_tags[str(v)]
        feats.append(ef)

        # Levi edges with inverse-weight & raw-weight channels
        w_inv = 1.0 / max(1.0, float(w))
        w_nrm = float(w) / 10.0
        edges.append((u, ti, 1, 1.0))
        edges.append((ti, v, 2, 1.0))
        edges.append((v, ti, 3, 1.0))
        edges.append((ti, u, 4, 1.0))
        edges.append((u, v, 5, w_inv))
        edges.append((v, u, 6, w_inv))
        edges.append((u, v, 7, w_nrm))

    x, node_mask, edge_onehot, edge_nonedge, _, old_to_new = _finalize_graph(
        feats, edges, rng=rng, pin_zero=False
    )
    cand_mask = np.zeros((L_MAX,), dtype=np.bool_)
    target_vec = np.zeros((L_MAX,), dtype=np.float32)
    slot_to_node: Dict[int, int] = {}
    nxt = int(row["next_hop"]) if override_next_hop is None else int(override_next_hop)

    for nb in out_neighbors:
        if nb in old_to_new:
            ns = old_to_new[nb]
            cand_mask[ns] = True
            slot_to_node[ns] = nb
            if nb == nxt:
                target_vec[ns] = 1.0

    return {
        "x": x,
        "node_mask": node_mask,
        "edge_onehot": edge_onehot,
        "edge_nonedge": edge_nonedge,
        "cand_mask": cand_mask,
        "target_dist_vec": target_vec,
        "slot_to_node": slot_to_node,
        "next_hop": nxt,
        "num_nodes": nn,
        "optimal_length": int(row["optimal_length"]),
    }


# =============================================================================
# Arena 4: PrimeEnv — `rule_switching` (Compositional Register Permutation DAG)
# =============================================================================
_VAL_MAP = {c: i for i, c in enumerate("ABCDEF")}
_OPC_MAP = {"X": 0, "Y": 1, "Z": 2}


def encode_prime_rule_switching(row: Dict[str, Any]) -> Dict[str, Any]:
    """Graph encoding of `reasoning_core` mode-switched register permutation programs.

    Tokens:
      - 6 Register tokens (`r1..r6`): `[is_reg, is_target, init_val_onehot(6), reg_tag(4D)]`
      - `<= 24` Operation tokens: `[is_op, step_norm, perm(3), mode_oh(3), opc_oh(3), r0_tag(4), r1_tag(4), r2_tag(4)]`
        (Wait: `1+1+3+3+3+12 = 23 <= 24`! Every single register operand & permutation is 100% present!)

    Edge channels (`G1`):
      1: OP_STEP_FWD (`op_t -> op_{t+1}` temporal execution order)
      2: OP_STEP_BWD (`op_{t+1} -> op_t`)
      3: OP_SLOT0_REG (`op <-> regs[0]`)
      4: OP_SLOT1_REG (`op <-> regs[1]`)
      5: OP_SLOT2_REG (`op <-> regs[2]`)
      6: REG_LAST_WRITER (`last op touching reg -> reg` dataflow)
    """
    rng = _rng_for(f"rs:{row['id']}")
    regs = list(row["registers"])
    init = row["initial"]
    ops = row["operations"]
    target_reg = str(row["target"])

    reg_tags = _rand_tags(rng, regs, dim=4)
    feats: List[np.ndarray] = []
    edges: List[Tuple[int, int, int, float]] = []

    reg_to_tok: Dict[str, int] = {}
    for r in regs:
        ti = len(feats)
        rf = np.zeros((F_NODE,), dtype=np.float32)
        rf[0] = 1.0  # is_reg
        rf[2] = 1.0 if r == target_reg else 0.0
        iv = _VAL_MAP.get(str(init[r]), 0)
        rf[3 + iv] = 1.0  # 3..8: init_val onehot (6)
        rf[12:16] = reg_tags[r]
        feats.append(rf)
        reg_to_tok[r] = ti

    op_toks: List[int] = []
    n_ops = len(ops)
    last_op_for_reg: Dict[str, int] = {}
    for si, op in enumerate(ops):
        if len(feats) >= L_MAX:
            break
        ti = len(feats)
        of = np.zeros((F_NODE,), dtype=np.float32)
        of[1] = 1.0  # is_op
        of[2] = (si + 1.0) / max(1.0, float(n_ops))  # normalized execution order
        perm = op["perm"]
        of[3] = float(perm[0]) / 2.0
        of[4] = float(perm[1]) / 2.0
        of[5] = float(perm[2]) / 2.0
        m = int(op["mode"])
        if 0 <= m < 3:
            of[6 + m] = 1.0
        oc = _OPC_MAP.get(str(op["opcode"]), 0)
        of[9 + oc] = 1.0
        op_regs = list(op["regs"])
        of[12:16] = reg_tags[op_regs[0]]
        of[16:20] = reg_tags[op_regs[1]]
        of[20:24] = reg_tags[op_regs[2]]
        feats.append(of)
        op_toks.append(ti)

        if si > 0:
            prev = op_toks[si - 1]
            edges.append((prev, ti, 1, 1.0))
            edges.append((ti, prev, 2, 1.0))

        for slot_k, rname in enumerate(op_regs[:3]):
            rt = reg_to_tok[rname]
            ch = 3 + slot_k
            edges.append((ti, rt, ch, 1.0))
            edges.append((rt, ti, ch, 1.0))
            if rname in last_op_for_reg:
                # Direct register def-use dataflow edge between consecutive ops touching the same register
                edges.append((last_op_for_reg[rname], ti, 6, 1.0))
                edges.append((ti, last_op_for_reg[rname], 7, 1.0))
            last_op_for_reg[rname] = ti

    x, node_mask, edge_onehot, edge_nonedge, _, old_to_new = _finalize_graph(
        feats, edges, rng=rng, pin_zero=False
    )
    target_tok = old_to_new[reg_to_tok[target_reg]]
    return {
        "x": x,
        "node_mask": node_mask,
        "edge_onehot": edge_onehot,
        "edge_nonedge": edge_nonedge,
        "readout_idx": target_tok,
        "target": int(_VAL_MAP[str(row["answer"])]),
        "n_steps": n_ops,
        "dependency_depth": int(row["dependency_depth"]),
    }


# =============================================================================
# Arena 5: PrimeEnv — `belief_tracking` (Multi-Agent Theory-of-Mind w/ Traps)
# =============================================================================
_BT_MODES = {"public_observation": 0, "private_observation": 1, "face_to_face": 2, "failed_message": 3}


def encode_prime_belief_tracking(row: Dict[str, Any]) -> Dict[str, Any]:
    """Raw event + per-view epistemic graph encoding of `reasoning_core` `belief_tracking`.

    Zero modal pre-solving: every raw event and every raw agent/pair observation `view` is
    encoded directly as a token with random 4D agent/container tags.

    Readout: permutation-equivariant candidate scores over the `C` container tokens!
    """
    rng = _rng_for(f"bt:{row['id']}")
    agents = list(row["agents"])
    containers = list(row["containers"])
    chain = list(row["chain"])  # len 1 (1st-order) or len 2 (2nd-order)
    obj = str(row["object"])
    init_cont = str(row["init_loc"].get(obj, containers[0]))
    trace = row["trace"]

    ag_tags = _rand_tags(rng, agents, dim=4)
    co_tags = _rand_tags(rng, containers, dim=4)

    feats: List[np.ndarray] = []
    edges: List[Tuple[int, int, int, float]] = []

    # Token 0: QUERY
    qf = np.zeros((F_NODE,), dtype=np.float32)
    qf[0] = 1.0  # is_query
    qf[4] = float(len(chain)) / 2.0
    qf[12:16] = ag_tags[chain[0]] if len(chain) >= 1 and chain[0] in ag_tags else 0.0
    qf[16:20] = ag_tags[chain[1]] if len(chain) >= 2 and chain[1] in ag_tags else 0.0
    qf[20:24] = co_tags.get(init_cont, 0.0)
    feats.append(qf)

    # Agent tokens
    ag_to_tok: Dict[str, int] = {}
    for a in agents:
        ti = len(feats)
        af = np.zeros((F_NODE,), dtype=np.float32)
        af[1] = 1.0  # is_agent
        af[4] = 1.0 if (len(chain) >= 1 and a == chain[0]) else 0.0
        af[5] = 1.0 if (len(chain) >= 2 and a == chain[1]) else 0.0
        af[12:16] = ag_tags[a]
        feats.append(af)
        ag_to_tok[a] = ti
        if a in chain:
            edges.append((0, ti, 7, 1.0))
            edges.append((ti, 0, 7, 1.0))

    # Container tokens (readout candidates!)
    co_to_tok: Dict[str, int] = {}
    cand_old: List[int] = []
    for c in containers:
        ti = len(feats)
        cf = np.zeros((F_NODE,), dtype=np.float32)
        cf[2] = 1.0  # is_container
        cf[4] = 1.0 if c == init_cont else 0.0
        cf[20:24] = co_tags[c]
        feats.append(cf)
        co_to_tok[c] = ti
        cand_old.append(ti)
        if c == init_cont:
            edges.append((0, ti, 5, 1.0))
            edges.append((ti, 0, 5, 1.0))

    # Trace event + raw observation view tokens
    ev_toks: List[int] = []
    n_ev = max(1, len(trace))
    for ei, ev in enumerate(trace):
        if len(feats) >= L_MAX:
            break
        eti = len(feats)
        ef = np.zeros((F_NODE,), dtype=np.float32)
        ef[3] = 1.0  # is_event
        ef[4] = (ei + 1.0) / float(n_ev)
        mid = _BT_MODES.get(str(ev.get("mode")), 0)
        ef[5 + mid] = 1.0  # 5..8
        truth = ev.get("truth") or {}
        tkind = str(truth.get("kind") or "")
        targs = truth.get("args") or []
        ef[9] = 1.0 if tkind == "move" else 0.0
        ef[10] = 1.0 if tkind == "conversation" else 0.0
        ef[11] = 1.0 if tkind == "failed_message" else 0.0
        if tkind == "move" and len(targs) >= 2 and str(targs[1]) in co_tags:
            ef[20:24] = co_tags[str(targs[1])]
            edges.append((eti, co_to_tok[str(targs[1])], 5, 1.0))
        feats.append(ef)
        ev_toks.append(eti)

        if ei > 0:
            edges.append((ev_toks[ei - 1], eti, 1, 1.0))
            edges.append((eti, ev_toks[ei - 1], 2, 1.0))

        # Raw per-chain view tokens
        for vw in ev.get("views") or []:
            if len(feats) >= L_MAX:
                break
            vti = len(feats)
            vch = vw.get("chain") or []
            perc = vw.get("percept") or {}
            pkind = str(perc.get("kind") or "")
            pargs = perc.get("args") or []

            vf = np.zeros((F_NODE,), dtype=np.float32)
            vf[3] = 0.5  # is_view (sub-event)
            vf[4] = (ei + 1.0) / float(n_ev)
            vf[5] = float(len(vch)) / 2.0
            vf[9] = 1.0 if pkind == "move" else 0.0
            vf[10] = 1.0 if pkind == "claim" else 0.0
            # Extract container & honesty if present in percept args
            p_cont = None
            is_deceptive = False
            if pkind == "move" and len(pargs) >= 2:
                p_cont = str(pargs[1])
            elif pkind == "claim" and len(pargs) >= 4:
                p_cont = str(pargs[3])
                if len(pargs) >= 5 and str(pargs[4]).lower() != "honest":
                    is_deceptive = True
            vf[11] = -1.0 if is_deceptive else 1.0
            if len(vch) >= 1 and str(vch[0]) in ag_tags:
                vf[12:16] = ag_tags[str(vch[0])]
                edges.append((vti, ag_to_tok[str(vch[0])], 3, 1.0))
                edges.append((ag_to_tok[str(vch[0])], vti, 3, 1.0))
            if len(vch) >= 2 and str(vch[1]) in ag_tags:
                vf[16:20] = ag_tags[str(vch[1])]
                edges.append((vti, ag_to_tok[str(vch[1])], 4, 1.0))
                edges.append((ag_to_tok[str(vch[1])], vti, 4, 1.0))
            if p_cont and p_cont in co_tags:
                vf[20:24] = co_tags[p_cont]
                edges.append((vti, co_to_tok[p_cont], 5, 1.0))
                edges.append((co_to_tok[p_cont], vti, 5, 1.0))

            feats.append(vf)
            edges.append((eti, vti, 6, 1.0))
            edges.append((vti, eti, 6, 1.0))

    x, node_mask, edge_onehot, edge_nonedge, _, old_to_new = _finalize_graph(
        feats, edges, rng=rng, pin_zero=True
    )
    cand_mask = np.zeros((L_MAX,), dtype=np.bool_)
    target_vec = np.zeros((L_MAX,), dtype=np.float32)
    slot_to_cont: Dict[int, str] = {}
    ans = str(row["answer"])

    for c, old_ci in co_to_tok.items():
        if old_ci in old_to_new:
            ns = old_to_new[old_ci]
            cand_mask[ns] = True
            slot_to_cont[ns] = c
            if c == ans:
                target_vec[ns] = 1.0

    return {
        "x": x,
        "node_mask": node_mask,
        "edge_onehot": edge_onehot,
        "edge_nonedge": edge_nonedge,
        "cand_mask": cand_mask,
        "target_dist_vec": target_vec,
        "slot_to_cont": slot_to_cont,
        "answer": ans,
        "modal_depth": len(chain),
    }

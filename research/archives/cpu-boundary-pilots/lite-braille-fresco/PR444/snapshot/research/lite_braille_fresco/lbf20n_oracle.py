"""Independent verification oracles and universal witness validator for LBF-20N.

Zero imports from lbf20n_boundary.py or Junction/Boundary message passing.
Provides:
1. Universal witness validator (`validate_witness`).
2. Exhaustive brute-force support oracle (`brute_support`) for small CSPs.
3. Independent AC+DFS support-cover oracle (`dfs_support_oracle`) with explicit
   `OracleCap` distinct from solver caps.
4. Independent chain / ring forward-backward transfer DP oracle
   (`transfer_dp_oracle`) using direct brute-force enumeration of each
   residual component against raw edge relations (supports up to k=128 selectors).
"""
from __future__ import annotations

import collections
import itertools
import time
from typing import Iterable

D = 4
FULL = 15


class OracleCap(Exception):
    """Explicit oracle resource cap — distinct from solver caps and UNSAT."""


def iter_bits(mask: int):
    while mask:
        b = mask & -mask
        yield b.bit_length() - 1
        mask ^= b


def build_rel_map(edges: Iterable[tuple[int, int, tuple[int, ...]]]) -> dict[tuple[int, int], tuple[int, ...]]:
    rel: dict[tuple[int, int], tuple[int, ...]] = {}
    for u, v, rows in edges:
        rel[(u, v)] = tuple(rows)
        inv = [0] * D
        for a in range(D):
            for b in iter_bits(rows[a]):
                inv[b] |= 1 << a
        rel[(v, u)] = tuple(inv)
    return rel


def validate_witness(
    n: int,
    dom: tuple[int, ...],
    edges: tuple[tuple[int, int, tuple[int, ...]], ...],
    evidence: dict[int, int],
    witness: tuple[int, ...] | list[int] | None,
    extra_factors: tuple[tuple[tuple[int, ...], int], ...] = (),
) -> bool:
    """Validate a candidate witness against every original domain, edge, extra factor, and evidence."""
    if witness is None or len(witness) != n:
        return False
    for i, val in enumerate(witness):
        if not (0 <= val < D):
            return False
        if not (dom[i] & (1 << val)):
            return False
    for i, mask in evidence.items():
        if not (mask & (1 << witness[i])):
            return False
    for u, v, rows in edges:
        if not (rows[witness[u]] & (1 << witness[v])):
            return False
    for scope, mask in extra_factors:
        idx = 0
        for pos_i, var in enumerate(scope):
            idx |= witness[var] << (2 * pos_i)
        if not (mask & (1 << idx)):
            return False
    return True


def brute_support(
    n: int,
    dom: tuple[int, ...],
    edges: tuple[tuple[int, int, tuple[int, ...]], ...],
    evidence: dict[int, int],
    extra_factors: tuple[tuple[tuple[int, ...], int], ...] = (),
    world_cap: int = 65536,
) -> tuple[int, ...]:
    """Direct exhaustive enumeration over all original assignments."""
    eff = [dom[i] & evidence.get(i, FULL) for i in range(n)]
    if any(m == 0 for m in eff):
        return (0,) * n
    total = 1
    for m in eff:
        total *= m.bit_count()
        if total > world_cap:
            raise OracleCap("oracle_brute_world_cap")
    out = [0] * n
    for w in itertools.product(*(tuple(iter_bits(m)) for m in eff)):
        ok = True
        for u, v, rows in edges:
            if not (rows[w[u]] & (1 << w[v])):
                ok = False
                break
        if ok and extra_factors:
            for scope, mask in extra_factors:
                idx = 0
                for pos_i, var in enumerate(scope):
                    idx |= w[var] << (2 * pos_i)
                if not (mask & (1 << idx)):
                    ok = False
                    break
        if ok:
            for i, val in enumerate(w):
                out[i] |= 1 << val
    return tuple(out)


def _ac3(
    n: int,
    doms: list[int],
    adj: list[list[int]],
    rel: dict[tuple[int, int], tuple[int, ...]],
) -> list[int] | None:
    d = list(doms)
    if any(x == 0 for x in d):
        return None
    q = collections.deque()
    in_q = set()
    for u in range(n):
        for v in adj[u]:
            q.append((u, v))
            in_q.add((u, v))
    while q:
        u, v = q.popleft()
        in_q.discard((u, v))
        rows = rel[(u, v)]
        dv = d[v]
        new_du = 0
        for a in iter_bits(d[u]):
            if rows[a] & dv:
                new_du |= 1 << a
        if new_du != d[u]:
            if new_du == 0:
                return None
            d[u] = new_du
            for w in adj[u]:
                if w != v and (w, u) not in in_q:
                    q.append((w, u))
                    in_q.add((w, u))
    return d


def _dfs_find_one(
    n: int,
    doms: list[int],
    adj: list[list[int]],
    rel: dict[tuple[int, int], tuple[int, ...]],
    extra_factors: tuple[tuple[tuple[int, ...], int], ...],
    budget: list[int],
    deadline: float,
) -> tuple[int, ...] | None:
    budget[0] -= 1
    if budget[0] < 0 or time.perf_counter() > deadline:
        raise OracleCap("oracle_dfs_budget")
    d = _ac3(n, doms, adj, rel)
    if d is None:
        return None
    # Check extra factors if any
    if extra_factors:
        for scope, mask in extra_factors:
            if all(d[v].bit_count() == 1 for v in scope):
                idx = 0
                for pos_i, var in enumerate(scope):
                    idx |= (d[var].bit_length() - 1) << (2 * pos_i)
                if not (mask & (1 << idx)):
                    return None
    # Choose MRV unassigned variable
    pick = -1
    best_cnt = D + 1
    for i, m in enumerate(d):
        c = m.bit_count()
        if 1 < c < best_cnt:
            best_cnt = c
            pick = i
            if c == 2:
                break
    if pick == -1:
        w = tuple(m.bit_length() - 1 for m in d)
        return w
    for a in iter_bits(d[pick]):
        nd = list(d)
        nd[pick] = 1 << a
        res = _dfs_find_one(n, nd, adj, rel, extra_factors, budget, deadline)
        if res is not None:
            return res
    return None


def dfs_support_oracle(
    n: int,
    dom: tuple[int, ...],
    edges: tuple[tuple[int, int, tuple[int, ...]], ...],
    evidence: dict[int, int],
    extra_factors: tuple[tuple[tuple[int, ...], int], ...] = (),
    node_cap: int = 50000,
    wall_cap_s: float = 2.0,
) -> tuple[int, ...]:
    """Independent AC+DFS witness-cover support oracle with explicit OracleCap."""
    eff = [dom[i] & evidence.get(i, FULL) for i in range(n)]
    if any(m == 0 for m in eff):
        return (0,) * n
    rel = build_rel_map(edges)
    adj: list[list[int]] = [[] for _ in range(n)]
    for u, v, _ in edges:
        adj[u].append(v)
        adj[v].append(u)
    base = _ac3(n, eff, adj, rel)
    if base is None:
        return (0,) * n
    deadline = time.perf_counter() + wall_cap_s
    budget = [node_cap]
    out = [0] * n
    # First find one witness to cover n pairs at once
    w0 = _dfs_find_one(n, base, adj, rel, extra_factors, budget, deadline)
    if w0 is None:
        return (0,) * n
    assert validate_witness(n, dom, edges, evidence, w0, extra_factors)
    for i, val in enumerate(w0):
        out[i] |= 1 << val
    for i in range(n):
        for a in iter_bits(base[i]):
            if out[i] & (1 << a):
                continue
            nd = list(base)
            nd[i] = 1 << a
            w = _dfs_find_one(n, nd, adj, rel, extra_factors, budget, deadline)
            if w is not None:
                assert validate_witness(n, dom, edges, evidence, w, extra_factors)
                for j, val in enumerate(w):
                    out[j] |= 1 << val
    return tuple(out)


def _residual_components(n: int, cut_set: set[int], edges: tuple[tuple[int, int, tuple[int, ...]], ...]) -> list[tuple[int, ...]]:
    left = set(range(n)) - cut_set
    adj: dict[int, list[int]] = {i: [] for i in left}
    for u, v, _ in edges:
        if u in adj and v in adj:
            adj[u].append(v)
            adj[v].append(u)
    comps = []
    while left:
        r = min(left)
        left.remove(r)
        q = [r]
        for cur in q:
            for nb in adj[cur]:
                if nb in left:
                    left.remove(nb)
                    q.append(nb)
        comps.append(tuple(sorted(q)))
    return comps


def _enumerate_component_raw(
    vs: tuple[int, ...],
    local_doms: tuple[int, ...],
    local_edges: list[tuple[int, int, tuple[int, ...]]],
    world_cap: int = 16384,
) -> tuple[bool, tuple[int, ...]]:
    """Direct brute-force enumeration of one residual component (zero message passing)."""
    if any(m == 0 for m in local_doms):
        return False, (0,) * len(vs)
    total = 1
    for m in local_doms:
        total *= m.bit_count()
        if total > world_cap:
            raise OracleCap("oracle_component_world_cap")
    sup = [0] * len(vs)
    feas = False
    for assign in itertools.product(*(tuple(iter_bits(m)) for m in local_doms)):
        ok = True
        for i, j, rows in local_edges:
            if not (rows[assign[i]] & (1 << assign[j])):
                ok = False
                break
        if ok:
            feas = True
            for k, val in enumerate(assign):
                sup[k] |= 1 << val
    return feas, tuple(sup)


def transfer_dp_oracle_batch(
    n: int,
    dom: tuple[int, ...],
    edges: tuple[tuple[int, int, tuple[int, ...]], ...],
    cut: tuple[int, ...],
    queries: list[dict[int, int]],
    *,
    is_ring: bool = False,
) -> list[tuple[int, ...]]:
    """Batch version of `transfer_dp_oracle` sharing per-component brute-force enumerations across queries."""
    k = len(cut)
    if k == 0:
        raise OracleCap("oracle_dp_empty_cut")
    pos_of = {v: idx for idx, v in enumerate(cut)}
    cut_set = set(cut)
    rel = build_rel_map(edges)

    edge_pair_mask: dict[tuple[int, int], tuple[int, ...]] = {}
    for u, v, rows in edges:
        if u in cut_set and v in cut_set:
            pu, pv = pos_of[u], pos_of[v]
            if pv == pu + 1:
                edge_pair_mask[(pu, pv)] = rows
            elif pu == pv + 1:
                edge_pair_mask[(pv, pu)] = rel[(v, u)]
            elif is_ring and ((pu == k - 1 and pv == 0) or (pu == 0 and pv == k - 1)):
                edge_pair_mask[(k - 1, 0)] = rel[(cut[k - 1], cut[0])]
            else:
                raise OracleCap("oracle_dp_unsupported_cut_edge")

    comps = _residual_components(n, cut_set, edges)
    unary_comps: list[list[dict]] = [[] for _ in range(k)]
    pair_comps: dict[tuple[int, int], list[dict]] = collections.defaultdict(list)
    disconnected_comps: list[dict] = []

    for cid, vs in enumerate(comps):
        vs_set = set(vs)
        idx_map = {v: i for i, v in enumerate(vs)}
        local_edges = [(idx_map[u], idx_map[v], rows) for u, v, rows in edges if u in vs_set and v in vs_set]
        b_positions = sorted({pos_of[u] for u in cut if any((u, v) in rel for v in vs)})
        info = {"cid": cid, "vs": vs, "local_edges": local_edges, "b_positions": b_positions}
        if len(b_positions) == 0:
            disconnected_comps.append(info)
        elif len(b_positions) == 1:
            unary_comps[b_positions[0]].append(info)
        elif len(b_positions) == 2:
            p0, p1 = b_positions
            if p1 == p0 + 1:
                pair_comps[(p0, p1)].append(info)
            elif is_ring and p0 == 0 and p1 == k - 1:
                pair_comps[(k - 1, 0)].append(info)
            else:
                raise OracleCap("oracle_dp_nonadjacent_boundary")
        else:
            raise OracleCap("oracle_dp_wide_boundary")

    brute_cache: dict[tuple[int, tuple[int, ...]], tuple[bool, tuple[int, ...]]] = {}

    def eval_comp(info: dict, ld: tuple[int, ...]) -> tuple[bool, tuple[int, ...]]:
        ck = (info["cid"], ld)
        res = brute_cache.get(ck)
        if res is None:
            res = _enumerate_component_raw(info["vs"], ld, info["local_edges"])
            brute_cache[ck] = res
        return res

    results: list[tuple[int, ...]] = []
    for evidence in queries:
        out = [0] * n
        disc_supports = []
        unsat = False
        for info in disconnected_comps:
            vs = info["vs"]
            ld = tuple(dom[v] & evidence.get(v, FULL) for v in vs)
            feas, sup = eval_comp(info, ld)
            if not feas:
                unsat = True
                break
            disc_supports.append((vs, sup))
        if unsat:
            results.append((0,) * n)
            continue

        node_allowed = [dom[cut[t]] & evidence.get(cut[t], FULL) for t in range(k)]
        unary_sup_table: list[list[dict[int, tuple[int, ...]]]] = [[] for _ in range(k)]
        for t in range(k):
            u_var = cut[t]
            for info in unary_comps[t]:
                vs = info["vs"]
                sup_by_val: dict[int, tuple[int, ...]] = {}
                new_mask = 0
                for a in iter_bits(node_allowed[t]):
                    ld = tuple(
                        (dom[v] & evidence.get(v, FULL)) & (rel[(u_var, v)][a] if (u_var, v) in rel else FULL)
                        for v in vs
                    )
                    feas, sup = eval_comp(info, ld)
                    if feas:
                        new_mask |= 1 << a
                        sup_by_val[a] = sup
                node_allowed[t] &= new_mask
                unary_sup_table[t].append(sup_by_val)
            if node_allowed[t] == 0:
                unsat = True
                break
        if unsat:
            results.append((0,) * n)
            continue

        def build_transition(p0: int, p1: int):
            u0, u1 = cut[p0], cut[p1]
            base_rows = list(edge_pair_mask.get((p0, p1), (FULL, FULL, FULL, FULL)))
            comp_tables = []
            for a0 in range(D):
                base_rows[a0] = (base_rows[a0] & node_allowed[p1]) if (node_allowed[p0] & (1 << a0)) else 0
            for info in pair_comps.get((p0, p1), []):
                vs = info["vs"]
                sup_by_pair: dict[tuple[int, int], tuple[int, ...]] = {}
                for a0 in iter_bits(node_allowed[p0]):
                    valid_a1 = 0
                    for a1 in iter_bits(base_rows[a0]):
                        ld = tuple(
                            (dom[v] & evidence.get(v, FULL))
                            & (rel[(u0, v)][a0] if (u0, v) in rel else FULL)
                            & (rel[(u1, v)][a1] if (u1, v) in rel else FULL)
                            for v in vs
                        )
                        feas, sup = eval_comp(info, ld)
                        if feas:
                            valid_a1 |= 1 << a1
                            sup_by_pair[(a0, a1)] = sup
                    base_rows[a0] &= valid_a1
                comp_tables.append(sup_by_pair)
            return tuple(base_rows), comp_tables

        chain_trans = []
        chain_pair_tables = []
        for t in range(k - 1):
            rows, tables = build_transition(t, t + 1)
            chain_trans.append(rows)
            chain_pair_tables.append(tables)
        wrap_rows, wrap_tables = (build_transition(k - 1, 0) if (is_ring and k >= 3) else (None, []))
        s0_choices = list(iter_bits(node_allowed[0])) if (is_ring and k >= 3) else [None]

        cut_sup = [0] * k
        pair_sup: list[set[tuple[int, int]]] = [set() for _ in range(k - 1)]
        wrap_sup: set[tuple[int, int]] = set()
        any_sat = False
        for fixed_s0 in s0_choices:
            fwd = [0] * k
            fwd[0] = (1 << fixed_s0) if fixed_s0 is not None else node_allowed[0]
            for t in range(k - 1):
                nxt = 0
                rows = chain_trans[t]
                for a0 in iter_bits(fwd[t]):
                    nxt |= rows[a0]
                fwd[t + 1] = nxt & node_allowed[t + 1]
                if fwd[t + 1] == 0:
                    break
            bwd = [0] * k
            if fixed_s0 is not None and wrap_rows is not None:
                bwd[k - 1] = sum(1 << ak for ak in iter_bits(fwd[k - 1]) if wrap_rows[ak] & (1 << fixed_s0))
            else:
                bwd[k - 1] = fwd[k - 1]
            if bwd[k - 1] == 0:
                continue
            any_sat = True
            for t in reversed(range(k - 1)):
                rows = chain_trans[t]
                bwd[t] = sum(1 << a0 for a0 in iter_bits(fwd[t]) if rows[a0] & bwd[t + 1])
            for t in range(k):
                cut_sup[t] |= fwd[t] & bwd[t]
            for t in range(k - 1):
                rows = chain_trans[t]
                for a0 in iter_bits(fwd[t] & bwd[t]):
                    for a1 in iter_bits(rows[a0] & bwd[t + 1]):
                        pair_sup[t].add((a0, a1))
            if fixed_s0 is not None and wrap_rows is not None:
                for ak in iter_bits(fwd[k - 1] & bwd[k - 1]):
                    if wrap_rows[ak] & (1 << fixed_s0):
                        wrap_sup.add((ak, fixed_s0))
        if not any_sat:
            results.append((0,) * n)
            continue
        for t in range(k):
            out[cut[t]] = cut_sup[t]
            for info, sup_by_val in zip(unary_comps[t], unary_sup_table[t]):
                for a in iter_bits(cut_sup[t]):
                    for v, m in zip(info["vs"], sup_by_val[a]):
                        out[v] |= m
        for t in range(k - 1):
            for info, sup_by_pair in zip(pair_comps.get((t, t + 1), []), chain_pair_tables[t]):
                for pair in pair_sup[t]:
                    for v, m in zip(info["vs"], sup_by_pair[pair]):
                        out[v] |= m
        if is_ring and k >= 3:
            for info, sup_by_pair in zip(pair_comps.get((k - 1, 0), []), wrap_tables):
                for pair in wrap_sup:
                    for v, m in zip(info["vs"], sup_by_pair[pair]):
                        out[v] |= m
        for vs, sup in disc_supports:
            for v, m in zip(vs, sup):
                out[v] |= m
        results.append(tuple(out))
    return results


def transfer_dp_oracle(
    n: int,
    dom: tuple[int, ...],
    edges: tuple[tuple[int, int, tuple[int, ...]], ...],
    cut: tuple[int, ...],
    evidence: dict[int, int],
    *,
    is_ring: bool = False,
) -> tuple[int, ...]:
    """Independent forward-backward transfer DP oracle over an ordered chain or ring cutset.

    Requires:
    - Every cutset edge connects consecutive selectors `(cut[t], cut[t+1])`,
      plus optionally `(cut[k-1], cut[0])` when `is_ring=True`.
    - Every residual component touches either one selector `{cut[t]}` or two
      consecutive selectors `{cut[t], cut[t+1]}` (or `{cut[k-1], cut[0]}` if ring).
    - Local residual component supports are computed by direct brute-force enumeration
      against raw edge relations (zero Junction / treewidth code).
    """
    k = len(cut)
    if k == 0:
        raise OracleCap("oracle_dp_empty_cut")
    pos_of = {v: idx for idx, v in enumerate(cut)}
    cut_set = set(cut)
    rel = build_rel_map(edges)

    # Check cutset topology strictly
    edge_pair_mask: dict[tuple[int, int], tuple[int, ...]] = {}
    for u, v, rows in edges:
        if u in cut_set and v in cut_set:
            pu, pv = pos_of[u], pos_of[v]
            if pv == pu + 1:
                edge_pair_mask[(pu, pv)] = rows
            elif pu == pv + 1:
                edge_pair_mask[(pv, pu)] = rel[(v, u)]
            elif is_ring and ((pu == k - 1 and pv == 0) or (pu == 0 and pv == k - 1)):
                edge_pair_mask[(k - 1, 0)] = rel[(cut[k - 1], cut[0])]
            else:
                raise OracleCap("oracle_dp_unsupported_cut_edge")

    # Partition residual components and assign each to a node t or transition (t, t+1) or ring wrap (k-1, 0)
    comps = _residual_components(n, cut_set, edges)
    unary_comps: list[list[dict]] = [[] for _ in range(k)]
    pair_comps: dict[tuple[int, int], list[dict]] = collections.defaultdict(list)
    disconnected_comps: list[dict] = []

    for vs in comps:
        vs_set = set(vs)
        idx_map = {v: i for i, v in enumerate(vs)}
        local_edges = [(idx_map[u], idx_map[v], rows) for u, v, rows in edges if u in vs_set and v in vs_set]
        b_positions = sorted({pos_of[u] for u in cut if any((u, v) in rel for v in vs)})
        info = {"vs": vs, "local_edges": local_edges, "b_positions": b_positions}
        if len(b_positions) == 0:
            disconnected_comps.append(info)
        elif len(b_positions) == 1:
            unary_comps[b_positions[0]].append(info)
        elif len(b_positions) == 2:
            p0, p1 = b_positions
            if p1 == p0 + 1:
                pair_comps[(p0, p1)].append(info)
            elif is_ring and p0 == 0 and p1 == k - 1:
                pair_comps[(k - 1, 0)].append(info)
            else:
                raise OracleCap("oracle_dp_nonadjacent_boundary")
        else:
            raise OracleCap("oracle_dp_wide_boundary")

    # 1. Check disconnected components first
    out = [0] * n
    disc_supports: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    for info in disconnected_comps:
        vs = info["vs"]
        ld = tuple(dom[v] & evidence.get(v, FULL) for v in vs)
        feas, sup = _enumerate_component_raw(vs, ld, info["local_edges"])
        if not feas:
            return (0,) * n
        disc_supports.append((vs, sup))

    # 2. Local unary feasibility & supports at each selector t
    # node_allowed[t]: 4-bit mask of feasible values for cut[t]
    node_allowed = [dom[cut[t]] & evidence.get(cut[t], FULL) for t in range(k)]
    unary_sup_table: list[list[dict[int, tuple[int, ...]]]] = [[] for _ in range(k)]
    for t in range(k):
        u_var = cut[t]
        for info in unary_comps[t]:
            vs = info["vs"]
            sup_by_val: dict[int, tuple[int, ...]] = {}
            new_mask = 0
            for a in iter_bits(node_allowed[t]):
                ld = []
                for v in vs:
                    m = dom[v] & evidence.get(v, FULL)
                    if (u_var, v) in rel:
                        m &= rel[(u_var, v)][a]
                    ld.append(m)
                feas, sup = _enumerate_component_raw(vs, tuple(ld), info["local_edges"])
                if feas:
                    new_mask |= 1 << a
                    sup_by_val[a] = sup
            node_allowed[t] &= new_mask
            unary_sup_table[t].append(sup_by_val)
        if node_allowed[t] == 0:
            return (0,) * n

    # 3. Transition compatibility matrices trans[(p0, p1)][a0] = 4-bit mask of allowed a1
    def build_transition(p0: int, p1: int):
        u0, u1 = cut[p0], cut[p1]
        base_rows = list(edge_pair_mask.get((p0, p1), (FULL, FULL, FULL, FULL)))
        comp_tables = []
        for a0 in range(D):
            if not (node_allowed[p0] & (1 << a0)):
                base_rows[a0] = 0
            else:
                base_rows[a0] &= node_allowed[p1]
        for info in pair_comps.get((p0, p1), []):
            vs = info["vs"]
            sup_by_pair: dict[tuple[int, int], tuple[int, ...]] = {}
            for a0 in iter_bits(node_allowed[p0]):
                valid_a1 = 0
                for a1 in iter_bits(base_rows[a0]):
                    ld = []
                    for v in vs:
                        m = dom[v] & evidence.get(v, FULL)
                        if (u0, v) in rel:
                            m &= rel[(u0, v)][a0]
                        if (u1, v) in rel:
                            m &= rel[(u1, v)][a1]
                        ld.append(m)
                    feas, sup = _enumerate_component_raw(vs, tuple(ld), info["local_edges"])
                    if feas:
                        valid_a1 |= 1 << a1
                        sup_by_pair[(a0, a1)] = sup
                base_rows[a0] &= valid_a1
            comp_tables.append(sup_by_pair)
        return tuple(base_rows), comp_tables

    chain_trans = []
    chain_pair_tables = []
    for t in range(k - 1):
        rows, tables = build_transition(t, t + 1)
        chain_trans.append(rows)
        chain_pair_tables.append(tables)

    wrap_rows = None
    wrap_tables = []
    if is_ring and k >= 3:
        wrap_rows, wrap_tables = build_transition(k - 1, 0)

    # 4. Forward-backward transfer DP
    # For a ring, condition on each value s0 of cut[0] (at most 4 passes) for exact cycle closure.
    if not is_ring or k < 3:
        s0_choices = [None]
    else:
        s0_choices = list(iter_bits(node_allowed[0]))

    cut_sup = [0] * k
    pair_sup: list[set[tuple[int, int]]] = [set() for _ in range(k - 1)]
    wrap_sup: set[tuple[int, int]] = set()
    any_sat = False

    for fixed_s0 in s0_choices:
        fwd = [0] * k
        fwd[0] = (1 << fixed_s0) if fixed_s0 is not None else node_allowed[0]
        for t in range(k - 1):
            nxt = 0
            rows = chain_trans[t]
            for a0 in iter_bits(fwd[t]):
                nxt |= rows[a0]
            fwd[t + 1] = nxt & node_allowed[t + 1]
            if fwd[t + 1] == 0:
                break

        bwd = [0] * k
        if fixed_s0 is not None and wrap_rows is not None:
            # cut[k-1] must be compatible with fixed_s0 via wrap_rows
            end_mask = 0
            for ak in iter_bits(fwd[k - 1]):
                if wrap_rows[ak] & (1 << fixed_s0):
                    end_mask |= 1 << ak
            bwd[k - 1] = end_mask
        else:
            bwd[k - 1] = fwd[k - 1]

        if bwd[k - 1] == 0:
            continue
        any_sat = True
        for t in reversed(range(k - 1)):
            rows = chain_trans[t]
            prev = 0
            for a0 in iter_bits(fwd[t]):
                if rows[a0] & bwd[t + 1]:
                    prev |= 1 << a0
            bwd[t] = prev

        for t in range(k):
            cut_sup[t] |= fwd[t] & bwd[t]
        for t in range(k - 1):
            rows = chain_trans[t]
            for a0 in iter_bits(fwd[t] & bwd[t]):
                for a1 in iter_bits(rows[a0] & bwd[t + 1]):
                    pair_sup[t].add((a0, a1))
        if fixed_s0 is not None and wrap_rows is not None:
            for ak in iter_bits(fwd[k - 1] & bwd[k - 1]):
                if wrap_rows[ak] & (1 << fixed_s0):
                    wrap_sup.add((ak, fixed_s0))

    if not any_sat:
        return (0,) * n

    # 5. Assemble exact supports for cutset, unary components, pair components, and disconnected components
    for t in range(k):
        out[cut[t]] = cut_sup[t]
        for info, sup_by_val in zip(unary_comps[t], unary_sup_table[t]):
            vs = info["vs"]
            for a in iter_bits(cut_sup[t]):
                for v, m in zip(vs, sup_by_val[a]):
                    out[v] |= m

    for t in range(k - 1):
        for info, sup_by_pair in zip(pair_comps.get((t, t + 1), []), chain_pair_tables[t]):
            vs = info["vs"]
            for pair in pair_sup[t]:
                for v, m in zip(vs, sup_by_pair[pair]):
                    out[v] |= m

    if is_ring and k >= 3:
        for info, sup_by_pair in zip(pair_comps.get((k - 1, 0), []), wrap_tables):
            vs = info["vs"]
            for pair in wrap_sup:
                for v, m in zip(vs, sup_by_pair[pair]):
                    out[v] |= m

    for vs, sup in disc_supports:
        for v, m in zip(vs, sup):
            out[v] |= m

    return tuple(out)

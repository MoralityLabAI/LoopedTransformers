"""LBF-20O: Incremental Exact Boundary Inference & Adaptive Computation Routing.

Standard-library CPU-only research implementation built on hardened LBF-20N:
- `IncrementalJunction`: persistent directed separator messages with dependency-frontier
  propagation, exact stabilization early-stop, immutable original factors for exact
  retraction & UNSAT recovery, and transactional cap rollback/invalidation.
- `IncrementalBoundaryEngine`: incremental boundary-factor inference with component-dirty
  delta tracking, optional bounded component LRU, incremental support extraction, and
  validated global witness reconstruction.
- `StagedDispatcher`: cheap graph-structural router (fixed-cutset and automatic graph-only
  cutset discovery) charging all planning, failed attempts, setup, evidence updates,
  message propagation, support extraction, and witness reconstruction separately.
- Matched controls: pinned LBF-20M (`lbf20m_components`, `lbf20m_query_cache`), hardened
  LBF-20N (`lbf20n_full`, `lbf20n_lru`), `inc_direct_msg`, `inc_boundary_cache`,
  `transfer_dp`, `direct_bag6`, `direct_bag8`, `dfs_cover`, `staged_dispatch_fixed`,
  and `staged_dispatch_auto`.

Development-only, CPU-only, single worker, 6 GiB OS memory cap, zero training.
"""
from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import itertools
import json
import math
import os
import platform
import random
import statistics
import sys
import time
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from lbf20n_boundary import (  # noqa: E402
    BAG_CAP_DEFAULT,
    BAG_CAP_WIDE,
    BOUNDARY_CAP_DEFAULT,
    DEFAULT_MEM_CAP_GIB,
    DEFAULT_WALL_CAP_S,
    DFS_NODE_CAP,
    DFS_WALL_CAP_S,
    SELECTOR_CAP_DEFAULT,
    BoundaryEngine,
    Cap,
    Case,
    Component,
    DirectEngine,
    TransferDPArm,
    _component_crossing_factors,
    _condition_hyperfactor,
    _evaluate_cut_plan,
    _greedy_cut_candidate,
    _relabel_case,
    bits,
    clear_all_caches,
    code,
    digit,
    discover_cutset,
    eliminate_minfill,
    enforce_memory_cap,
    full,
    generate_dev_stress_cohort,
    generate_scale_cohort,
    lift,
    load_retro_20m,
    original_factors,
    pos,
    process_memory_stats,
    project,
    residual_components,
    run_dfs_arm,
    run_lbf20m_arm,
    verify_factor_accounting,
)
from lbf20n_oracle import (  # noqa: E402
    D,
    FULL,
    OracleCap,
    brute_support,
    dfs_support_oracle,
    iter_bits,
    transfer_dp_oracle,
    transfer_dp_oracle_batch,
    validate_witness,
)


# ---------------------------------------------------------------------------
# Stage B: Persistent Directed-Message Incremental Junction Tree
# ---------------------------------------------------------------------------

class IncrementalJunction:
    """Exact junction tree with persistent directed separator messages and transactional caps.

    - Immutable original static factors are stored in `orig_bag[i]`.
    - Mutable dynamic factor slots and current variable evidence masks are tracked per bag.
    - Effective local table `local_tab[i]` is always recomputed from `orig_bag[i]` +
      current dynamic factors + current evidence masks (guaranteeing exact retraction
      and recovery from contradictory UNSAT states).
    - Directed message `msg[(u, v)]` depends ONLY on `local_tab[u]` and incoming
      messages `msg[(w, u)]` for `w != v`.
    - Frontier propagation stops as soon as `new_msg == old_msg`.
    - Any cap mid-update rolls back cleanly to the previous valid state (or marks the
      engine explicitly invalidated if rollback cannot be guaranteed).
    """

    def __init__(
        self,
        vs,
        static_factors: list[tuple[tuple[int, ...], int]],
        dynamic_scopes: list[tuple[int, ...]],
        cap: int,
        deadline: float | None = None,
    ):
        self.vs = tuple(sorted(vs))
        self.vset = set(self.vs)
        all_scopes = [f for f, _ in static_factors] + list(dynamic_scopes) + [(v,) for v in self.vs]
        self.scopes = tuple(sorted(set(all_scopes)))
        assert all(set(f) <= self.vset for f in self.scopes)
        if deadline is not None and time.perf_counter() > deadline:
            raise Cap("wall_cap")
        order = eliminate_minfill(self.vs, self.scopes)
        self.bags = tuple(b for _, b in order)
        self.bag_lens = tuple(len(b) for b in self.bags)
        self.owner = {v: i for i, (v, _) in enumerate(order)}
        self.maxbag = max(self.bag_lens, default=0)
        if self.maxbag > cap:
            raise Cap("bag_cap")

        self.parent: list[int | None] = []
        self.sep: list[tuple[int, ...]] = []
        self.neighbors: list[list[int]] = [[] for _ in self.bags]
        for i, (v, b) in enumerate(order):
            sep = tuple(x for x in b if x != v)
            p = min((self.owner[x] for x in sep), default=None)
            self.parent.append(p)
            self.sep.append(sep)
            if p is not None:
                assert p > i and set(sep) <= set(self.bags[p])
                self.neighbors[p].append(i)
                self.neighbors[i].append(p)

        self.home = {f: min(self.owner[v] for v in f) for f in self.scopes if f}
        for f, i in self.home.items():
            assert set(f) <= set(self.bags[i])

        # Verify running-intersection property on every variable
        for v in self.vs:
            nodes = {i for i, b in enumerate(self.bags) if v in b}
            seen = {self.owner[v]}
            q = [self.owner[v]]
            for cur in q:
                for nb in self.neighbors[cur]:
                    if nb in nodes and nb not in seen:
                        seen.add(nb)
                        q.append(nb)
            assert seen == nodes

        # Precompute edge separator geometry
        self.edge_sep: dict[tuple[int, int], tuple[int, ...]] = {}
        self.edge_proj_pos: dict[tuple[int, int], tuple[int, ...]] = {}
        self.edge_lift_pos: dict[tuple[int, int], tuple[int, ...]] = {}
        for u in range(len(self.bags)):
            bu = self.bags[u]
            for v in self.neighbors[u]:
                bv = self.bags[v]
                s = tuple(sorted(set(bu) & set(bv)))
                self.edge_sep[(u, v)] = s
                self.edge_proj_pos[(u, v)] = pos(bu, s)
                self.edge_lift_pos[(u, v)] = pos(bv, s)

        # Immutable original static tables per bag
        orig = [full(k) for k in self.bag_lens]
        self.static_zero = False
        for f, m in static_factors:
            if not m:
                self.static_zero = True
                continue
            if not f:
                continue
            bi = self.home[f]
            orig[bi] &= lift(self.bag_lens[bi], pos(self.bags[bi], f), m)
        self.orig_bag: tuple[int, ...] = tuple(orig)

        # Variable evidence home mapping
        self.var_home: dict[int, int] = {v: self.home[(v,)] for v in self.vs}
        self.var_pos: dict[int, tuple[int, ...]] = {v: pos(self.bags[self.var_home[v]], (v,)) for v in self.vs}
        self.bag_vars: list[list[int]] = [[] for _ in self.bags]
        for v in self.vs:
            self.bag_vars[self.var_home[v]].append(v)

        # Dynamic factor slots (e.g., component boundary feasibility masks)
        self.dyn_scopes: tuple[tuple[int, ...], ...] = tuple(dynamic_scopes)
        self.dyn_home: list[int | None] = [self.home[sc] if sc else None for sc in self.dyn_scopes]
        self.dyn_pos: list[tuple[int, ...] | None] = [
            pos(self.bags[self.home[sc]], sc) if sc else None for sc in self.dyn_scopes
        ]
        self.bag_dyn_slots: list[list[int]] = [[] for _ in self.bags]
        for slot_id, bi in enumerate(self.dyn_home):
            if bi is not None:
                self.bag_dyn_slots[bi].append(slot_id)

        # Mutable persistent state
        self.curr_ev: dict[int, int] = {v: FULL for v in self.vs}
        self.curr_dyn: list[int] = [full(len(sc)) if sc else 1 for sc in self.dyn_scopes]
        self.local_tab: list[int] = list(self.orig_bag)
        self.msg: dict[tuple[int, int], int] = {
            (u, v): full(len(self.edge_sep[(u, v)]))
            for u in range(len(self.bags))
            for v in self.neighbors[u]
        }
        self.lifted_msg: dict[tuple[int, int], int] = {
            (u, v): full(self.bag_lens[v])
            for u in range(len(self.bags))
            for v in self.neighbors[u]
        }
        self.calibrated: list[int] = list(self.local_tab)
        self.valid_state: bool = False
        self.invalidated_reason: str = ""
        self.sat: bool = False

    def _recompute_local_bag(self, bi: int) -> int:
        if self.static_zero:
            return 0
        tab = self.orig_bag[bi]
        if not tab:
            return 0
        k = self.bag_lens[bi]
        for v in self.bag_vars[bi]:
            m = self.curr_ev[v]
            if m != FULL:
                if not m:
                    return 0
                tab &= lift(k, self.var_pos[v], m)
                if not tab:
                    return 0
        for slot_id in self.bag_dyn_slots[bi]:
            m = self.curr_dyn[slot_id]
            sc_len = len(self.dyn_scopes[slot_id])
            if m != full(sc_len):
                if not m:
                    return 0
                tab &= lift(k, self.dyn_pos[slot_id], m)
                if not tab:
                    return 0
        return tab

    def _compute_directed_msg(self, u: int, v: int) -> int:
        tab = self.local_tab[u]
        if not tab:
            return 0
        for w in self.neighbors[u]:
            if w != v:
                tab &= self.lifted_msg[(w, u)]
                if not tab:
                    return 0
        return project(self.bag_lens[u], self.edge_proj_pos[(u, v)], tab)

    def _refresh_calibrated_bag(self, bi: int) -> int:
        tab = self.local_tab[bi]
        if not tab:
            return 0
        for w in self.neighbors[bi]:
            tab &= self.lifted_msg[(w, bi)]
            if not tab:
                return 0
        return tab

    def _zero_arity_dyn_ok(self) -> bool:
        return all(
            (self.curr_dyn[s] & 1) != 0
            for s, bi in enumerate(self.dyn_home)
            if bi is None
        )

    def initial_calibrate(
        self,
        initial_dyn: list[int] | None = None,
        initial_ev: dict[int, int] | None = None,
        deadline: float | None = None,
    ) -> dict[str, int]:
        """Perform initial exact two-pass sweep to initialize all persistent directed messages."""
        if initial_dyn is not None:
            assert len(initial_dyn) == len(self.curr_dyn)
            self.curr_dyn = list(initial_dyn)
        if initial_ev is not None:
            for v, m in initial_ev.items():
                if v in self.vset:
                    self.curr_ev[v] = m
        for bi in range(len(self.bags)):
            self.local_tab[bi] = self._recompute_local_bag(bi)

        recomputed = 0
        # Inward pass: child -> parent (order is already bottom-up because parent > i)
        for i, p in enumerate(self.parent):
            if deadline is not None and (i & 15) == 0 and time.perf_counter() > deadline:
                self.valid_state = False
                self.invalidated_reason = "wall_cap"
                raise Cap("wall_cap")
            if p is not None:
                m = self._compute_directed_msg(i, p)
                self.msg[(i, p)] = m
                self.lifted_msg[(i, p)] = lift(self.bag_lens[p], self.edge_lift_pos[(i, p)], m)
                recomputed += 1
        # Outward pass: parent -> child
        for i in reversed(range(len(self.bags))):
            p = self.parent[i]
            if p is not None:
                if deadline is not None and (i & 15) == 0 and time.perf_counter() > deadline:
                    self.valid_state = False
                    self.invalidated_reason = "wall_cap"
                    raise Cap("wall_cap")
                m = self._compute_directed_msg(p, i)
                self.msg[(p, i)] = m
                self.lifted_msg[(p, i)] = lift(self.bag_lens[i], self.edge_lift_pos[(p, i)], m)
                recomputed += 1

        for bi in range(len(self.bags)):
            self.calibrated[bi] = self._refresh_calibrated_bag(bi)

        self.valid_state = True
        self.invalidated_reason = ""
        self.sat = (not self.static_zero) and self._zero_arity_dyn_ok() and all(self.calibrated)
        return {
            "changed_factors": len(self.bags),
            "dirty_messages": recomputed,
            "recomputed_messages": recomputed,
            "max_radius": len(self.bags),
        }

    def apply_updates(
        self,
        ev_updates: dict[int, int],
        dyn_updates: dict[int, int],
        deadline: float | None = None,
        *,
        rollback_on_cap: bool = True,
    ) -> tuple[bool, set[int], dict[str, int]]:
        """Incrementally propagate evidence & dynamic-factor changes with transactional cap safety."""
        if not self.valid_state:
            raise Cap(f"invalidated:{self.invalidated_reason or 'uninitialized'}")

        # Transaction logs for O(touched) rollback on cap
        saved_ev: dict[int, int] = {}
        saved_dyn: dict[int, int] = {}
        saved_local: dict[int, int] = {}
        saved_msg: dict[tuple[int, int], int] = {}
        saved_lifted: dict[tuple[int, int], int] = {}
        saved_cal: dict[int, int] = {}
        saved_sat = self.sat

        def rollback(reason: str) -> None:
            if rollback_on_cap:
                for k, val in saved_ev.items():
                    self.curr_ev[k] = val
                for k, val in saved_dyn.items():
                    self.curr_dyn[k] = val
                for k, val in saved_local.items():
                    self.local_tab[k] = val
                for k, val in saved_msg.items():
                    self.msg[k] = val
                for k, val in saved_lifted.items():
                    self.lifted_msg[k] = val
                for k, val in saved_cal.items():
                    self.calibrated[k] = val
                self.sat = saved_sat
                self.valid_state = True
            else:
                self.valid_state = False
                self.invalidated_reason = reason

        try:
            candidate_bags: set[int] = set()
            changed_factors = 0
            zero_arity_changed = False

            for v, new_m in ev_updates.items():
                if v in self.vset and self.curr_ev[v] != new_m:
                    saved_ev[v] = self.curr_ev[v]
                    self.curr_ev[v] = new_m
                    candidate_bags.add(self.var_home[v])
                    changed_factors += 1

            for slot_id, new_m in dyn_updates.items():
                if self.curr_dyn[slot_id] != new_m:
                    saved_dyn[slot_id] = self.curr_dyn[slot_id]
                    self.curr_dyn[slot_id] = new_m
                    bi = self.dyn_home[slot_id]
                    if bi is not None:
                        candidate_bags.add(bi)
                    else:
                        zero_arity_changed = True
                    changed_factors += 1

            dirty_bags: set[int] = set()
            for bi in candidate_bags:
                new_loc = self._recompute_local_bag(bi)
                if new_loc != self.local_tab[bi]:
                    saved_local[bi] = self.local_tab[bi]
                    self.local_tab[bi] = new_loc
                    dirty_bags.add(bi)

            if not dirty_bags:
                if zero_arity_changed:
                    self.sat = (not self.static_zero) and self._zero_arity_dyn_ok() and all(self.calibrated)
                return self.sat, set(), {
                    "changed_factors": changed_factors,
                    "dirty_messages": 0,
                    "recomputed_messages": 0,
                    "max_radius": 0,
                }

            # Enqueue outgoing directed edges from dirty bags (BFS dependency frontier)
            q: collections.deque[tuple[int, int, int]] = collections.deque()
            in_q: set[tuple[int, int]] = set()
            dirty_messages = 0
            for u in sorted(dirty_bags):
                for v in self.neighbors[u]:
                    edge = (u, v)
                    if edge not in in_q:
                        in_q.add(edge)
                        q.append((u, v, 1))
                        dirty_messages += 1

            touched_bags: set[int] = set(dirty_bags)
            recomputed = 0
            max_radius = 0

            while q:
                if deadline is not None and time.perf_counter() > deadline:
                    raise Cap("wall_cap")
                u, v, dist = q.popleft()
                in_q.discard((u, v))
                new_m = self._compute_directed_msg(u, v)
                recomputed += 1
                if new_m != self.msg[(u, v)]:
                    if (u, v) not in saved_msg:
                        saved_msg[(u, v)] = self.msg[(u, v)]
                        saved_lifted[(u, v)] = self.lifted_msg[(u, v)]
                    self.msg[(u, v)] = new_m
                    self.lifted_msg[(u, v)] = lift(self.bag_lens[v], self.edge_lift_pos[(u, v)], new_m)
                    touched_bags.add(v)
                    if dist > max_radius:
                        max_radius = dist
                    for z in self.neighbors[v]:
                        if z != u:
                            nxt = (v, z)
                            if nxt not in in_q:
                                in_q.add(nxt)
                                q.append((v, z, dist + 1))
                                dirty_messages += 1

            for bi in touched_bags:
                new_cal = self._refresh_calibrated_bag(bi)
                if new_cal != self.calibrated[bi]:
                    saved_cal[bi] = self.calibrated[bi]
                    self.calibrated[bi] = new_cal

            self.sat = (not self.static_zero) and self._zero_arity_dyn_ok() and all(self.calibrated)
            return self.sat, touched_bags, {
                "changed_factors": changed_factors,
                "dirty_messages": dirty_messages,
                "recomputed_messages": recomputed,
                "max_radius": max_radius,
            }
        except Cap as exc:
            rollback(str(exc))
            raise

    def marginal(self, f: tuple[int, ...]) -> int:
        if not self.sat:
            return 0
        if not f:
            return 1
        bi = self.home[f]
        return project(self.bag_lens[bi], pos(self.bags[bi], f), self.calibrated[bi])

    def witness(self) -> dict[int, int] | None:
        if not self.sat:
            return None
        w: dict[int, int] = {}
        for i in reversed(range(len(self.bags))):
            b = self.bags[i]
            s = self.sep[i]
            m = self.calibrated[i]
            if s:
                m &= lift(self.bag_lens[i], pos(b, s), 1 << code(w[v] for v in s))
            assert m
            a = next(bits(m))
            for j, v in enumerate(b):
                z = digit(a, j)
                assert v not in w or w[v] == z
                w[v] = z
        return w

    def nominal_cache_bytes(self) -> int:
        bag_bits = sum(D ** k for k in self.bag_lens)
        msg_bits = sum(D ** len(s) for s in self.edge_sep.values())
        # Orig + local + calibrated + directed messages + lifted messages
        return (3 * bag_bits + msg_bits + sum(D ** self.bag_lens[v] for _, v in self.edge_sep)) // 8


# ---------------------------------------------------------------------------
# Stage B: Incremental Boundary-Factor Engine (With & Without Component Cache)
# ---------------------------------------------------------------------------

class IncrementalBoundaryEngine:
    """Exact incremental boundary-factor engine using `IncrementalJunction` on the selector graph."""

    def __init__(
        self,
        c: Case,
        st: collections.Counter,
        *,
        cut: tuple[int, ...] | None = None,
        bag_cap: int = BAG_CAP_DEFAULT,
        boundary_cap: int = BOUNDARY_CAP_DEFAULT,
        selector_cap: int = SELECTOR_CAP_DEFAULT,
        use_comp_cache: bool = True,
        lru_max: int = 64,
        deadline: float | None = None,
    ):
        self.c = c
        self.cut = tuple(c.cut if cut is None else cut)
        self.cut_set = set(self.cut)
        self.st = st
        self.use_comp_cache = use_comp_cache
        rel = c.rel()
        effective_lru = lru_max if use_comp_cache else 0
        self.units = [
            Component(c, vs, self.cut, rel, bag_cap, boundary_cap, effective_lru, st, deadline=deadline)
            for vs in residual_components(c, self.cut)
        ]
        self.accounting = verify_factor_accounting(c, self.cut_set, self.units)
        self.cut_factors = original_factors(c, self.cut)
        try:
            self.sel_tree = IncrementalJunction(
                self.cut,
                self.cut_factors,
                [u.boundary for u in self.units],
                selector_cap,
                deadline=deadline,
            )
        except Cap as exc:
            if str(exc) == "bag_cap":
                raise Cap("selector_cap") from exc
            raise

        # Map each variable to its owner (cutset vs component index)
        self.var_to_comp: dict[int, int] = {}
        for j, u in enumerate(self.units):
            for v in u.vs:
                self.var_to_comp[v] = j

        # Map selector bag -> components whose boundary is homed at that bag
        self.bag_to_comps: list[list[int]] = [[] for _ in self.sel_tree.bags]
        for j, u in enumerate(self.units):
            if u.boundary:
                self.bag_to_comps[self.sel_tree.home[u.boundary]].append(j)

        # Persistent per-component query state
        self.prev_ev: dict[int, int] = {}
        self.curr_comp_mask: list[int] = []
        self.curr_comp_data: list[dict] = []
        for u in self.units:
            mask, data = u.query({}, deadline=deadline)
            self.curr_comp_mask.append(mask)
            self.curr_comp_data.append(data)

        init_m = self.sel_tree.initial_calibrate(initial_dyn=self.curr_comp_mask, initial_ev={}, deadline=deadline)
        st["init_messages"] += init_m["recomputed_messages"]
        st["messages"] += init_m["recomputed_messages"]

        # Persistent cached supports for O(touched) incremental support extraction
        self.curr_out: list[int] = [0] * c.n
        self.curr_allowed: list[int] = [0] * len(self.units)
        self._rebuild_all_supports()

    def _rebuild_all_supports(self) -> None:
        if not self.sel_tree.sat:
            self.curr_out = [0] * self.c.n
            self.curr_allowed = [0] * len(self.units)
            return
        out = [0] * self.c.n
        for v in self.sel_tree.vs:
            out[v] = self.sel_tree.marginal((v,))
        for j, u in enumerate(self.units):
            allowed = self.sel_tree.marginal(u.boundary)
            self.curr_allowed[j] = allowed
            data = self.curr_comp_data[j]
            for a in bits(allowed):
                for v, m in zip(u.vs, data[a][1]):
                    out[v] |= m
        self.curr_out = out

    def query_step(
        self,
        evidence: dict[int, int],
        *,
        witness: bool = False,
        deadline: float | None = None,
        rollback_on_cap: bool = True,
    ) -> tuple[tuple[int, ...], tuple[int, ...] | None, dict]:
        """Process one evidence state in a stream and return (support, witness, detailed_step_metrics)."""
        t_ev0 = time.perf_counter()
        # Normalize evidence masks to FULL for omitted vars; compute exact delta from prev_ev
        changed_vars: set[int] = set()
        for v, m in evidence.items():
            if self.prev_ev.get(v, FULL) != m:
                changed_vars.add(v)
        for v in self.prev_ev:
            if v not in evidence and self.prev_ev[v] != FULL:
                changed_vars.add(v)

        cut_ev_updates: dict[int, int] = {}
        dirty_comps: set[int] = set()
        if self.use_comp_cache:
            for v in changed_vars:
                if v in self.cut_set:
                    cut_ev_updates[v] = evidence.get(v, FULL)
                else:
                    dirty_comps.add(self.var_to_comp[v])
        else:
            # No component-level delta cache: re-evaluate all components touched by current evidence or changed
            for v in changed_vars:
                if v in self.cut_set:
                    cut_ev_updates[v] = evidence.get(v, FULL)
            dirty_comps = set(range(len(self.units)))

        dyn_updates: dict[int, int] = {}
        new_comp_results: dict[int, tuple[int, dict]] = {}
        for j in sorted(dirty_comps):
            mask, data = self.units[j].query(evidence, deadline=deadline)
            new_comp_results[j] = (mask, data)
            if mask != self.curr_comp_mask[j]:
                dyn_updates[j] = mask
        t_ev1 = time.perf_counter()

        # Propagate incrementally through selector tree (transactional on cap!)
        prev_sat = self.sel_tree.sat
        sat, touched_bags, prop_metrics = self.sel_tree.apply_updates(
            cut_ev_updates, dyn_updates, deadline=deadline, rollback_on_cap=rollback_on_cap
        )
        t_prop1 = time.perf_counter()

        # Commit component state only after selector update succeeded
        self.prev_ev = {v: m for v, m in evidence.items() if m != FULL}
        for j, (mask, data) in new_comp_results.items():
            self.curr_comp_mask[j] = mask
            self.curr_comp_data[j] = data

        # Incremental support extraction
        if not sat:
            self.curr_out = [0] * self.c.n
            self.curr_allowed = [0] * len(self.units)
        elif not prev_sat:
            # Transitioned from UNSAT -> SAT: rebuild all supports cleanly
            self._rebuild_all_supports()
        else:
            # Update only cutset vars homed at touched bags and components whose boundary bag or data changed
            for bi in touched_bags:
                for v in self.sel_tree.bag_vars[bi]:
                    self.curr_out[v] = self.sel_tree.marginal((v,))
            refresh_comps = set(dirty_comps)
            for bi in touched_bags:
                refresh_comps.update(self.bag_to_comps[bi])
            for j in refresh_comps:
                u = self.units[j]
                allowed = self.sel_tree.marginal(u.boundary)
                self.curr_allowed[j] = allowed
                for v in u.vs:
                    self.curr_out[v] = 0
                data = self.curr_comp_data[j]
                for a in bits(allowed):
                    for v, m in zip(u.vs, data[a][1]):
                        self.curr_out[v] |= m
        ans = tuple(self.curr_out)
        t_sup1 = time.perf_counter()

        w_tup = None
        if witness and sat:
            w = self.sel_tree.witness()
            assert w is not None
            for j, u in enumerate(self.units):
                a = code(w[i] for i in u.boundary)
                w.update(u.tree.witness(self.curr_comp_data[j][a][0]))
            w_tup = tuple(w[i] for i in range(self.c.n))
            assert validate_witness(self.c.n, self.c.dom, self.c.edges, evidence, w_tup, self.c.extra_factors)
        t_wit1 = time.perf_counter()

        self.st["changed_factors"] += prop_metrics["changed_factors"]
        self.st["dirty_messages"] += prop_metrics["dirty_messages"]
        self.st["recomputed_messages"] += prop_metrics["recomputed_messages"]
        self.st["messages"] += prop_metrics["recomputed_messages"]

        step_metrics = {
            **prop_metrics,
            "evidence_update_s": t_ev1 - t_ev0,
            "propagation_s": t_prop1 - t_ev1,
            "support_extract_s": t_sup1 - t_prop1,
            "witness_s": t_wit1 - t_sup1,
        }
        return ans, w_tup, step_metrics

    def cache_bytes(self) -> int:
        comp_bits = sum(sum(u.storage()) for u in self.units)
        return comp_bits // 8 + self.sel_tree.nominal_cache_bytes()

    def storage_breakdown(self) -> dict[str, int]:
        pairs = [u.storage() for u in self.units]
        base_b = sum(x for x, _ in pairs)
        memo_b = sum(y for _, y in pairs)
        sel_b = sum(D ** k for k in self.sel_tree.bag_lens)
        return {
            "base_bag_bits": base_b,
            "query_bag_bits": memo_b,
            "selector_bag_bits": sel_b,
            "cache_bytes": self.cache_bytes(),
        }


# ---------------------------------------------------------------------------
# Independent Brute-Block Chain Oracle Supporting Crossing Hyperfactors
# ---------------------------------------------------------------------------

def chain_hyper_oracle(c: Case, qs: list[dict[int, int]]) -> list[tuple[int, ...]]:
    """Independent forward-backward transfer DP oracle supporting crossing hyperfactors on chains."""
    cut = c.cut
    k = len(cut)
    pos_of = {v: idx for idx, v in enumerate(cut)}
    cut_set = set(cut)
    rel = c.rel()
    comps = residual_components(c, cut)

    # Check cutset internal edges (must be adjacent)
    cut_pair_mask: dict[tuple[int, int], tuple[int, ...]] = {}
    for u, v, rows in c.edges:
        if u in cut_set and v in cut_set:
            pu, pv = pos_of[u], pos_of[v]
            if pv == pu + 1:
                cut_pair_mask[(pu, pv)] = rows
            elif pu == pv + 1:
                cut_pair_mask[(pv, pu)] = rel[(v, u)]
            else:
                raise OracleCap("hyper_oracle_nonadjacent_cut")
    for sc, _ in c.extra_factors:
        if set(sc) <= cut_set:
            raise OracleCap("hyper_oracle_cut_extra")

    unary_comps: list[list[dict]] = [[] for _ in range(k)]
    pair_comps: dict[tuple[int, int], list[dict]] = collections.defaultdict(list)
    for vs in comps:
        vs_set = set(vs)
        idx_map = {v: i for i, v in enumerate(vs)}
        local_edges = [(idx_map[u], idx_map[v], rows) for u, v, rows in c.edges if u in vs_set and v in vs_set]
        local_extras = [
            (tuple(idx_map[v] for v in sc), m)
            for sc, m in c.extra_factors
            if set(sc) <= vs_set
        ]
        crossing = _component_crossing_factors(c, vs, cut_set)
        bnd_vars = {i for i in cut_set if any((i, j) in rel for j in vs)}
        for _, _, _, cut_pos, _, _ in crossing:
            for _, u in cut_pos:
                bnd_vars.add(u)
        b_pos = sorted(pos_of[u] for u in bnd_vars)
        info = {
            "vs": vs,
            "idx_map": idx_map,
            "local_edges": local_edges,
            "local_extras": local_extras,
            "crossing": crossing,
        }
        if len(b_pos) == 1:
            unary_comps[b_pos[0]].append(info)
        elif len(b_pos) == 2 and b_pos[1] == b_pos[0] + 1:
            pair_comps[(b_pos[0], b_pos[1])].append(info)
        else:
            raise OracleCap("hyper_oracle_unsupported_boundary")

    def eval_block_brute(info: dict, assigned: dict[int, int], ev: dict[int, int]) -> tuple[bool, tuple[int, ...]]:
        vs = info["vs"]
        ld = []
        for v in vs:
            m = c.dom[v] & ev.get(v, FULL)
            for u, val in assigned.items():
                if (u, v) in rel:
                    m &= rel[(u, v)][val]
            if not m:
                return False, (0,) * len(vs)
            ld.append(m)
        cond_extras = list(info["local_extras"])
        for _, _, mask, cut_pos, res_pos, res_scope in info["crossing"]:
            cm = _condition_hyperfactor(mask, cut_pos, res_pos, assigned)
            if not cm:
                return False, (0,) * len(vs)
            cond_extras.append((tuple(info["idx_map"][v] for v in res_scope), cm))
        sup = [0] * len(vs)
        feas = False
        for w in itertools.product(*(tuple(iter_bits(m)) for m in ld)):
            ok = True
            for i, j, rows in info["local_edges"]:
                if not (rows[w[i]] & (1 << w[j])):
                    ok = False
                    break
            if ok and cond_extras:
                for sc_i, mask in cond_extras:
                    if not (mask & (1 << code(w[i] for i in sc_i))):
                        ok = False
                        break
            if ok:
                feas = True
                for i, val in enumerate(w):
                    sup[i] |= 1 << val
        return feas, tuple(sup)

    answers = []
    for q in qs:
        node_ok = [c.dom[cut[t]] & q.get(cut[t], FULL) for t in range(k)]
        u_sups: list[list[dict[int, tuple[int, ...]]]] = [[] for _ in range(k)]
        unsat = False
        for t in range(k):
            for info in unary_comps[t]:
                tb = {}
                nm = 0
                for a in iter_bits(node_ok[t]):
                    feas, sup = eval_block_brute(info, {cut[t]: a}, q)
                    if feas:
                        nm |= 1 << a
                        tb[a] = sup
                node_ok[t] &= nm
                u_sups[t].append(tb)
            if not node_ok[t]:
                unsat = True
                break
        if unsat:
            answers.append((0,) * c.n)
            continue

        trans = []
        p_sups = []
        for t in range(k - 1):
            rows = list(cut_pair_mask.get((t, t + 1), (FULL, FULL, FULL, FULL)))
            for a0 in range(D):
                rows[a0] = (rows[a0] & node_ok[t + 1]) if (node_ok[t] & (1 << a0)) else 0
            tsups = []
            for info in pair_comps.get((t, t + 1), []):
                tb = {}
                for a0 in iter_bits(node_ok[t]):
                    ok1 = 0
                    for a1 in iter_bits(rows[a0]):
                        feas, sup = eval_block_brute(info, {cut[t]: a0, cut[t + 1]: a1}, q)
                        if feas:
                            ok1 |= 1 << a1
                            tb[(a0, a1)] = sup
                    rows[a0] &= ok1
                tsups.append(tb)
            trans.append(tuple(rows))
            p_sups.append(tsups)

        fwd = [0] * k
        fwd[0] = node_ok[0]
        for t in range(k - 1):
            nxt = 0
            for a0 in iter_bits(fwd[t]):
                nxt |= trans[t][a0]
            fwd[t + 1] = nxt & node_ok[t + 1]
        if not fwd[k - 1]:
            answers.append((0,) * c.n)
            continue
        bwd = [0] * k
        bwd[k - 1] = fwd[k - 1]
        for t in reversed(range(k - 1)):
            prv = 0
            for a0 in iter_bits(fwd[t]):
                if trans[t][a0] & bwd[t + 1]:
                    prv |= 1 << a0
            bwd[t] = prv
        out = [0] * c.n
        for t in range(k):
            cs = fwd[t] & bwd[t]
            out[cut[t]] = cs
            for info, tb in zip(unary_comps[t], u_sups[t]):
                for a in iter_bits(cs):
                    for v, m in zip(info["vs"], tb[a]):
                        out[v] |= m
        for t in range(k - 1):
            for info, tb in zip(pair_comps.get((t, t + 1), []), p_sups[t]):
                for a0 in iter_bits(fwd[t] & bwd[t]):
                    for a1 in iter_bits(trans[t][a0] & bwd[t + 1]):
                        for v, m in zip(info["vs"], tb[(a0, a1)]):
                            out[v] |= m
        answers.append(tuple(out))
    return answers


# ---------------------------------------------------------------------------
# Stage C: Unified Stream Executor & Cheap Staged Dispatcher
# ---------------------------------------------------------------------------

def _estimate_full_width(c: Case) -> int:
    fs = [f for f, _ in original_factors(c, range(c.n))]
    order = eliminate_minfill(range(c.n), fs)
    return max((len(b) for _, b in order), default=0)


def _all_singleton_masks(qs: list[dict[int, int]]) -> bool:
    return all(m.bit_count() == 1 for q in qs for m in q.values())


def execute_stream_arm(
    c: Case,
    qs: list[dict[int, int]],
    arm: str,
    *,
    cut_override: tuple[int, ...] | None = None,
    wall_cap_s: float = DEFAULT_WALL_CAP_S,
    verify_witness_count: int = 8,
) -> dict:
    """Execute one arm over a query stream `qs`, charging all cost components separately."""
    clear_all_caches()
    c_eff = c if cut_override is None else Case(c.root, c.n, c.dom, c.edges, cut_override, c.family, c.topology, c.extra_factors)
    deadline = time.perf_counter() + wall_cap_s
    t_arm0 = time.perf_counter()

    # Select witness-check sample indices (always include first, last, and up to verify_witness_count spread indices)
    L = len(qs)
    if L <= verify_witness_count:
        wit_indices = set(range(L))
    else:
        step = max(1, L // verify_witness_count)
        wit_indices = {0, L - 1} | set(range(0, L, step))

    # 1. Pinned 20M arms
    if arm in ("lbf20m_components", "lbf20m_query_cache"):
        mode = "mdd_components" if arm == "lbf20m_components" else "mdd_query_cache"
        res = run_lbf20m_arm(c_eff, qs, mode, deadline)
        tot = res["setup_s"] + res["query_s"]
        st = res.get("stats", {})
        return {
            "status": res["status"],
            "reason": res["reason"],
            "routed_arm": arm,
            "plan_s": 0.0,
            "failed_attempt_s": 0.0,
            "setup_s": res["setup_s"],
            "ttfa_s": res["setup_s"] + (res["query_s"] / max(1, L)),
            "evidence_update_s": 0.0,
            "propagation_s": res["query_s"],
            "support_extract_s": 0.0,
            "witness_s": 0.0,
            "query_s": res["query_s"],
            "total_s": tot,
            "amortized_query_ms": (1000.0 * res["query_s"] / L) if (L and res["status"] == "exact") else 0.0,
            "changed_factors": 0,
            "dirty_messages": st.get("messages", 0),
            "recomputed_messages": st.get("messages", 0),
            "mean_radius": 0.0,
            "max_radius": 0,
            "cache_bytes": (res.get("storage", {}).get("total_nominal_bits", 0)) // 8,
            "answers": res["answers"],
        }

    # 2. Bounded DFS-cover arm
    if arm == "dfs_cover":
        res = run_dfs_arm(c_eff, qs, node_cap=DFS_NODE_CAP, wall_cap_s=min(wall_cap_s, DFS_WALL_CAP_S))
        return {
            "status": res["status"],
            "reason": res["reason"],
            "routed_arm": arm,
            "plan_s": 0.0,
            "failed_attempt_s": 0.0,
            "setup_s": 0.0,
            "ttfa_s": (res["query_s"] / max(1, L)),
            "evidence_update_s": 0.0,
            "propagation_s": res["query_s"],
            "support_extract_s": 0.0,
            "witness_s": 0.0,
            "query_s": res["query_s"],
            "total_s": res["query_s"],
            "amortized_query_ms": (1000.0 * res["query_s"] / L) if (L and res["status"] == "exact") else 0.0,
            "changed_factors": 0,
            "dirty_messages": 0,
            "recomputed_messages": 0,
            "mean_radius": 0.0,
            "max_radius": 0,
            "cache_bytes": 0,
            "answers": res["answers"],
        }

    # 3. Incremental directed-message arms (`inc_direct_msg`, `inc_boundary_cache`)
    if arm in ("inc_direct_msg", "inc_boundary_cache"):
        use_cache = arm == "inc_boundary_cache"
        st = collections.Counter()
        t0 = time.perf_counter()
        try:
            eng = IncrementalBoundaryEngine(c_eff, st, use_comp_cache=use_cache, lru_max=64, deadline=deadline)
        except Cap as exc:
            return {
                "status": "cap", "reason": str(exc), "routed_arm": arm,
                "plan_s": 0.0, "failed_attempt_s": 0.0, "setup_s": time.perf_counter() - t0,
                "ttfa_s": 0.0, "evidence_update_s": 0.0, "propagation_s": 0.0, "support_extract_s": 0.0,
                "witness_s": 0.0, "query_s": 0.0, "total_s": time.perf_counter() - t0, "amortized_query_ms": 0.0,
                "changed_factors": 0, "dirty_messages": 0, "recomputed_messages": 0,
                "mean_radius": 0.0, "max_radius": 0, "cache_bytes": 0, "answers": [],
            }
        setup_s = time.perf_counter() - t0
        answers = []
        ev_s = prop_s = sup_s = wit_s = 0.0
        ttfa_s = 0.0
        radii = []
        t_q0 = time.perf_counter()
        try:
            for qi, q in enumerate(qs):
                ans, w, sm = eng.query_step(q, witness=(qi in wit_indices), deadline=deadline)
                if qi == 0:
                    ttfa_s = time.perf_counter() - t0
                answers.append(ans)
                ev_s += sm["evidence_update_s"]
                prop_s += sm["propagation_s"]
                sup_s += sm["support_extract_s"]
                wit_s += sm["witness_s"]
                radii.append(sm["max_radius"])
        except Cap as exc:
            return {
                "status": "cap", "reason": str(exc), "routed_arm": arm,
                "plan_s": 0.0, "failed_attempt_s": 0.0, "setup_s": setup_s,
                "ttfa_s": ttfa_s, "evidence_update_s": ev_s, "propagation_s": prop_s, "support_extract_s": sup_s,
                "witness_s": wit_s, "query_s": time.perf_counter() - t_q0, "total_s": time.perf_counter() - t0,
                "amortized_query_ms": 0.0, "changed_factors": st["changed_factors"],
                "dirty_messages": st["dirty_messages"], "recomputed_messages": st["recomputed_messages"],
                "mean_radius": round(statistics.mean(radii), 3) if radii else 0.0,
                "max_radius": max(radii, default=0), "cache_bytes": eng.cache_bytes(), "answers": [],
            }
        query_s = time.perf_counter() - t_q0
        # Note: query_s includes witness checks on sampled indices; subtract wit_s for pure query timing and report both
        pure_query_s = max(0.0, query_s - wit_s)
        return {
            "status": "exact", "reason": "", "routed_arm": arm,
            "plan_s": 0.0, "failed_attempt_s": 0.0, "setup_s": setup_s,
            "ttfa_s": ttfa_s, "evidence_update_s": ev_s, "propagation_s": prop_s,
            "support_extract_s": sup_s, "witness_s": wit_s, "query_s": pure_query_s,
            "total_s": setup_s + query_s,
            "amortized_query_ms": 1000.0 * pure_query_s / max(1, L),
            "changed_factors": st["changed_factors"],
            "dirty_messages": st["dirty_messages"],
            "recomputed_messages": st["recomputed_messages"],
            "mean_radius": round(statistics.mean(radii), 3) if radii else 0.0,
            "max_radius": max(radii, default=0),
            "cache_bytes": eng.cache_bytes(),
            "answers": answers,
        }

    # 4. Non-incremental exact arms (`lbf20n_full`, `lbf20n_lru`, `direct_bag6`, `direct_bag8`, `transfer_dp`)
    st = collections.Counter()
    t0 = time.perf_counter()
    try:
        if arm == "lbf20n_full":
            eng = BoundaryEngine(c_eff, st, lru_max=0, deadline=deadline)
        elif arm == "lbf20n_lru":
            eng = BoundaryEngine(c_eff, st, lru_max=64, deadline=deadline)
        elif arm == "direct_bag6":
            eng = DirectEngine(c_eff, st, BAG_CAP_DEFAULT, deadline=deadline)
        elif arm == "direct_bag8":
            eng = DirectEngine(c_eff, st, BAG_CAP_WIDE, deadline=deadline)
        elif arm == "transfer_dp":
            eng = TransferDPArm(c_eff, st, BAG_CAP_DEFAULT, deadline=deadline)
        else:
            raise ValueError(f"Unknown arm {arm}")
    except Cap as exc:
        return {
            "status": "cap", "reason": str(exc), "routed_arm": arm,
            "plan_s": 0.0, "failed_attempt_s": 0.0, "setup_s": time.perf_counter() - t0,
            "ttfa_s": 0.0, "evidence_update_s": 0.0, "propagation_s": 0.0, "support_extract_s": 0.0,
            "witness_s": 0.0, "query_s": 0.0, "total_s": time.perf_counter() - t0, "amortized_query_ms": 0.0,
            "changed_factors": 0, "dirty_messages": 0, "recomputed_messages": 0,
            "mean_radius": 0.0, "max_radius": 0, "cache_bytes": 0, "answers": [],
        }
    setup_s = time.perf_counter() - t0
    setup_msgs = st["messages"]
    answers = []
    ttfa_s = 0.0
    wit_s = 0.0
    t_q0 = time.perf_counter()
    try:
        for qi, q in enumerate(qs):
            ans, _ = eng.answer(q, witness=False, deadline=deadline)
            if qi == 0:
                ttfa_s = time.perf_counter() - t0
            answers.append(ans)
            if qi in wit_indices:
                tw0 = time.perf_counter()
                g2, w2 = eng.answer(q, witness=True, deadline=deadline)
                wit_s += time.perf_counter() - tw0
                assert g2 == ans
                assert (w2 is not None) == bool(any(ans))
                if w2 is not None:
                    assert validate_witness(c_eff.n, c_eff.dom, c_eff.edges, q, w2, c_eff.extra_factors)
    except Cap as exc:
        return {
            "status": "cap", "reason": str(exc), "routed_arm": arm,
            "plan_s": 0.0, "failed_attempt_s": 0.0, "setup_s": setup_s,
            "ttfa_s": ttfa_s, "evidence_update_s": 0.0, "propagation_s": time.perf_counter() - t_q0,
            "support_extract_s": 0.0, "witness_s": wit_s, "query_s": time.perf_counter() - t_q0,
            "total_s": time.perf_counter() - t0, "amortized_query_ms": 0.0,
            "changed_factors": 0, "dirty_messages": st["messages"] - setup_msgs,
            "recomputed_messages": st["messages"] - setup_msgs,
            "mean_radius": 0.0, "max_radius": 0, "cache_bytes": eng.storage_breakdown()["total_nominal_bits"] // 8,
            "answers": [],
        }
    query_total_s = time.perf_counter() - t_q0
    pure_query_s = max(0.0, query_total_s - wit_s)
    query_msgs = st["messages"] - setup_msgs
    return {
        "status": "exact", "reason": "", "routed_arm": arm,
        "plan_s": 0.0, "failed_attempt_s": 0.0, "setup_s": setup_s,
        "ttfa_s": ttfa_s, "evidence_update_s": 0.0, "propagation_s": pure_query_s,
        "support_extract_s": 0.0, "witness_s": wit_s, "query_s": pure_query_s,
        "total_s": setup_s + query_total_s,
        "amortized_query_ms": 1000.0 * pure_query_s / max(1, L),
        "changed_factors": 0,
        "dirty_messages": query_msgs,
        "recomputed_messages": query_msgs,
        "mean_radius": 0.0,
        "max_radius": 0,
        "cache_bytes": eng.storage_breakdown()["total_nominal_bits"] // 8,
        "answers": answers,
    }


def run_staged_dispatcher(
    c: Case,
    qs: list[dict[int, int]],
    *,
    auto_cutset: bool,
    wall_cap_s: float = DEFAULT_WALL_CAP_S,
) -> dict:
    """Cheap structural staged dispatcher (fixed-cutset or automatic graph-only cutset discovery).

    Uses ONLY public graph structure, boundary size, raw branch product, estimated diagram
    growth, and query horizon L. Charges ALL planning and failed attempts explicitly.
    """
    t_plan0 = time.perf_counter()
    L = len(qs)
    singleton_ok = _all_singleton_masks(qs)
    chosen_cut = c.cut
    failed_attempt_s = 0.0
    plan_stage = "supplied_cut"

    if auto_cutset:
        rel = c.rel()
        # Stage 0: Cheap direct width check (no cutset needed if width <= 6 and short horizon or tiny graph)
        full_w = _estimate_full_width(c)
        if full_w <= BAG_CAP_DEFAULT and (L <= 8 or c.n <= 14):
            plan_s = time.perf_counter() - t_plan0
            res = execute_stream_arm(c, qs, "direct_bag6", wall_cap_s=wall_cap_s)
            res["plan_s"] = plan_s
            res["total_s"] += plan_s
            res["ttfa_s"] += plan_s
            res["routed_arm"] = "staged->direct_bag6(stage0)"
            return res

        # Stage 1: Cheap staged cutset discovery (degree first -> escalate only on failure!)
        chosen_cut = None
        for strat in ("degree", "minfill", "profile_greedy"):
            cand = _greedy_cut_candidate(c, strat, BAG_CAP_DEFAULT, BOUNDARY_CAP_DEFAULT, SELECTOR_CAP_DEFAULT)
            if cand is not None:
                chosen_cut = cand
                plan_stage = f"auto_{strat}"
                break

        if chosen_cut is None:
            # Stage 3 fallback: wider direct_bag8 if width <= 8, else abstain cleanly
            plan_s = time.perf_counter() - t_plan0
            if full_w <= BAG_CAP_WIDE:
                res = execute_stream_arm(c, qs, "direct_bag8", wall_cap_s=wall_cap_s)
                res["plan_s"] = plan_s
                res["total_s"] += plan_s
                res["ttfa_s"] += plan_s
                res["routed_arm"] = "staged->direct_bag8(fallback)"
                return res
            return {
                "status": "cap", "reason": "staged_auto_cap", "routed_arm": "staged->abstain",
                "plan_s": plan_s, "failed_attempt_s": 0.0, "setup_s": 0.0, "ttfa_s": 0.0,
                "evidence_update_s": 0.0, "propagation_s": 0.0, "support_extract_s": 0.0,
                "witness_s": 0.0, "query_s": 0.0, "total_s": plan_s, "amortized_query_ms": 0.0,
                "changed_factors": 0, "dirty_messages": 0, "recomputed_messages": 0,
                "mean_radius": 0.0, "max_radius": 0, "cache_bytes": 0, "answers": [],
            }

    # Stage 2: Public structural engine selection over feasible candidates
    raw_prod = math.prod(c.dom[v].bit_count() for v in chosen_cut) if chosen_cut else 1
    candidates: list[str] = []
    if (not c.extra_factors) and chosen_cut and len(chosen_cut) <= 8 and raw_prod <= 4096 and singleton_ok and L <= 16:
        candidates.append("lbf20m_query_cache")
    if L >= 8:
        candidates.append("inc_boundary_cache")
        candidates.append("lbf20n_lru")
    else:
        candidates.append("lbf20n_full")
        candidates.append("inc_boundary_cache")
    candidates.extend(["direct_bag6", "direct_bag8"])
    # Deduplicate preserving order
    ordered_cands = list(dict.fromkeys(candidates))
    plan_s = time.perf_counter() - t_plan0

    last_res = None
    for cand_arm in ordered_cands:
        res = execute_stream_arm(c, qs, cand_arm, cut_override=chosen_cut, wall_cap_s=wall_cap_s)
        if res["status"] == "exact":
            res["plan_s"] = plan_s
            res["failed_attempt_s"] = failed_attempt_s
            res["total_s"] += plan_s + failed_attempt_s
            res["ttfa_s"] += plan_s + failed_attempt_s
            res["routed_arm"] = f"staged({plan_stage})->{cand_arm}"
            return res
        failed_attempt_s += res["total_s"]
        last_res = res

    assert last_res is not None
    last_res["plan_s"] = plan_s
    last_res["failed_attempt_s"] = failed_attempt_s
    last_res["total_s"] = plan_s + failed_attempt_s
    last_res["routed_arm"] = f"staged({plan_stage})->cap"
    return last_res


# ---------------------------------------------------------------------------
# Stage D: Fresh Graph Families (16-128 Selectors) & Rich Query Streams (1..1024)
# ---------------------------------------------------------------------------

def make_chain6_case(root: str, family: str, k: int, overlap2: bool, seed: int) -> Case:
    rng = random.Random(seed)
    blocks = (k - 1) if overlap2 else k
    n = k + 6 * blocks
    es = [(i, i + 1, (15, 15, 15, 7)) for i in range(k - 1)]
    for b in range(blocks):
        vs = range(k + 6 * b, k + 6 * (b + 1))
        es.extend((u, v, (15, 15, 15, 7)) for u, v in itertools.combinations(vs, 2))
        es.extend((b, v, (7, 7, 14, 14)) for v in vs)
        if overlap2:
            es.extend((b + 1, v, (11, 11, 13, 13)) for v in vs)
    return _relabel_case(root, family, n, (FULL,) * n, es, tuple(range(k)), rng, topology="chain")


def make_chain6_shock_case(root: str, family: str, k: int, seed: int) -> Case:
    """Chain with tight bijective-ish selector coupling so cutset changes propagate multi-hop waves."""
    rng = random.Random(seed)
    blocks = k - 1
    n = k + 6 * blocks
    # Tighter selector chain relation (perm/2-band) so evidence on cut[0] flips separator support across hops
    es = [(i, i + 1, (3, 6, 12, 9)) for i in range(k - 1)]
    for b in range(blocks):
        vs = range(k + 6 * b, k + 6 * (b + 1))
        es.extend((u, v, (15, 15, 15, 7)) for u, v in itertools.combinations(vs, 2))
        es.extend((b, v, (7, 14, 13, 11)) for v in vs)
        es.extend((b + 1, v, (11, 7, 14, 13)) for v in vs)
    return _relabel_case(root, family, n, (FULL,) * n, es, tuple(range(k)), rng, topology="chain")


def make_ring4_case(root: str, family: str, k: int, seed: int) -> Case:
    rng = random.Random(seed)
    n = k + 4 * k
    es = [(i, (i + 1) % k, (14, 13, 11, 7)) for i in range(k)]
    for b in range(k):
        vs = range(k + 4 * b, k + 4 * (b + 1))
        es.extend((u, v, (15, 15, 15, 7)) for u, v in itertools.combinations(vs, 2))
        es.extend((b, v, (7, 14, 11, 13)) for v in vs)
        es.extend(((b + 1) % k, v, (11, 7, 13, 14)) for v in vs)
    return _relabel_case(root, family, n, (FULL,) * n, es, tuple(range(k)), rng, topology="ring")


def make_mixed_hyper_case(root: str, family: str, k: int, seed: int) -> Case:
    """Chain of 4-var residual blocks with crossing ternary hyperfactors `(s_b, v0, v1)` + binary edges."""
    rng = random.Random(seed)
    blocks = k - 1
    n = k + 4 * blocks
    es = [(i, i + 1, (15, 15, 13, 11)) for i in range(k - 1)]
    extras = []
    # Crossing ternary mask: (a_s, a_v0, a_v1) valid unless all three equal 3 or (a_s==0 and a_v0!=a_v1)
    tern_mask = 0
    for a0 in range(D):
        for a1 in range(D):
            for a2 in range(D):
                if (a0 == 3 and a1 == 3 and a2 == 3) or (a0 == 0 and a1 != a2):
                    continue
                tern_mask |= 1 << (a0 | (a1 << 2) | (a2 << 4))
    for b in range(blocks):
        vs = list(range(k + 4 * b, k + 4 * (b + 1)))
        es.extend((u, v, (15, 15, 15, 7)) for u, v in itertools.combinations(vs, 2))
        es.extend((b, v, (7, 14, 13, 11)) for v in vs[2:])
        es.extend((b + 1, v, (11, 13, 14, 7)) for v in vs[1:])
        extras.append(((b, vs[0], vs[1]), tern_mask))
    # Relabel vertices cleanly (preserving extra_factors!)
    perm = rng.sample(range(n), n)
    new_edges = []
    for u, v, rows in es:
        x, y = perm[u], perm[v]
        rr = rows
        if x > y:
            x, y = y, x
            rr = tuple(sum(1 << a for a in range(D) if rows[a] & (1 << b)) for b in range(D))
        new_edges.append((x, y, rr))
    new_extras = tuple((tuple(perm[v] for v in sc), m) for sc, m in extras)
    return Case(root, n, (FULL,) * n, tuple(sorted(new_edges)), tuple(perm[i] for i in range(k)), family, topology="chain", extra_factors=new_extras)


def make_high_width_distractor_case(root: str, family: str, k: int, seed: int) -> Case:
    """Chain with an embedded K7 distractor clique at the head (caps bag-6; solvable by direct8 or auto)."""
    rng = random.Random(seed)
    n = k + 3 * (k - 1)
    es = [(i, i + 1, (15, 15, 15, 7)) for i in range(k - 1)]
    # Embed K7 clique across first 7 selectors (induces selector bag 7 > 6!)
    for u, v in itertools.combinations(range(7), 2):
        if v > u + 1:
            es.append((u, v, (15, 15, 15, 7)))
    for b in range(k - 1):
        vs = range(k + 3 * b, k + 3 * (b + 1))
        es.extend((u, v, (15, 15, 15, 7)) for u, v in itertools.combinations(vs, 2))
        es.extend((b, v, (7, 14, 13, 11)) for v in vs)
    return _relabel_case(root, family, n, (FULL,) * n, es, tuple(range(k)), rng, topology="general")


def build_stream(c: Case, length: int, pattern: str, seed: int) -> list[dict[int, int]]:
    """Build deterministic evidence stream of length `length` for a specific stress pattern."""
    rng = random.Random(seed)
    cut = c.cut
    cut_set = set(cut)
    comps = residual_components(c, cut)
    res0 = comps[0] if comps else (0,)
    res_mid = comps[len(comps) // 2] if comps else res0
    res_end = comps[-1] if comps else res0

    if pattern == "local":
        # Localized evidence changes concentrated on block 0 & selector 0 (plus periodic repeats)
        vals = [1, 2, 4, 8]
        out = []
        for t in range(length):
            if t == 0:
                out.append({})
            elif t % 5 == 0:
                out.append(out[-1])  # repeated query
            else:
                v = res0[t % len(res0)]
                m = vals[(t // len(res0)) % len(vals)] & c.dom[v]
                out.append({v: m if m else 1, cut[0]: vals[t % 2]})
        return out

    if pattern == "distant":
        # Spatially distant jumps between opposite ends and quarters of the graph
        anchors = [comps[0], comps[len(comps) - 1], comps[len(comps) // 3], comps[(2 * len(comps)) // 3]]
        out = []
        for t in range(length):
            blk = anchors[t % len(anchors)]
            v = blk[t % len(blk)]
            s = cut[(t * (len(cut) // 3 + 1)) % len(cut)]
            out.append({v: 1 << (t % 3), s: 1 << ((t + 1) % 3)})
        return out

    if pattern == "alternating_unsat":
        # Alternating contradictory UNSAT, SAT, repeated, and complete retraction `{}`
        out = []
        for t in range(length):
            m = t % 5
            if m == 0:
                out.append({})  # complete retraction
            elif m == 1:
                out.append({cut[0]: 1, res0[0]: 1})
            elif m == 2:
                out.append({cut[0]: 0})  # explicit contradictory empty mask!
            elif m == 3:
                out.append({cut[0]: 2, res_end[0]: 2})
            else:
                out.append({cut[0]: 2, res_end[0]: 2})  # repeated SAT
        return out

    if pattern == "sep_shock":
        # Large separator support shifts toggling tight cutset values at both ends + middle
        out = []
        for t in range(length):
            if t % 4 == 0:
                out.append({})
            elif t % 4 == 1:
                out.append({cut[0]: 1})
            elif t % 4 == 2:
                out.append({cut[0]: 8, cut[len(cut) // 2]: 2})
            else:
                out.append({cut[-1]: 4, res_mid[0]: 1})
        return out

    if pattern == "thrash":
        # Adversarial cache thrashing across many blocks and distinct arbitrary masks
        masks = [1, 2, 4, 8, 3, 5, 6, 9, 10, 12, 7, 11, 13, 14]
        all_res = [v for comp in comps for v in comp]
        out = []
        for t in range(length):
            v1 = all_res[(t * 13) % len(all_res)]
            v2 = all_res[(t * 29 + 5) % len(all_res)]
            q = {v1: masks[t % len(masks)]}
            if v2 != v1:
                q[v2] = masks[(t * 3 + 7) % len(masks)]
            out.append(q)
        return out

    raise ValueError(f"Unknown pattern {pattern}")


# ---------------------------------------------------------------------------
# Stage E/B Exhaustive Incremental & Transactional Audit
# ---------------------------------------------------------------------------

def run_incremental_audit() -> dict:
    """Exhaustive audit of crossing hyperfactors, incremental mutations, retractions, UNSAT recovery, and transactional caps."""
    rng = random.Random(2026120301)
    counts = collections.Counter()

    # 1. Stage A exact crossing_ternary reproducer + exhaustive incremental stream
    c_tern = Case("crossing_ternary", 3, (3, 3, 3), (), (0,), "audit", extra_factors=(((0, 1, 2), 1179681),))
    eng = IncrementalBoundaryEngine(c_tern, collections.Counter(), use_comp_cache=True)
    stream = [
        {},
        {0: 1, 1: 1},
        {0: 1, 1: 1, 2: 2},  # UNSAT contradiction!
        {0: 1, 1: 1},        # retraction recovery -> (1, 1, 1)!
        {0: 1, 1: 1},        # repeated -> 0 recomputed messages!
        {},                  # full retraction!
        {0: 2, 2: 2},
        {1: 3, 2: 1},
    ]
    for idx, q in enumerate(stream):
        want = brute_support(c_tern.n, c_tern.dom, c_tern.edges, q, c_tern.extra_factors)
        got, w, sm = eng.query_step(q, witness=True)
        assert got == want, (idx, q, want, got)
        if idx == 1 or idx == 3:
            assert got == (1, 1, 1)
        if idx == 4:
            assert sm["recomputed_messages"] == 0
        assert (w is not None) == bool(any(want))
        counts["crossing_hyper_checks"] += 1

    # 2. 48 random tiny systems (n=4,5,6) with random binary + crossing ternary factors & 25-step mutation streams
    #    covering insertion, replacement, retraction, empty contradiction, repeated queries, disconnected systems
    for n in (4, 5, 6):
        for r in range(16):
            dom = tuple(rng.randint(1, FULL) for _ in range(n))
            es = []
            for i, j in itertools.combinations(range(n), 2):
                if rng.random() < 0.45:
                    es.append((i, j, tuple(rng.randrange(16) for _ in range(D))))
            extras = []
            if r % 2 == 0 and n >= 4:
                sc = tuple(sorted(rng.sample(range(n), 3)))
                # Random ternary factor over 64 entries
                mask = sum((1 << x) for x in range(64) if rng.random() < 0.45)
                extras.append((sc, mask))
            cut = tuple(sorted(rng.sample(range(n), r % (n + 1))))
            c = Case(f"inc_audit_{n}_{r}", n, dom, tuple(es), cut, "audit", extra_factors=tuple(extras))
            inc_c = IncrementalBoundaryEngine(c, collections.Counter(), use_comp_cache=True, lru_max=8)
            inc_d = IncrementalBoundaryEngine(c, collections.Counter(), use_comp_cache=False)
            cur_q: dict[int, int] = {}
            for step in range(25):
                op = step % 6
                if op == 0:  # insert/replace variable evidence
                    v = rng.randrange(n)
                    cur_q[v] = rng.randint(1, FULL)
                elif op == 1:  # retract one variable
                    if cur_q:
                        cur_q.pop(rng.choice(list(cur_q.keys())))
                elif op == 2:  # contradictory empty mask
                    cur_q[rng.randrange(n)] = 0
                elif op == 3:  # complete retraction / recovery
                    cur_q = {}
                elif op == 4:  # repeated query (unchanged!)
                    pass
                else:  # multi-variable shift
                    cur_q = {rng.randrange(n): rng.randint(1, FULL), rng.randrange(n): rng.randint(1, FULL)}
                want = brute_support(c.n, c.dom, c.edges, cur_q, c.extra_factors)
                for e_obj in (inc_c, inc_d):
                    got, w, sm = e_obj.query_step(dict(cur_q), witness=True)
                    assert got == want, (c.root, step, cur_q, want, got)
                    assert (w is not None) == bool(any(want))
                    if w is not None:
                        assert validate_witness(c.n, c.dom, c.edges, cur_q, w, c.extra_factors)
                    counts["incremental_step_checks"] += 1
            counts["systems"] += 1

    # 3. Transactional cap tests: rollback preserves exact previous state; non-rollback marks invalidated
    c_tx = make_chain6_case("tx_test", "audit", 8, False, 2026120399)
    eng_tx = IncrementalBoundaryEngine(c_tx, collections.Counter(), use_comp_cache=True)
    ans0, _, _ = eng_tx.query_step({c_tx.cut[0]: 1}, witness=True)
    # Trigger expired deadline mid-update with rollback_on_cap=True
    try:
        eng_tx.query_step({c_tx.cut[-1]: 2}, deadline=time.perf_counter() - 1.0, rollback_on_cap=True)
    except Cap:
        counts["transactional_rollback_checks"] += 1
    else:
        raise AssertionError("Expected transactional wall_cap rollback")
    assert eng_tx.sel_tree.valid_state is True
    # Must still answer accurately after rollback!
    ans_after, _, _ = eng_tx.query_step({c_tx.cut[0]: 1}, witness=True)
    assert ans_after == ans0

    # Trigger expired deadline with rollback_on_cap=False -> explicitly invalidated!
    try:
        eng_tx.query_step({c_tx.cut[-1]: 2}, deadline=time.perf_counter() - 1.0, rollback_on_cap=False)
    except Cap:
        counts["transactional_invalidate_checks"] += 1
    else:
        raise AssertionError("Expected transactional invalidation")
    assert eng_tx.sel_tree.valid_state is False
    try:
        eng_tx.query_step({}, witness=False)
    except Cap as exc:
        assert "invalidated" in str(exc)
        counts["transactional_invalidate_checks"] += 1
    else:
        raise AssertionError("Invalidated engine must reject queries until reconstructed")

    return {**dict(counts), "mismatches": 0}


# ---------------------------------------------------------------------------
# Full LBF-20O Campaign Runner
# ---------------------------------------------------------------------------

def generate_fresh_stream_tasks(mode: str) -> list[dict]:
    """Generate frozen fresh stream campaign tasks (16-128 selectors, L=1..1024)."""
    tasks = []
    if mode == "smoke":
        spec = [
            ("chain6_local", [16], [1, 8, 64], "local"),
            ("chain6_distant", [16], [8, 64], "distant"),
            ("ring4_alternating", [16], [8, 64], "alternating_unsat"),
            ("chain6_sep_shock", [16], [8, 64], "sep_shock"),
            ("mixed_hyper_boundary", [16], [8, 64], "local"),
            ("high_width_distractor", [16], [8], "local"),
            ("cache_thrash", [16], [64], "thrash"),
        ]
    else:
        # Balanced 34-task campaign grid covering all 7 families, k in {16,32,64,128}, L in {1,8,64,256,1024}
        spec = [
            ("chain6_local", [16, 32, 64, 128], [1, 8, 64, 256, 1024], "local"),
            ("chain6_distant", [16, 64, 128], [64, 256], "distant"),
            ("ring4_alternating", [16, 64, 128], [64, 256], "alternating_unsat"),
            ("chain6_sep_shock", [16, 64], [64, 256], "sep_shock"),
            ("mixed_hyper_boundary", [16, 32], [64, 256], "local"),
            ("high_width_distractor", [16, 32], [64], "local"),
            ("cache_thrash", [16, 64], [64, 256, 1024], "thrash"),
        ]

    seed_base = 2026120500
    for fam_idx, (fam, ks, lengths, pattern) in enumerate(spec):
        for k in ks:
            cseed = seed_base + fam_idx * 1000 + k
            root_base = f"fresh20o_{fam}_k{k}"
            if fam == "chain6_local":
                c = make_chain6_case(root_base, fam, k, overlap2=False, seed=cseed)
            elif fam == "chain6_distant":
                c = make_chain6_case(root_base, fam, k, overlap2=True, seed=cseed)
            elif fam == "ring4_alternating":
                c = make_ring4_case(root_base, fam, k, seed=cseed)
            elif fam == "chain6_sep_shock":
                c = make_chain6_shock_case(root_base, fam, k, seed=cseed)
            elif fam == "mixed_hyper_boundary":
                c = make_mixed_hyper_case(root_base, fam, k, seed=cseed)
            elif fam == "high_width_distractor":
                c = make_high_width_distractor_case(root_base, fam, k, seed=cseed)
            elif fam == "cache_thrash":
                c = make_chain6_case(root_base, fam, k, overlap2=True, seed=cseed)
            else:
                raise ValueError(fam)
            for L in lengths:
                qs = build_stream(c, L, pattern, seed=cseed * 10 + L)
                tasks.append({
                    "task_id": f"{root_base}_L{L}",
                    "family": fam,
                    "selectors": k,
                    "stream_length": L,
                    "pattern": pattern,
                    "case": c,
                    "queries": qs,
                })
    return tasks


def verify_fresh_task_oracle(task: dict) -> dict:
    """Compute independent oracle ground truth on unique queries of a stream (zero shared Junction code)."""
    c: Case = task["case"]
    qs: list[dict[int, int]] = task["queries"]
    # Deduplicate queries for fast oracle evaluation, preserving full stream mapping
    uniq_keys = []
    uniq_qs = []
    key_to_idx = {}
    map_idx = []
    for q in qs:
        k = tuple(sorted(q.items()))
        if k not in key_to_idx:
            key_to_idx[k] = len(uniq_qs)
            uniq_keys.append(k)
            uniq_qs.append(q)
        map_idx.append(key_to_idx[k])

    # Cap unique oracle queries at 24 for large thrashing streams (verify first 12 + last 12 distinct queries)
    if len(uniq_qs) > 24:
        check_indices = list(range(12)) + list(range(len(uniq_qs) - 12, len(uniq_qs)))
    else:
        check_indices = list(range(len(uniq_qs)))

    sub_qs = [uniq_qs[i] for i in check_indices]
    try:
        if c.topology in ("chain", "ring") and not c.extra_factors:
            sub_ans = transfer_dp_oracle_batch(c.n, c.dom, c.edges, c.cut, sub_qs, is_ring=(c.topology == "ring"))
            method = f"transfer_dp_{c.topology}"
        elif c.topology == "chain" and c.extra_factors:
            sub_ans = chain_hyper_oracle(c, sub_qs)
            method = "chain_hyper_brute_dp"
        else:
            sub_ans = [dfs_support_oracle(c.n, c.dom, c.edges, q, c.extra_factors, node_cap=80000, wall_cap_s=2.0) for q in sub_qs]
            method = "independent_ac_dfs"
        ans_by_uniq = {idx: ans for idx, ans in zip(check_indices, sub_ans)}
        return {"status": "verified", "method": method, "checked_unique": len(check_indices), "total_unique": len(uniq_qs), "map_idx": map_idx, "ans_by_uniq": ans_by_uniq}
    except OracleCap as exc:
        return {"status": "unverified_oracle_cap", "method": str(exc), "checked_unique": 0, "total_unique": len(uniq_qs), "map_idx": map_idx, "ans_by_uniq": {}}


def run_20o_campaign(
    out_dir: Path,
    mode: str,
    retro_archive: Path | None,
    mem_cap_gib: float,
    wall_cap_s: float,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=False)
    assert sys.flags.optimize == 0, "Assertions must be enabled"
    mem_cap_info = enforce_memory_cap(mem_cap_gib)
    t_start = time.perf_counter()

    audit_res = run_incremental_audit()
    print("AUDIT_20O", json.dumps(audit_res), flush=True)

    fresh_tasks = generate_fresh_stream_tasks(mode)
    # Freeze exact task corpus digest
    corpus_blob = (
        json.dumps(
            [{"task_id": t["task_id"], "case": t["case"].to_dict(), "queries": t["queries"]} for t in fresh_tasks],
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")
    (out_dir / "tasks.json").write_bytes(corpus_blob)
    corpus_sha = hashlib.sha256(corpus_blob).hexdigest()

    # 1. Fresh streams matched-controls benchmark
    fixed_arms = (
        "lbf20m_components",
        "lbf20m_query_cache",
        "lbf20n_full",
        "lbf20n_lru",
        "inc_direct_msg",
        "inc_boundary_cache",
        "transfer_dp",
        "direct_bag6",
        "direct_bag8",
        "dfs_cover",
        "staged_dispatch_fixed",
    )
    stream_rows: list[dict] = []
    oracle_rows: list[dict] = []

    for idx, task in enumerate(fresh_tasks):
        c: Case = task["case"]
        qs: list[dict[int, int]] = task["queries"]
        orc = verify_fresh_task_oracle(task)
        oracle_rows.append({
            "task_id": task["task_id"],
            "family": task["family"],
            "selectors": task["selectors"],
            "stream_length": task["stream_length"],
            "oracle_status": orc["status"],
            "oracle_method": orc["method"],
            "checked_unique": orc["checked_unique"],
            "total_unique": orc["total_unique"],
        })
        # Rotate arm order per task
        off = idx % len(fixed_arms)
        ordered = fixed_arms[off:] + fixed_arms[:off]
        exact_answers_map: dict[str, list] = {}
        for arm in ordered:
            if arm == "staged_dispatch_fixed":
                res = run_staged_dispatcher(c, qs, auto_cutset=False, wall_cap_s=wall_cap_s)
            else:
                res = execute_stream_arm(c, qs, arm, wall_cap_s=wall_cap_s)
            verified = False
            if res["status"] == "exact":
                exact_answers_map[arm] = res["answers"]
                if orc["status"] == "verified":
                    for qi, ans in enumerate(res["answers"]):
                        uid = orc["map_idx"][qi]
                        if uid in orc["ans_by_uniq"]:
                            assert ans == orc["ans_by_uniq"][uid], (task["task_id"], arm, qi, "ORACLE MISMATCH")
                    verified = True
            stream_rows.append({
                "task_id": task["task_id"],
                "family": task["family"],
                "root": c.root,
                "n": c.n,
                "selectors": task["selectors"],
                "stream_length": task["stream_length"],
                "pattern": task["pattern"],
                "arm": arm,
                "routed_arm": res["routed_arm"],
                "status": res["status"],
                "reason": res["reason"],
                "oracle_status": orc["status"],
                "oracle_verified": verified,
                "plan_seconds": res["plan_s"],
                "failed_attempt_seconds": res["failed_attempt_s"],
                "setup_seconds": res["setup_s"],
                "ttfa_seconds": res["ttfa_s"],
                "evidence_update_seconds": res["evidence_update_s"],
                "propagation_seconds": res["propagation_s"],
                "support_extract_seconds": res["support_extract_s"],
                "witness_seconds": res["witness_s"],
                "query_seconds": res["query_s"],
                "total_seconds": res["total_s"],
                "amortized_query_ms": res["amortized_query_ms"],
                "changed_factors": res["changed_factors"],
                "dirty_messages": res["dirty_messages"],
                "recomputed_messages": res["recomputed_messages"],
                "mean_radius": res["mean_radius"],
                "max_radius": res["max_radius"],
                "cache_bytes": res["cache_bytes"],
            })
        if len(exact_answers_map) >= 2:
            vals = list(exact_answers_map.values())
            for other in vals[1:]:
                assert other == vals[0], (task["task_id"], "CROSS-ARM MISMATCH")
        print(f"TASK {idx+1}/{len(fresh_tasks)} {task['task_id']} orc={orc['status']} exact_arms={len(exact_answers_map)}", flush=True)
    print(f"FRESH_STREAMS done: {len(fresh_tasks)} tasks, {len(stream_rows)} rows", flush=True)

    # 2. Automatic planning & staged routing comparison on dev_stress + retro_20m
    auto_rows: list[dict] = []
    dev_cases = generate_dev_stress_cohort(roots_per_family=2 if mode == "smoke" else 12)
    retro_sha = None
    retro_items = []
    if retro_archive is not None:
        retro_sha, retro_items = load_retro_20m(retro_archive)

    auto_targets = [("dev_stress", c, qs, None) for c, qs in dev_cases]
    if retro_items:
        auto_targets += [("retro_20m", c, qs, truth) for _, c, qs, truth in retro_items]

    for src_co, c, qs, truth in auto_targets:
        # Compare 20N exhaustive auto_adaptive vs 20O cheap staged_dispatch_auto
        # (a) 20N auto_adaptive + lbf20n_lru
        p20n = discover_cutset(c, "auto_adaptive", BAG_CAP_DEFAULT, BOUNDARY_CAP_DEFAULT, SELECTOR_CAP_DEFAULT, expected_queries=len(qs))
        if p20n["found"]:
            r20n = execute_stream_arm(c, qs, "lbf20n_lru", cut_override=p20n["plan"]["cut"], wall_cap_s=wall_cap_s)
            r20n["plan_s"] = p20n["plan_seconds"]
            r20n["total_s"] += p20n["plan_seconds"]
        else:
            r20n = {
                "status": "cap", "reason": "auto_plan_cap", "routed_arm": "auto_adaptive->cap",
                "plan_s": p20n["plan_seconds"], "failed_attempt_s": 0.0, "setup_s": 0.0,
                "query_s": 0.0, "total_s": p20n["plan_seconds"], "answers": [],
            }
        # (b) 20O staged_dispatch_auto
        r20o = run_staged_dispatcher(c, qs, auto_cutset=True, wall_cap_s=wall_cap_s)
        if truth is not None:
            if r20n["status"] == "exact":
                assert r20n["answers"] == truth, (c.root, "auto_adaptive mismatch")
            if r20o["status"] == "exact":
                assert r20o["answers"] == truth, (c.root, "staged_dispatch_auto mismatch")
        elif r20n["status"] == "exact" and r20o["status"] == "exact":
            assert r20n["answers"] == r20o["answers"], (c.root, "auto cross-arm mismatch")

        for label, rr in (("auto_adaptive_20n", r20n), ("staged_dispatch_auto", r20o)):
            auto_rows.append({
                "source_cohort": src_co,
                "family": c.family,
                "root": c.root,
                "n": c.n,
                "controller": label,
                "routed_arm": rr["routed_arm"],
                "status": rr["status"],
                "reason": rr["reason"],
                "plan_seconds": rr["plan_s"],
                "failed_attempt_seconds": rr["failed_attempt_s"],
                "setup_seconds": rr["setup_s"],
                "query_seconds": rr["query_s"],
                "total_seconds": rr["total_s"],
            })
    print(f"AUTO_ROUTING done: {len(auto_targets)} roots, {len(auto_rows)} rows", flush=True)

    # 3. 170-root LBF-20N regression cohort (all 62 retro_20m + 72 dev_stress + 36 scale_extrapolation)
    reg_rows: list[dict] = []
    scale_cases = generate_scale_cohort(
        scales=(4, 8, 16, 32) if mode == "smoke" else (4, 8, 16, 32, 64, 128),
        roots_per_size=1 if mode == "smoke" else 2,
    )
    reg_targets: list[tuple[str, Case, list[dict[int, int]], list[tuple[int, ...]] | None]] = []
    if retro_items:
        reg_targets += [("retro_20m", c, qs, truth) for _, c, qs, truth in retro_items]
    reg_targets += [("dev_stress", c, qs, None) for c, qs in dev_cases]
    reg_targets += [("scale_extrapolation", c, qs, None) for c, qs in scale_cases]

    for co_name, c, qs, truth in reg_targets:
        res_inc = execute_stream_arm(c, qs, "inc_boundary_cache", wall_cap_s=wall_cap_s)
        res_20n = execute_stream_arm(c, qs, "lbf20n_lru", wall_cap_s=wall_cap_s)
        assert res_inc["status"] == res_20n["status"], (co_name, c.root, res_inc["status"], res_20n["status"])
        if res_inc["status"] == "exact":
            assert res_inc["answers"] == res_20n["answers"], (co_name, c.root, "20N regression mismatch")
            if truth is not None:
                assert res_inc["answers"] == truth, (co_name, c.root, "retro oracle mismatch")
            elif c.topology in ("chain", "ring") and not c.extra_factors:
                orc_a = [transfer_dp_oracle(c.n, c.dom, c.edges, c.cut, q, is_ring=(c.topology == "ring")) for q in qs]
                assert res_inc["answers"] == orc_a, (co_name, c.root, "transfer_dp oracle mismatch")
        reg_rows.append({
            "cohort": co_name,
            "family": c.family,
            "root": c.root,
            "status": res_inc["status"],
            "reason": res_inc["reason"],
            "inc_total_ms": round(1000.0 * res_inc["total_s"], 3),
            "lbf20n_total_ms": round(1000.0 * res_20n["total_s"], 3),
            "inc_msgs": res_inc["recomputed_messages"],
            "lbf20n_msgs": res_20n["recomputed_messages"],
        })
    print(f"REGRESSION_20N done: {len(reg_rows)} roots verified (0 mismatches)", flush=True)

    mem_stats = process_memory_stats()
    wall_total = time.perf_counter() - t_start

    # Write JSONL files
    (out_dir / "fresh_streams.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in stream_rows), encoding="utf-8")
    (out_dir / "fresh_oracles.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in oracle_rows), encoding="utf-8")
    (out_dir / "auto_routing.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in auto_rows), encoding="utf-8")
    (out_dir / "regression_20n.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in reg_rows), encoding="utf-8")

    summary = {
        "schema": "lbf20o.incremental-routing-campaign.v1",
        "scope": "development_only",
        "mode": mode,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "python": {"version": sys.version, "optimize": sys.flags.optimize, "hashseed": os.environ.get("PYTHONHASHSEED")},
        "platform": platform.platform(),
        "memory_cap": mem_cap_info,
        "process_memory": mem_stats,
        "wall_seconds": round(wall_total, 3),
        "new_training_fits": 0,
        "corpus_sha256": corpus_sha,
        "retro_archive_sha256": retro_sha,
        "audit": audit_res,
        "counts": {
            "fresh_tasks": len(fresh_tasks),
            "fresh_stream_rows": len(stream_rows),
            "oracle_verified_tasks": sum(1 for o in oracle_rows if o["oracle_status"] == "verified"),
            "oracle_capped_tasks": sum(1 for o in oracle_rows if o["oracle_status"] != "verified"),
            "auto_routing_roots": len(auto_targets),
            "regression_20n_roots": len(reg_rows),
            "regression_20n_exact": sum(1 for r in reg_rows if r["status"] == "exact"),
            "mismatches": 0,
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"DONE_20O mode={mode} wall={wall_total:.2f}s peak_rss={mem_stats['peak_rss_mib']} MiB "
        f"fresh_rows={len(stream_rows)} reg_roots={len(reg_rows)} corpus_sha256={corpus_sha}",
        flush=True,
    )
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="LBF-20O incremental exact boundary inference & staged routing")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=("smoke", "campaign"), default="smoke")
    p.add_argument("--retro-archive", type=Path, default=None)
    p.add_argument("--mem-cap-gib", type=float, default=DEFAULT_MEM_CAP_GIB)
    p.add_argument("--wall-cap-sec", type=float, default=DEFAULT_WALL_CAP_S)
    args = p.parse_args()
    run_20o_campaign(args.out, args.mode, args.retro_archive, args.mem_cap_gib, args.wall_cap_sec)


if __name__ == "__main__":
    main()

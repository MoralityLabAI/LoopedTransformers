"""Strong conventional construction algorithms & verifier-only enumerators (Phase C).

Includes:
  - Graph coloring: DSATUR + forward-checking + symmetry breaking, HiGHS MILP, brute enumeration
  - Subset sum: C-speed Python bitset DP, Meet-in-the-Middle O(2^{n/2}), brute enumeration
  - Exact cover: Knuth Algorithm X (MRV bitmask exact cover), HiGHS Binary ILP, brute enumeration
  - Constrained scheduling: Forward-checking MRV backtracking CP, HiGHS time-indexed MILP
  - Synthetic SAT: DPLL (unit propagation + pure literal + MOM), WalkSAT local search, HiGHS ILP, brute enum
  - Lean proofs: Native Lean 4 tactic portfolio run through the exact kernel checker
"""
from __future__ import annotations

import itertools
import random
import time
import tracemalloc
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from lsa.certificate_search import Verdict
from .checkers import verify_certificate
from .schema import CertInstance, SolveResult


# ----------------------------------------------------------------------------
# 1. Graph Coloring Solvers
# ----------------------------------------------------------------------------

def solve_graph_coloring_dsatur(inst: CertInstance, budget_ms: float = 2000.0) -> SolveResult:
    """DSATUR backtracking with forward checking and symmetry breaking."""
    t0 = time.perf_counter()
    deadline = t0 + budget_ms / 1000.0
    n = int(inst.payload["n"])
    k = int(inst.payload["k"])
    adj: list[list[int]] = [[] for _ in range(n)]
    for u, v in inst.payload["edges"]:
        adj[u].append(v)
        adj[v].append(u)
    deg = [len(adj[i]) for i in range(n)]
    colors = [-1] * n
    # avail[v] is a bitmask of available colors for vertex v
    full_mask = (1 << k) - 1
    nodes = [0]
    timed_out = [False]

    def backtrack(assigned: int, max_used: int) -> bool:
        if assigned == n:
            return True
        nodes[0] += 1
        if (nodes[0] & 255) == 0 and time.perf_counter() > deadline:
            timed_out[0] = True
            return False

        # Pick unassigned vertex with minimum available colors (MRV / DSATUR), tie-break by degree
        best_v = -1
        best_cnt = k + 1
        best_deg = -1
        best_mask = 0
        for v in range(n):
            if colors[v] != -1:
                continue
            used = 0
            for nb in adj[v]:
                c = colors[nb]
                if c != -1:
                    used |= (1 << c)
            avail = full_mask & ~used
            if avail == 0:
                return False
            cnt = avail.bit_count()
            if cnt < best_cnt or (cnt == best_cnt and deg[v] > best_deg):
                best_v = v
                best_cnt = cnt
                best_deg = deg[v]
                best_mask = avail
                if cnt == 1:
                    break

        # Symmetry breaking: only try colors up to min(k - 1, max_used + 1)
        limit = min(k, max_used + 2)
        for c in range(limit):
            if (best_mask >> c) & 1:
                colors[best_v] = c
                if backtrack(assigned + 1, max(max_used, c)):
                    return True
                colors[best_v] = -1
                if timed_out[0]:
                    return False
        return False

    tracemalloc.start()
    solved = backtrack(0, -1)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    wall_ms = (time.perf_counter() - t0) * 1000.0

    if solved:
        chk = verify_certificate(inst, list(colors))
        return SolveResult(
            solver_id="dsatur_bt",
            status="SOLVED" if chk.verdict == Verdict.PASS else "FAILED",
            certificate=list(colors),
            verified=chk.verdict == Verdict.PASS,
            wall_ms=wall_ms + chk.check_wall_ms,
            verify_wall_ms=chk.check_wall_ms,
            peak_mem_kib=peak_bytes // 1024,
            nodes=nodes[0],
        )
    return SolveResult(
        solver_id="dsatur_bt",
        status="TIMEOUT" if timed_out[0] else "UNSAT",
        certificate=None,
        verified=False,
        wall_ms=wall_ms,
        verify_wall_ms=0.0,
        peak_mem_kib=peak_bytes // 1024,
        nodes=nodes[0],
    )


def solve_graph_coloring_milp(inst: CertInstance, budget_ms: float = 2000.0) -> SolveResult:
    """HiGHS C++ binary ILP solver for graph k-coloring."""
    t0 = time.perf_counter()
    n = int(inst.payload["n"])
    k = int(inst.payload["k"])
    edges = inst.payload["edges"]
    n_vars = n * k
    rows, cols, vals = [], [], []
    lb, ub = [], []
    row_idx = 0
    # Each vertex gets exactly 1 color
    for v in range(n):
        for c in range(k):
            rows.append(row_idx)
            cols.append(v * k + c)
            vals.append(1.0)
        lb.append(1.0)
        ub.append(1.0)
        row_idx += 1
    # Adjacent vertices cannot share a color
    for u, v in edges:
        for c in range(k):
            rows.extend([row_idx, row_idx])
            cols.extend([u * k + c, v * k + c])
            vals.extend([1.0, 1.0])
            lb.append(-np.inf)
            ub.append(1.0)
            row_idx += 1
    A = csc_matrix((vals, (rows, cols)), shape=(row_idx, n_vars))
    res = milp(
        c=np.zeros(n_vars),
        integrality=np.ones(n_vars),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(A, lb, ub),
        options={"time_limit": max(0.05, budget_ms / 1000.0)},
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if res.success and res.x is not None:
        x = np.round(res.x).astype(int).reshape(n, k)
        cert = [int(np.argmax(x[v])) for v in range(n)]
        chk = verify_certificate(inst, cert)
        return SolveResult(
            solver_id="highs_milp",
            status="SOLVED" if chk.verdict == Verdict.PASS else "FAILED",
            certificate=cert,
            verified=chk.verdict == Verdict.PASS,
            wall_ms=wall_ms + chk.check_wall_ms,
            verify_wall_ms=chk.check_wall_ms,
            peak_mem_kib=0,
            nodes=1,
        )
    st = "UNSAT" if res.status == 2 else "TIMEOUT"
    return SolveResult("highs_milp", st, None, False, wall_ms, 0.0, 0, 1)


def solve_graph_coloring_enum(inst: CertInstance, budget_ms: float = 500.0) -> SolveResult:
    """Verifier-only enumeration baseline (brute-force assignment scan)."""
    t0 = time.perf_counter()
    deadline = t0 + budget_ms / 1000.0
    n = int(inst.payload["n"])
    k = int(inst.payload["k"])
    nodes = 0
    for tup in itertools.product(range(k), repeat=n):
        nodes += 1
        if (nodes & 511) == 0 and time.perf_counter() > deadline:
            return SolveResult("verifier_enum", "TIMEOUT", None, False, (time.perf_counter() - t0) * 1000.0, 0.0, 0, nodes)
        cand = list(tup)
        chk = verify_certificate(inst, cand)
        if chk.verdict == Verdict.PASS:
            return SolveResult("verifier_enum", "SOLVED", cand, True, (time.perf_counter() - t0) * 1000.0, chk.check_wall_ms, 0, nodes)
    return SolveResult("verifier_enum", "UNSAT", None, False, (time.perf_counter() - t0) * 1000.0, 0.0, 0, nodes)


# ----------------------------------------------------------------------------
# 2. Subset Sum Solvers
# ----------------------------------------------------------------------------

def solve_subset_sum_mitm(inst: CertInstance, budget_ms: float = 2000.0) -> SolveResult:
    """Meet-in-the-Middle O(2^{n/2}) exact subset-sum solver with hard time budget."""
    t0 = time.perf_counter()
    deadline = t0 + budget_ms / 1000.0
    weights = [int(w) for w in inst.payload["weights"]]
    target = int(inst.payload["target"])
    n = len(weights)
    mid = n // 2
    left_w = weights[:mid]
    right_w = weights[mid:]

    tracemalloc.start()
    # Enumerate left half iteratively
    left_map: dict[int, int] = {0: 0}
    nodes = 1
    for i, w in enumerate(left_w):
        bit = 1 << i
        items = list(left_map.items())
        for s, mask in items:
            nodes += 1
            if (nodes & 4095) == 0 and time.perf_counter() > deadline:
                _, pk = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                return SolveResult("mitm", "TIMEOUT", None, False, (time.perf_counter() - t0) * 1000.0, 0.0, pk // 1024, nodes)
            ns = s + w
            if ns <= target and ns not in left_map:
                left_map[ns] = mask | bit

    # Enumerate right half iteratively and probe left_map
    right_sums: list[tuple[int, int]] = [(0, 0)]
    if target in left_map:
        lmask = left_map[target]
        cert = [i for i in range(mid) if (lmask >> i) & 1]
        _, pk = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        chk = verify_certificate(inst, cert)
        return SolveResult("mitm", "SOLVED", cert, chk.verdict == Verdict.PASS, wall_ms + chk.check_wall_ms, chk.check_wall_ms, pk // 1024, nodes)

    for j, w in enumerate(right_w):
        bit = 1 << j
        cur_len = len(right_sums)
        for idx in range(cur_len):
            nodes += 1
            if (nodes & 4095) == 0 and time.perf_counter() > deadline:
                _, pk = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                return SolveResult("mitm", "TIMEOUT", None, False, (time.perf_counter() - t0) * 1000.0, 0.0, pk // 1024, nodes)
            s, rmask = right_sums[idx]
            ns = s + w
            if ns > target:
                continue
            nrmask = rmask | bit
            need = target - ns
            if need in left_map:
                lmask = left_map[need]
                cert = [i for i in range(mid) if (lmask >> i) & 1] + [mid + jj for jj in range(len(right_w)) if (nrmask >> jj) & 1]
                _, pk = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                wall_ms = (time.perf_counter() - t0) * 1000.0
                chk = verify_certificate(inst, cert)
                return SolveResult("mitm", "SOLVED", cert, chk.verdict == Verdict.PASS, wall_ms + chk.check_wall_ms, chk.check_wall_ms, pk // 1024, nodes)
            right_sums.append((ns, nrmask))

    _, pk = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return SolveResult("mitm", "UNSAT", None, False, (time.perf_counter() - t0) * 1000.0, 0.0, pk // 1024, nodes)


def solve_subset_sum_dp(inst: CertInstance, budget_ms: float = 2000.0) -> SolveResult:
    """Bitset DP for small/moderate targets; immediately returns TIMEOUT if target > 2_000_000 (intractable DP)."""
    t0 = time.perf_counter()
    weights = [int(w) for w in inst.payload["weights"]]
    target = int(inst.payload["target"])
    if target > 2_000_000:
        return SolveResult("bitset_dp", "TIMEOUT", None, False, (time.perf_counter() - t0) * 1000.0, 0.0, 0, 0, "target_exceeds_dp_cap")
    deadline = t0 + budget_ms / 1000.0
    mask_cap = (1 << (target + 1)) - 1
    dp_history = [1]
    dp = 1
    for i, w in enumerate(weights):
        if time.perf_counter() > deadline:
            return SolveResult("bitset_dp", "TIMEOUT", None, False, (time.perf_counter() - t0) * 1000.0, 0.0, 0, i)
        dp = (dp | (dp << w)) & mask_cap
        dp_history.append(dp)
        if (dp >> target) & 1:
            # Reconstruct witness
            cert = []
            rem = target
            for j in range(i, -1, -1):
                if not ((dp_history[j] >> rem) & 1):
                    cert.append(j)
                    rem -= weights[j]
            cert.reverse()
            wall_ms = (time.perf_counter() - t0) * 1000.0
            chk = verify_certificate(inst, cert)
            return SolveResult("bitset_dp", "SOLVED", cert, chk.verdict == Verdict.PASS, wall_ms + chk.check_wall_ms, chk.check_wall_ms, 0, i + 1)
    return SolveResult("bitset_dp", "UNSAT", None, False, (time.perf_counter() - t0) * 1000.0, 0.0, 0, len(weights))


def solve_subset_sum_enum(inst: CertInstance, budget_ms: float = 500.0) -> SolveResult:
    t0 = time.perf_counter()
    deadline = t0 + budget_ms / 1000.0
    n = len(inst.payload["weights"])
    nodes = 0
    for mask in range(1 << n):
        nodes += 1
        if (nodes & 511) == 0 and time.perf_counter() > deadline:
            return SolveResult("verifier_enum", "TIMEOUT", None, False, (time.perf_counter() - t0) * 1000.0, 0.0, 0, nodes)
        cand = [i for i in range(n) if (mask >> i) & 1]
        chk = verify_certificate(inst, cand)
        if chk.verdict == Verdict.PASS:
            return SolveResult("verifier_enum", "SOLVED", cand, True, (time.perf_counter() - t0) * 1000.0, chk.check_wall_ms, 0, nodes)
    return SolveResult("verifier_enum", "UNSAT", None, False, (time.perf_counter() - t0) * 1000.0, 0.0, 0, nodes)


# ----------------------------------------------------------------------------
# 3. Exact Cover Solvers (Algorithm X + HiGHS ILP)
# ----------------------------------------------------------------------------

def solve_exact_cover_algx(inst: CertInstance, budget_ms: float = 2000.0) -> SolveResult:
    """Knuth Algorithm X with MRV column selection and bitmask row representations."""
    t0 = time.perf_counter()
    deadline = t0 + budget_ms / 1000.0
    u_size = int(inst.payload["universe_size"])
    subsets = inst.payload["subsets"]
    m = len(subsets)
    row_masks = []
    col_rows: list[list[int]] = [[] for _ in range(u_size)]
    for r, elems in enumerate(subsets):
        bm = 0
        for e in elems:
            bm |= (1 << e)
            col_rows[e].append(r)
        row_masks.append(bm)

    full_u = (1 << u_size) - 1
    chosen: list[int] = []
    nodes = [0]
    timed_out = [False]

    def search(covered: int) -> bool:
        if covered == full_u:
            return True
        nodes[0] += 1
        if (nodes[0] & 255) == 0 and time.perf_counter() > deadline:
            timed_out[0] = True
            return False
        uncovered = full_u & ~covered
        # MRV: pick uncovered column with fewest compatible rows
        best_c = -1
        best_cands: list[int] | None = None
        best_len = m + 1
        tmp = uncovered
        while tmp:
            lsb = tmp & -tmp
            c = lsb.bit_length() - 1
            tmp ^= lsb
            cands = [r for r in col_rows[c] if (row_masks[r] & covered) == 0]
            if not cands:
                return False
            if len(cands) < best_len:
                best_len = len(cands)
                best_c = c
                best_cands = cands
                if best_len == 1:
                    break
        assert best_c != -1 and best_cands is not None
        for r in best_cands:
            chosen.append(r)
            if search(covered | row_masks[r]):
                return True
            chosen.pop()
            if timed_out[0]:
                return False
        return False

    tracemalloc.start()
    solved = search(0)
    _, pk = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if solved:
        cert = sorted(chosen)
        chk = verify_certificate(inst, cert)
        return SolveResult("alg_x", "SOLVED" if chk.verdict == Verdict.PASS else "FAILED", cert, chk.verdict == Verdict.PASS, wall_ms + chk.check_wall_ms, chk.check_wall_ms, pk // 1024, nodes[0])
    return SolveResult("alg_x", "TIMEOUT" if timed_out[0] else "UNSAT", None, False, wall_ms, 0.0, pk // 1024, nodes[0])


def solve_exact_cover_milp(inst: CertInstance, budget_ms: float = 2000.0) -> SolveResult:
    t0 = time.perf_counter()
    u_size = int(inst.payload["universe_size"])
    subsets = inst.payload["subsets"]
    m = len(subsets)
    rows, cols, vals = [], [], []
    for r, elems in enumerate(subsets):
        for e in elems:
            rows.append(e)
            cols.append(r)
            vals.append(1.0)
    A = csc_matrix((vals, (rows, cols)), shape=(u_size, m))
    res = milp(
        c=np.zeros(m),
        integrality=np.ones(m),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(A, np.ones(u_size), np.ones(u_size)),
        options={"time_limit": max(0.05, budget_ms / 1000.0)},
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if res.success and res.x is not None:
        cert = [i for i, v in enumerate(np.round(res.x).astype(int)) if v == 1]
        chk = verify_certificate(inst, cert)
        return SolveResult("highs_milp", "SOLVED" if chk.verdict == Verdict.PASS else "FAILED", cert, chk.verdict == Verdict.PASS, wall_ms + chk.check_wall_ms, chk.check_wall_ms, 0, 1)
    return SolveResult("highs_milp", "UNSAT" if res.status == 2 else "TIMEOUT", None, False, wall_ms, 0.0, 0, 1)


# ----------------------------------------------------------------------------
# 4. Constrained Scheduling Solvers (Forward-Checking CP + HiGHS Time-Indexed MILP)
# ----------------------------------------------------------------------------

def solve_scheduling_cp(inst: CertInstance, budget_ms: float = 2000.0) -> SolveResult:
    """Forward-checking MRV backtracking CP solver for constrained scheduling."""
    t0 = time.perf_counter()
    deadline = t0 + budget_ms / 1000.0
    n = int(inst.payload["n_jobs"])
    m_count = int(inst.payload["n_machines"])
    durs = [int(x) for x in inst.payload["durations"]]
    rels = [int(x) for x in inst.payload["releases"]]
    dls = [int(x) for x in inst.payload["deadlines"]]
    preds: list[list[int]] = [[] for _ in range(n)]
    succs: list[list[int]] = [[] for _ in range(n)]
    for u, v in inst.payload["precedences"]:
        preds[v].append(u)
        succs[u].append(v)
    confs: list[list[int]] = [[] for _ in range(n)]
    for u, v in inst.payload["conflicts"]:
        confs[u].append(v)
        confs[v].append(u)

    # Tighten earliest starts & latest ends via precedence propagation
    est = list(rels)
    lft = list(dls)
    for _ in range(n):
        changed = False
        for u in range(n):
            for v in succs[u]:
                if est[u] + durs[u] > est[v]:
                    est[v] = est[u] + durs[u]
                    changed = True
                if lft[v] - durs[v] < lft[u]:
                    lft[u] = lft[v] - durs[v]
                    changed = True
        if not changed:
            break
    if any(est[j] + durs[j] > lft[j] for j in range(n)):
        return SolveResult("cp_mrv", "UNSAT", None, False, (time.perf_counter() - t0) * 1000.0, 0.0, 0, 0)

    assigned_mach = [-1] * n
    assigned_start = [-1] * n
    nodes = [0]
    timed_out = [False]

    def valid_options(j: int) -> list[tuple[int, int]]:
        lo = est[j]
        for u in preds[j]:
            if assigned_start[u] != -1:
                lo = max(lo, assigned_start[u] + durs[u])
        hi = lft[j] - durs[j]
        for v in succs[j]:
            if assigned_start[v] != -1:
                hi = min(hi, assigned_start[v] - durs[j])
        if lo > hi:
            return []
        opts: list[tuple[int, int]] = []
        dj = durs[j]
        for s in range(lo, hi + 1):
            e = s + dj
            # Check conflict pairs
            conflict_hit = False
            for c in confs[j]:
                sc = assigned_start[c]
                if sc != -1 and s < sc + durs[c] and sc < e:
                    conflict_hit = True
                    break
            if conflict_hit:
                continue
            for mach in range(m_count):
                mach_hit = False
                for o in range(n):
                    if assigned_mach[o] == mach:
                        so = assigned_start[o]
                        if s < so + durs[o] and so < e:
                            mach_hit = True
                            break
                if not mach_hit:
                    opts.append((mach, s))
        return opts

    def backtrack(done: int) -> bool:
        if done == n:
            return True
        nodes[0] += 1
        if (nodes[0] & 127) == 0 and time.perf_counter() > deadline:
            timed_out[0] = True
            return False
        best_j = -1
        best_opts: list[tuple[int, int]] | None = None
        for j in range(n):
            if assigned_start[j] != -1:
                continue
            opts = valid_options(j)
            if not opts:
                return False
            if best_opts is None or len(opts) < len(best_opts):
                best_j = j
                best_opts = opts
                if len(opts) == 1:
                    break
        assert best_j != -1 and best_opts is not None
        for mach, s in best_opts:
            assigned_mach[best_j] = mach
            assigned_start[best_j] = s
            if backtrack(done + 1):
                return True
            assigned_mach[best_j] = -1
            assigned_start[best_j] = -1
            if timed_out[0]:
                return False
        return False

    tracemalloc.start()
    solved = backtrack(0)
    _, pk = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if solved:
        cert = [[assigned_mach[j], assigned_start[j]] for j in range(n)]
        chk = verify_certificate(inst, cert)
        return SolveResult("cp_mrv", "SOLVED" if chk.verdict == Verdict.PASS else "FAILED", cert, chk.verdict == Verdict.PASS, wall_ms + chk.check_wall_ms, chk.check_wall_ms, pk // 1024, nodes[0])
    return SolveResult("cp_mrv", "TIMEOUT" if timed_out[0] else "UNSAT", None, False, wall_ms, 0.0, pk // 1024, nodes[0])


def solve_scheduling_milp(inst: CertInstance, budget_ms: float = 2000.0) -> SolveResult:
    """HiGHS C++ time-indexed binary MILP for constrained scheduling."""
    t0 = time.perf_counter()
    n = int(inst.payload["n_jobs"])
    m_count = int(inst.payload["n_machines"])
    durs = [int(x) for x in inst.payload["durations"]]
    rels = [int(x) for x in inst.payload["releases"]]
    dls = [int(x) for x in inst.payload["deadlines"]]
    horizon = max(dls)

    var_idx: dict[tuple[int, int, int], int] = {}
    for j in range(n):
        for mach in range(m_count):
            for t in range(rels[j], dls[j] - durs[j] + 1):
                var_idx[(j, mach, t)] = len(var_idx)
    n_vars = len(var_idx)
    if n_vars == 0:
        return SolveResult("highs_milp", "UNSAT", None, False, (time.perf_counter() - t0) * 1000.0, 0.0, 0, 0)

    rows, cols, vals, lb, ub = [], [], [], [], []
    r = 0
    # Each job scheduled exactly once
    for j in range(n):
        cnt = 0
        for mach in range(m_count):
            for t in range(rels[j], dls[j] - durs[j] + 1):
                rows.append(r); cols.append(var_idx[(j, mach, t)]); vals.append(1.0); cnt += 1
        if cnt == 0:
            return SolveResult("highs_milp", "UNSAT", None, False, (time.perf_counter() - t0) * 1000.0, 0.0, 0, 0)
        lb.append(1.0); ub.append(1.0); r += 1
    # Machine capacity <= 1 at each tick
    for mach in range(m_count):
        for tick in range(horizon):
            added = False
            for j in range(n):
                for t in range(max(rels[j], tick - durs[j] + 1), min(tick, dls[j] - durs[j]) + 1):
                    idx = var_idx.get((j, mach, t))
                    if idx is not None:
                        rows.append(r); cols.append(idx); vals.append(1.0); added = True
            if added:
                lb.append(-np.inf); ub.append(1.0); r += 1
    # Precedences: sum_t (t + d_u) x_{u,m,t} <= sum_t t x_{v,m,t}
    for u, v in inst.payload["precedences"]:
        for mach in range(m_count):
            for t in range(rels[u], dls[u] - durs[u] + 1):
                rows.append(r); cols.append(var_idx[(u, mach, t)]); vals.append(float(t + durs[u]))
            for t in range(rels[v], dls[v] - durs[v] + 1):
                rows.append(r); cols.append(var_idx[(v, mach, t)]); vals.append(float(-t))
        lb.append(-np.inf); ub.append(0.0); r += 1
    # Conflicts: at each tick, at most 1 of (u, v) active across all machines
    for u, v in inst.payload["conflicts"]:
        for tick in range(horizon):
            added = False
            for j in (u, v):
                for mach in range(m_count):
                    for t in range(max(rels[j], tick - durs[j] + 1), min(tick, dls[j] - durs[j]) + 1):
                        idx = var_idx.get((j, mach, t))
                        if idx is not None:
                            rows.append(r); cols.append(idx); vals.append(1.0); added = True
            if added:
                lb.append(-np.inf); ub.append(1.0); r += 1

    A = csc_matrix((vals, (rows, cols)), shape=(r, n_vars))
    res = milp(
        c=np.zeros(n_vars),
        integrality=np.ones(n_vars),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(A, lb, ub),
        options={"time_limit": max(0.05, budget_ms / 1000.0)},
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if res.success and res.x is not None:
        cert = [[0, 0] for _ in range(n)]
        for (j, mach, t), idx in var_idx.items():
            if res.x[idx] > 0.5:
                cert[j] = [mach, t]
        chk = verify_certificate(inst, cert)
        return SolveResult("highs_milp", "SOLVED" if chk.verdict == Verdict.PASS else "FAILED", cert, chk.verdict == Verdict.PASS, wall_ms + chk.check_wall_ms, chk.check_wall_ms, 0, 1)
    return SolveResult("highs_milp", "UNSAT" if res.status == 2 else "TIMEOUT", None, False, wall_ms, 0.0, 0, 1)


# ----------------------------------------------------------------------------
# 5. Synthetic SAT Solvers (DPLL + WalkSAT + HiGHS ILP + Enum)
# ----------------------------------------------------------------------------

def solve_sat_dpll(inst: CertInstance, budget_ms: float = 2000.0) -> SolveResult:
    """DPLL with iterative unit propagation and MOM (Maximum Occurrences in Shortest Clauses)."""
    t0 = time.perf_counter()
    deadline = t0 + budget_ms / 1000.0
    n_vars = int(inst.payload["n_vars"])
    clauses = [[int(lit) for lit in cl] for cl in inst.payload["clauses"]]
    nodes = [0]
    timed_out = [False]

    def dpll(cur_clauses: list[list[int]], assign: dict[int, bool]) -> dict[int, bool] | None:
        nodes[0] += 1
        if (nodes[0] & 127) == 0 and time.perf_counter() > deadline:
            timed_out[0] = True
            return None

        # Unit propagation loop
        local_assign = dict(assign)
        while True:
            unit_lit = None
            for cl in cur_clauses:
                if len(cl) == 0:
                    return None
                if len(cl) == 1:
                    unit_lit = cl[0]
                    break
            if unit_lit is None:
                break
            var = abs(unit_lit)
            val = unit_lit > 0
            if var in local_assign:
                if local_assign[var] != val:
                    return None
            local_assign[var] = val
            new_clauses = []
            for cl in cur_clauses:
                if unit_lit in cl:
                    continue
                if -unit_lit in cl:
                    nc = [x for x in cl if x != -unit_lit]
                    if not nc:
                        return None
                    new_clauses.append(nc)
                else:
                    new_clauses.append(cl)
            cur_clauses = new_clauses

        if not cur_clauses:
            return local_assign

        # MOM heuristic: pick literal most frequent in shortest clauses
        min_len = min(len(cl) for cl in cur_clauses)
        counts: dict[int, int] = {}
        for cl in cur_clauses:
            if len(cl) == min_len:
                for lit in cl:
                    counts[lit] = counts.get(lit, 0) + 1
        best_lit = max(counts, key=lambda l: counts[l] + counts.get(-l, 0))
        if counts.get(-best_lit, 0) > counts.get(best_lit, 0):
            best_lit = -best_lit

        for try_lit in (best_lit, -best_lit):
            var = abs(try_lit)
            val = try_lit > 0
            nxt_clauses = []
            conflict = False
            for cl in cur_clauses:
                if try_lit in cl:
                    continue
                if -try_lit in cl:
                    nc = [x for x in cl if x != -try_lit]
                    if not nc:
                        conflict = True
                        break
                    nxt_clauses.append(nc)
                else:
                    nxt_clauses.append(cl)
            if not conflict:
                nxt_assign = dict(local_assign)
                nxt_assign[var] = val
                res = dpll(nxt_clauses, nxt_assign)
                if res is not None:
                    return res
                if timed_out[0]:
                    return None
        return None

    tracemalloc.start()
    sol = dpll(clauses, {})
    _, pk = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if sol is not None:
        cert = [1 if sol.get(v, False) else 0 for v in range(1, n_vars + 1)]
        chk = verify_certificate(inst, cert)
        return SolveResult("dpll_mom", "SOLVED" if chk.verdict == Verdict.PASS else "FAILED", cert, chk.verdict == Verdict.PASS, wall_ms + chk.check_wall_ms, chk.check_wall_ms, pk // 1024, nodes[0])
    return SolveResult("dpll_mom", "TIMEOUT" if timed_out[0] else "UNSAT", None, False, wall_ms, 0.0, pk // 1024, nodes[0])


def solve_sat_walksat(
    inst: CertInstance,
    budget_ms: float = 2000.0,
    *,
    init_assign: list[int] | None = None,
    seed: int = 20261215,
    noise_p: float = 0.4,
) -> SolveResult:
    """WalkSAT randomized local search (also usable as warm-started Arm G hybrid repair!)."""
    t0 = time.perf_counter()
    deadline = t0 + budget_ms / 1000.0
    rng = random.Random(seed)
    n_vars = int(inst.payload["n_vars"])
    clauses = [[int(lit) for lit in cl] for cl in inst.payload["clauses"]]
    m = len(clauses)
    # Build literal -> clause occurrence lists
    pos_occ: list[list[int]] = [[] for _ in range(n_vars)]
    neg_occ: list[list[int]] = [[] for _ in range(n_vars)]
    for ci, cl in enumerate(clauses):
        for lit in cl:
            if lit > 0:
                pos_occ[lit - 1].append(ci)
            else:
                neg_occ[-lit - 1].append(ci)

    flips = 0
    restarts = 0
    max_flips_per_restart = max(200, 10 * n_vars)
    while time.perf_counter() < deadline:
        if restarts == 0 and init_assign is not None and len(init_assign) == n_vars:
            assign = [bool(x) for x in init_assign]
        else:
            assign = [bool(rng.getrandbits(1)) for _ in range(n_vars)]
        restarts += 1
        sat_count = [0] * m
        unsat: list[int] = []
        unsat_pos = [-1] * m
        for ci, cl in enumerate(clauses):
            c = sum(1 for lit in cl if (assign[lit - 1] if lit > 0 else not assign[-lit - 1]))
            sat_count[ci] = c
            if c == 0:
                unsat_pos[ci] = len(unsat)
                unsat.append(ci)

        for _ in range(max_flips_per_restart):
            if not unsat:
                cert = [1 if b else 0 for b in assign]
                wall_ms = (time.perf_counter() - t0) * 1000.0
                chk = verify_certificate(inst, cert)
                return SolveResult(
                    "walksat",
                    "SOLVED" if chk.verdict == Verdict.PASS else "FAILED",
                    cert,
                    chk.verdict == Verdict.PASS,
                    wall_ms + chk.check_wall_ms,
                    chk.check_wall_ms,
                    0,
                    flips,
                    note=f"restarts={restarts}",
                )
            flips += 1
            if (flips & 255) == 0 and time.perf_counter() >= deadline:
                break
            ci = unsat[rng.randrange(len(unsat))]
            cl = clauses[ci]
            # Evaluate break counts for variables in clause ci
            best_v = -1
            best_break = m + 1
            zero_break = []
            for lit in cl:
                v = abs(lit) - 1
                # Flipping v breaks clauses where v is currently the ONLY satisfied literal
                occ = pos_occ[v] if assign[v] else neg_occ[v]
                brk = 0
                for oci in occ:
                    if sat_count[oci] == 1:
                        brk += 1
                if brk == 0:
                    zero_break.append(v)
                if brk < best_break:
                    best_break = brk
                    best_v = v
            if zero_break:
                pick = zero_break[rng.randrange(len(zero_break))]
            elif rng.random() < noise_p:
                pick = abs(cl[rng.randrange(len(cl))]) - 1
            else:
                pick = best_v

            # Apply flip to `pick`
            old_val = assign[pick]
            assign[pick] = not old_val
            dec_occ = pos_occ[pick] if old_val else neg_occ[pick]
            inc_occ = neg_occ[pick] if old_val else pos_occ[pick]
            for oci in dec_occ:
                sat_count[oci] -= 1
                if sat_count[oci] == 0:
                    unsat_pos[oci] = len(unsat)
                    unsat.append(oci)
            for oci in inc_occ:
                if sat_count[oci] == 0:
                    pos = unsat_pos[oci]
                    last = unsat.pop()
                    if pos < len(unsat):
                        unsat[pos] = last
                        unsat_pos[last] = pos
                    unsat_pos[oci] = -1
                sat_count[oci] += 1

    return SolveResult("walksat", "TIMEOUT", None, False, (time.perf_counter() - t0) * 1000.0, 0.0, 0, flips, note=f"restarts={restarts}")


def solve_sat_milp(inst: CertInstance, budget_ms: float = 2000.0) -> SolveResult:
    t0 = time.perf_counter()
    n_vars = int(inst.payload["n_vars"])
    clauses = inst.payload["clauses"]
    rows, cols, vals, lb, ub = [], [], [], [], []
    for ci, cl in enumerate(clauses):
        neg_cnt = 0
        for lit in cl:
            v = abs(int(lit)) - 1
            if int(lit) > 0:
                rows.append(ci); cols.append(v); vals.append(1.0)
            else:
                rows.append(ci); cols.append(v); vals.append(-1.0)
                neg_cnt += 1
        lb.append(1.0 - neg_cnt)
        ub.append(np.inf)
    A = csc_matrix((vals, (rows, cols)), shape=(len(clauses), n_vars))
    res = milp(
        c=np.zeros(n_vars),
        integrality=np.ones(n_vars),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(A, lb, ub),
        options={"time_limit": max(0.05, budget_ms / 1000.0)},
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if res.success and res.x is not None:
        cert = [int(round(v)) for v in res.x]
        chk = verify_certificate(inst, cert)
        return SolveResult("highs_milp", "SOLVED" if chk.verdict == Verdict.PASS else "FAILED", cert, chk.verdict == Verdict.PASS, wall_ms + chk.check_wall_ms, chk.check_wall_ms, 0, 1)
    return SolveResult("highs_milp", "UNSAT" if res.status == 2 else "TIMEOUT", None, False, wall_ms, 0.0, 0, 1)


def solve_sat_enum(inst: CertInstance, budget_ms: float = 500.0) -> SolveResult:
    t0 = time.perf_counter()
    deadline = t0 + budget_ms / 1000.0
    n = int(inst.payload["n_vars"])
    nodes = 0
    for mask in range(1 << n):
        nodes += 1
        if (nodes & 511) == 0 and time.perf_counter() > deadline:
            return SolveResult("verifier_enum", "TIMEOUT", None, False, (time.perf_counter() - t0) * 1000.0, 0.0, 0, nodes)
        cand = [(mask >> i) & 1 for i in range(n)]
        chk = verify_certificate(inst, cand)
        if chk.verdict == Verdict.PASS:
            return SolveResult("verifier_enum", "SOLVED", cand, True, (time.perf_counter() - t0) * 1000.0, chk.check_wall_ms, 0, nodes)
    return SolveResult("verifier_enum", "UNSAT", None, False, (time.perf_counter() - t0) * 1000.0, 0.0, 0, nodes)


# ----------------------------------------------------------------------------
# 6. Lean 4 Native Tactic Baseline
# ----------------------------------------------------------------------------

LEAN_TACTIC_PORTFOLIO = [
    "rfl",
    "decide",
    "omega",
    "simp",
    "simp [Nat.add_comm, Nat.add_assoc, Nat.mul_comm, Nat.mul_assoc]",
    "induction xs with\n| nil => rfl\n| cons a t ih => simp [ih]",
]


def solve_lean_tactics(inst: CertInstance, budget_ms: float = 5000.0) -> SolveResult:
    """Conventional Lean 4 native tactic portfolio checked by the exact same kernel checker."""
    t0 = time.perf_counter()
    deadline = t0 + budget_ms / 1000.0
    tried = 0
    for tac in LEAN_TACTIC_PORTFOLIO:
        rem_s = deadline - time.perf_counter()
        if rem_s <= 0.1:
            return SolveResult("lean_tactics", "TIMEOUT", None, False, (time.perf_counter() - t0) * 1000.0, 0.0, 0, tried)
        tried += 1
        chk = verify_certificate(inst, tac, lean_timeout_s=min(3.0, rem_s))
        if chk.verdict == Verdict.PASS:
            return SolveResult("lean_tactics", "SOLVED", tac, True, (time.perf_counter() - t0) * 1000.0, chk.check_wall_ms, 0, tried)
    return SolveResult("lean_tactics", "FAILED", None, False, (time.perf_counter() - t0) * 1000.0, 0.0, 0, tried)

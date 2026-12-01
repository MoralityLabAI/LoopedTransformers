"""LBF-20N: Expanded Exact Boundary-Factor Inference Gym.

Standard-library CPU-only research harness implementing:
- Generic exact elimination-tree calibration over arbitrary factor scopes (`Junction`)
- Exact boundary-factor inference (`BoundaryEngine`) with immutable base cache,
  bounded query LRU cache + eviction accounting, arbitrary-mask evidence, and
  full joint boundary projections (never Cartesian unary marginals)
- Graph-only automatic cutset planners (`auto_degree`, `auto_minfill`,
  `auto_profile_greedy`, `auto_adaptive` with direct C=empty candidate)
- Competitive exact comparators: actual pinned LBF-20M (`lbf20m_components`,
  `lbf20m_query_cache`), direct calibrated elimination (`direct_bag6`, `direct_bag8`),
  safe-cutoff AC+DFS (`dfs_cover`), specialized chain/ring transfer DP (`transfer_dp`),
  and boundary arms (`boundary_nocache`, `boundary_lru`, `boundary_auto`)
- OS 6 GiB memory cap enforcement (Windows Job Object / POSIX RLIMIT_AS) and
  whole-process peak RSS accounting
- All registered cohorts: exhaustive audit, 20M 62-root regression, 72-root
  dev stress (6 families x 12 roots), 36-root 4..128 scaling extrapolation,
  query-stream LRU stress (L=1/8/64/256, locality & adversarial shift), and
  graph-only automatic cutset discovery.

Development-only, zero training (`new_training_fits = 0`), zero GPU, zero paid calls.
"""
from __future__ import annotations

import argparse
import collections
import ctypes
import datetime
import functools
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
import zipfile
from dataclasses import dataclass
from pathlib import Path

# Local sibling imports (LBF-20N independent oracle + pinned LBF-20M implementation)
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from lbf20n_oracle import (  # noqa: E402
    D,
    FULL,
    OracleCap,
    brute_support,
    dfs_support_oracle,
    iter_bits,
    transfer_dp_oracle,
    validate_witness,
)
from lbf20f_csp import Case as M20Case, Solver as M20Solver  # noqa: E402
from lbf20i_scope import lift as m20_lift, project as m20_project  # noqa: E402
from lbf20m_factor import (  # noqa: E402
    Capped as M20Capped,
    Factorized as M20Factorized,
    zero as m20_zero,
)

DEFAULT_MEM_CAP_GIB = 6.0
DEFAULT_WALL_CAP_S = 5.0
BAG_CAP_DEFAULT = 6
BAG_CAP_WIDE = 8
BOUNDARY_CAP_DEFAULT = 256
SELECTOR_CAP_DEFAULT = 6
DFS_NODE_CAP = 25000
DFS_WALL_CAP_S = 0.5
PINNED_20M_ARCHIVE_SHA256 = "19cc7913b23d298f37dd6f439659a513e6b22fe16679ff49954b7cd336455b9f"


class Cap(Exception):
    """Explicit unresolved resource or structural cap (never UNSAT)."""


# ---------------------------------------------------------------------------
# OS Memory Cap Enforcement & Peak RSS Measurement
# ---------------------------------------------------------------------------

_JOB_HANDLE = None


def enforce_memory_cap(mem_cap_gib: float) -> dict:
    """Attempt OS-level process memory ceiling (6 GiB default) and report actual status."""
    cap_bytes = int(mem_cap_gib * (1024 ** 3))
    info = {
        "requested_gib": mem_cap_gib,
        "requested_bytes": cap_bytes,
        "platform": sys.platform,
        "enforced": False,
        "mechanism": "none",
        "detail": "",
    }
    if sys.platform == "win32":
        global _JOB_HANDLE
        try:
            kernel32 = ctypes.windll.kernel32
            JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
            JobObjectExtendedLimitInformation = 9

            class IO_COUNTERS(ctypes.Structure):
                _fields_ = [(f, ctypes.c_uint64) for f in (
                    "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                    "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
                )]

            class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", ctypes.c_uint32),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", ctypes.c_uint32),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", ctypes.c_uint32),
                    ("SchedulingClass", ctypes.c_uint32),
                ]

            class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                    ("IoInfo", IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            kernel32.CreateJobObjectW.restype = ctypes.c_void_p
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            job = kernel32.CreateJobObjectW(None, None)
            if not job:
                raise OSError("CreateJobObjectW failed")
            ext = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            ext.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY
            ext.ProcessMemoryLimit = cap_bytes
            ok1 = kernel32.SetInformationJobObject(
                ctypes.c_void_p(job),
                JobObjectExtendedLimitInformation,
                ctypes.byref(ext),
                ctypes.sizeof(ext),
            )
            if not ok1:
                raise OSError("SetInformationJobObject failed")
            ok2 = kernel32.AssignProcessToJobObject(
                ctypes.c_void_p(job), ctypes.c_void_p(kernel32.GetCurrentProcess())
            )
            if not ok2:
                raise OSError(f"AssignProcessToJobObject failed (err={kernel32.GetLastError()})")
            _JOB_HANDLE = job
            info["enforced"] = True
            info["mechanism"] = "win32_job_object_process_memory"
            info["detail"] = f"JOB_OBJECT_LIMIT_PROCESS_MEMORY={cap_bytes}"
        except Exception as exc:
            info["mechanism"] = "win32_job_object_failed"
            info["detail"] = str(exc)
    else:
        try:
            import resource
            soft, hard = resource.getrlimit(resource.RLIMIT_AS)
            target = cap_bytes if hard == resource.RLIM_INFINITY else min(cap_bytes, hard)
            resource.setrlimit(resource.RLIMIT_AS, (target, hard))
            info["enforced"] = True
            info["mechanism"] = "posix_rlimit_as"
            info["detail"] = f"RLIMIT_AS soft={target}"
        except Exception as exc:
            info["mechanism"] = "posix_rlimit_as_failed"
            info["detail"] = str(exc)
    return info


def process_memory_stats() -> dict:
    """Return actual current and peak process RSS / working set bytes."""
    if sys.platform == "win32":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_uint32),
                ("PageFaultCount", ctypes.c_uint32),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(kernel32.GetCurrentProcess()),
            ctypes.byref(counters),
            counters.cb,
        )
        if ok:
            return {
                "peak_rss_bytes": int(counters.PeakWorkingSetSize),
                "peak_rss_mib": round(counters.PeakWorkingSetSize / (1024 * 1024), 2),
                "current_rss_bytes": int(counters.WorkingSetSize),
                "peak_pagefile_mib": round(counters.PeakPagefileUsage / (1024 * 1024), 2),
            }
    else:
        import resource
        ru = resource.getrusage(resource.RUSAGE_SELF)
        # Linux ru_maxrss is in KiB; macOS is bytes
        mult = 1 if sys.platform == "darwin" else 1024
        peak_b = int(ru.ru_maxrss * mult)
        return {
            "peak_rss_bytes": peak_b,
            "peak_rss_mib": round(peak_b / (1024 * 1024), 2),
            "current_rss_bytes": None,
            "peak_pagefile_mib": None,
        }
    return {"peak_rss_bytes": None, "peak_rss_mib": None, "current_rss_bytes": None, "peak_pagefile_mib": None}


# ---------------------------------------------------------------------------
# Packed Bitset Operations & Generic Exact Elimination Tree (`Junction`)
# ---------------------------------------------------------------------------

def bits(m: int):
    while m:
        b = m & -m
        yield b.bit_length() - 1
        m ^= b


def code(xs) -> int:
    z = 0
    for i, x in enumerate(xs):
        z |= x << (2 * i)
    return z


def digit(x: int, i: int) -> int:
    return (x >> (2 * i)) & 3


def full(k: int) -> int:
    return (1 << (D ** k)) - 1


def pos(bag: tuple[int, ...], factor: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(bag.index(i) for i in factor)


@functools.lru_cache(maxsize=64)
def partition(k: int, p: tuple[int, ...]) -> tuple[int, ...]:
    out = [0] * (D ** len(p))
    for a in range(D ** k):
        idx = 0
        for j, pi in enumerate(p):
            idx |= ((a >> (2 * pi)) & 3) << (2 * j)
        out[idx] |= 1 << a
    return tuple(out)


@functools.lru_cache(maxsize=8192)
def lift(k: int, p: tuple[int, ...], m: int) -> int:
    if not m:
        return 0
    if m == full(len(p)):
        return full(k)
    z = 0
    ps = partition(k, p)
    for x in bits(m):
        z |= ps[x]
    return z


@functools.lru_cache(maxsize=8192)
def project(k: int, p: tuple[int, ...], m: int) -> int:
    if not m:
        return 0
    return sum(1 << i for i, b in enumerate(partition(k, p)) if b & m)


def clear_all_caches() -> None:
    lift.cache_clear()
    project.cache_clear()
    partition.cache_clear()
    m20_lift.cache_clear()
    m20_project.cache_clear()


@dataclass(frozen=True)
class Case:
    root: str
    n: int
    dom: tuple[int, ...]
    edges: tuple[tuple[int, int, tuple[int, ...]], ...]
    cut: tuple[int, ...]
    family: str
    topology: str = "general"  # "chain", "ring", or "general"
    extra_factors: tuple[tuple[tuple[int, ...], int], ...] = ()

    def valid(self, w) -> bool:
        return validate_witness(self.n, self.dom, self.edges, {}, w, self.extra_factors)

    def rel(self) -> dict[tuple[int, int], tuple[int, ...]]:
        out: dict[tuple[int, int], tuple[int, ...]] = {}
        for i, j, r in self.edges:
            out[(i, j)] = r
            out[(j, i)] = tuple(
                sum(1 << a for a in range(D) if r[a] & (1 << b)) for b in range(D)
            )
        return out

    def to_dict(self) -> dict:
        return {
            "root": self.root,
            "n": self.n,
            "dom": list(self.dom),
            "edges": [[u, v, list(r)] for u, v, r in self.edges],
            "cut": list(self.cut),
            "family": self.family,
            "topology": self.topology,
            "extra_factors": [[list(sc), m] for sc, m in self.extra_factors],
        }


def binary_mask(rows: tuple[int, ...]) -> int:
    return sum(1 << (a | (b << 2)) for a, row in enumerate(rows) for b in bits(row))


def original_factors(c: Case, vs) -> list[tuple[tuple[int, ...], int]]:
    vset = set(vs)
    fs: list[tuple[tuple[int, ...], int]] = [((i,), c.dom[i]) for i in sorted(vset)]
    for i, j, r in c.edges:
        if i in vset and j in vset:
            fs.append(((i, j), binary_mask(r)))
    for sc, mask in c.extra_factors:
        if set(sc) <= vset:
            fs.append((sc, mask))
    return fs


def eliminate_minfill(vs, scopes) -> list[tuple[int, tuple[int, ...]]]:
    """Min-fill elimination order using exact Python sets (supports arbitrary variable counts n >= 128)."""
    vlist = sorted(set(vs))
    adj: dict[int, set[int]] = {i: set() for i in vlist}
    for f in scopes:
        for i in f:
            for j in f:
                if i != j:
                    adj[i].add(j)
    rem = set(vlist)
    out = []
    while rem:
        best_v = -1
        best_key = (10**9, 10**9, 10**9)
        for i in sorted(rem):
            nb = adj[i] & rem
            deg = len(nb)
            if deg <= 1:
                fill = 0
            else:
                nb_list = tuple(nb)
                fill = 0
                for idx_a in range(deg):
                    va = nb_list[idx_a]
                    adj_va = adj[va]
                    for idx_b in range(idx_a + 1, deg):
                        if nb_list[idx_b] not in adj_va:
                            fill += 1
            key = (fill, deg, i)
            if key < best_key:
                best_key = key
                best_v = i
                if fill == 0 and deg <= 1:
                    break
        nb = adj[best_v] & rem
        bag = tuple(sorted(nb | {best_v}))
        out.append((best_v, bag))
        nb_list = tuple(nb)
        for idx_a in range(len(nb_list)):
            va = nb_list[idx_a]
            for idx_b in range(idx_a + 1, len(nb_list)):
                vb = nb_list[idx_b]
                adj[va].add(vb)
                adj[vb].add(va)
        rem.remove(best_v)
    return out


class Junction:
    """Exact calibration for arbitrary factor scopes with explicit bag cap and wall deadline."""

    def __init__(self, vs, scopes, cap: int, stats: collections.Counter, deadline: float | None = None):
        self.vs = tuple(sorted(vs))
        self.scopes = tuple(sorted(set(scopes)))
        self.st = stats
        assert all(set(f) <= set(self.vs) for f in self.scopes)
        if deadline is not None and time.perf_counter() > deadline:
            raise Cap("wall_cap")
        order = eliminate_minfill(self.vs, self.scopes)
        self.bags = tuple(b for _, b in order)
        self.owner = {v: i for i, (v, _) in enumerate(order)}
        self.maxbag = max(map(len, self.bags), default=0)
        stats["width_plans"] += 1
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

    def storage(self) -> int:
        return sum(D ** len(b) for b in self.bags)

    def send(self, loc, src: int, dst: int) -> int:
        a, b = self.bags[src], self.bags[dst]
        s = tuple(sorted(set(a) & set(b)))
        self.st["messages"] += 1
        return lift(len(b), pos(b, s), project(len(a), pos(a, s), loc[src]))

    def calibrate(self, factors, evidence=None, deadline: float | None = None):
        if deadline is not None and time.perf_counter() > deadline:
            raise Cap("wall_cap")
        self.st["calibrations"] += 1
        loc = [full(len(b)) for b in self.bags]
        for f, m in itertools.chain(factors, (((i,), m) for i, m in (evidence or {}).items())):
            if not m:
                return None
            if not f:
                continue
            i = self.home[f]
            b = self.bags[i]
            self.st["factor_lifts"] += 1
            loc[i] &= lift(len(b), pos(b, f), m)
            if not loc[i]:
                return None
        for i, p in enumerate(self.parent):
            if deadline is not None and (i & 15) == 0 and time.perf_counter() > deadline:
                raise Cap("wall_cap")
            if not loc[i]:
                return None
            if p is not None:
                loc[p] &= self.send(loc, i, p)
        for i in reversed(range(len(loc))):
            p = self.parent[i]
            if p is not None:
                loc[i] &= self.send(loc, p, i)
                assert loc[i]
        return tuple(loc)

    def marginal(self, loc, f: tuple[int, ...]) -> int:
        if loc is None:
            return 0
        if not f:
            return 1
        i = self.home[f]
        b = self.bags[i]
        return project(len(b), pos(b, f), loc[i])

    def support(self, loc) -> tuple[int, ...]:
        return tuple(self.marginal(loc, (i,)) for i in self.vs)

    def witness(self, loc) -> dict[int, int] | None:
        if loc is None:
            return None
        w: dict[int, int] = {}
        for i in reversed(range(len(self.bags))):
            b = self.bags[i]
            s = self.sep[i]
            m = loc[i]
            if s:
                m &= lift(len(b), pos(b, s), 1 << code(w[v] for v in s))
            assert m
            a = next(bits(m))
            for j, v in enumerate(b):
                z = digit(a, j)
                assert v not in w or w[v] == z
                w[v] = z
        return w


# ---------------------------------------------------------------------------
# Boundary-Factor Engine (Immutable Base Cache + Bounded Query LRU)
# ---------------------------------------------------------------------------

def residual_components(c: Case, cut=None) -> list[tuple[int, ...]]:
    cset = set(c.cut if cut is None else cut)
    left = set(range(c.n)) - cset
    adj: dict[int, list[int]] = {i: [] for i in left}
    for i, j, _ in c.edges:
        if i in adj and j in adj:
            adj[i].append(j)
            adj[j].append(i)
    for sc, _ in c.extra_factors:
        sc_res = [v for v in sc if v in adj]
        for a, b in itertools.combinations(sc_res, 2):
            adj[a].append(b)
            adj[b].append(a)
    out = []
    while left:
        r = min(left)
        left.remove(r)
        q = [r]
        for cur in q:
            for nb in adj[cur]:
                if nb in left:
                    left.remove(nb)
                    q.append(nb)
        out.append(tuple(sorted(q)))
    return out


def _component_crossing_factors(c: Case, vs: tuple[int, ...], cut_set: set[int]) -> list[tuple]:
    """Return all crossing extra_factors touching both component `vs` and `cut_set`."""
    vs_set = set(vs)
    out = []
    for idx, (sc, mask) in enumerate(c.extra_factors):
        assert len(set(sc)) == len(sc), f"Duplicate variable in factor scope {sc}"
        sc_set = set(sc)
        if (sc_set & vs_set) and (sc_set & cut_set):
            assert sc_set <= (vs_set | cut_set), (
                f"Crossing factor {sc} spans multiple disconnected residual components"
            )
            cut_pos = tuple((p, v) for p, v in enumerate(sc) if v in cut_set)
            res_pos = tuple((p, v) for p, v in enumerate(sc) if v in vs_set)
            res_scope = tuple(v for _, v in res_pos)
            out.append((idx, sc, mask, cut_pos, res_pos, res_scope))
    return out


def _condition_hyperfactor(
    mask: int,
    cut_pos: tuple[tuple[int, int], ...],
    res_pos: tuple[tuple[int, int], ...],
    assigned: dict[int, int],
) -> int:
    """Slice packed hyperfactor bitmask onto residual variables given boundary assignment."""
    out = 0
    for x in bits(mask):
        ok = True
        for p, v in cut_pos:
            if digit(x, p) != assigned[v]:
                ok = False
                break
        if not ok:
            continue
        r_idx = 0
        for j, (p, _) in enumerate(res_pos):
            r_idx |= digit(x, p) << (2 * j)
        out |= 1 << r_idx
    return out


class Component:
    """Component-local calibrated factor with immutable base cache and bounded query LRU.

    Handles both incident binary edges and arbitrary-arity crossing hyperfactors.
    Every conditioned residual factor is included in calibration and cache keys.
    """

    def __init__(
        self,
        c: Case,
        vs: tuple[int, ...],
        cut: tuple[int, ...],
        rel: dict[tuple[int, int], tuple[int, ...]],
        bag_cap: int,
        boundary_cap: int,
        lru_max: int,
        st: collections.Counter,
        deadline: float | None = None,
    ):
        self.c = c
        self.vs = vs
        self.vs_set = set(vs)
        self.st = st
        self.lru_max = lru_max
        cut_set = set(cut)
        self.crossing_factors = _component_crossing_factors(c, vs, cut_set)
        self.crossing_res_scopes = tuple(item[5] for item in self.crossing_factors)

        bnd_vars = {i for i in cut_set if any((i, j) in rel for j in vs)}
        for _, _, _, cut_pos, _, _ in self.crossing_factors:
            for _, u in cut_pos:
                bnd_vars.add(u)
        self.boundary = tuple(sorted(bnd_vars))

        self.factors = original_factors(c, vs)
        all_scopes = [f for f, _ in self.factors] + list(self.crossing_res_scopes)
        self.tree = Junction(vs, all_scopes, bag_cap, st, deadline=deadline)
        raw_count = math.prod(c.dom[v].bit_count() for v in self.boundary)
        if raw_count > boundary_cap:
            raise Cap("boundary_cap")
        self.signatures: dict[int, tuple] = {}
        self.base: dict[tuple, tuple] = {}
        self.memo: collections.OrderedDict = collections.OrderedDict()
        for a_tuple in itertools.product(*(tuple(bits(c.dom[v])) for v in self.boundary)):
            if deadline is not None and time.perf_counter() > deadline:
                raise Cap("wall_cap")
            st["boundary_rows"] += 1
            assigned = dict(zip(self.boundary, a_tuple))
            sig = []
            for v in vs:
                m = c.dom[v]
                for u, x in zip(self.boundary, a_tuple):
                    if (u, v) in rel:
                        m &= rel[(u, v)][x]
                sig.append(m)
            sig_t = tuple(sig)
            if not all(sig_t):
                continue
            cond_masks = []
            feasible_cross = True
            for _, _, mask, cut_pos, res_pos, _ in self.crossing_factors:
                cm = _condition_hyperfactor(mask, cut_pos, res_pos, assigned)
                if not cm:
                    feasible_cross = False
                    break
                cond_masks.append(cm)
            if not feasible_cross:
                continue
            ckey = (sig_t, tuple(cond_masks))
            self.signatures[code(a_tuple)] = ckey
            if ckey not in self.base:
                st["base_calibrations"] += 1
                cal_factors = self.factors + list(zip(self.crossing_res_scopes, cond_masks))
                loc = self.tree.calibrate(cal_factors, dict(zip(vs, sig_t)), deadline=deadline)
                self.base[ckey] = (loc, self.tree.support(loc))
            else:
                st["base_hits"] += 1
        st["distinct_base_signatures"] += len(self.base)

    def query(self, evidence: dict[int, int], deadline: float | None = None):
        ev = tuple((i, evidence[i]) for i in self.vs if i in evidence)
        mask = 0
        data = {}
        for a, ckey in self.signatures.items():
            sig_t, cond_masks = ckey
            loc, sup = self.base[ckey]
            if ev and loc is not None:
                k = (ckey, ev)
                if self.lru_max > 0 and k in self.memo:
                    self.st["query_hits"] += 1
                    self.memo.move_to_end(k)
                    loc, sup = self.memo[k]
                else:
                    self.st["query_misses"] += 1
                    d = dict(zip(self.vs, sig_t))
                    for i, m in ev:
                        d[i] &= m
                    cal_factors = self.factors + list(zip(self.crossing_res_scopes, cond_masks))
                    loc = self.tree.calibrate(cal_factors, d, deadline=deadline)
                    sup = self.tree.support(loc)
                    if self.lru_max > 0:
                        self.memo[k] = (loc, sup)
                        if len(self.memo) > self.lru_max:
                            self.memo.popitem(last=False)
                            self.st["query_evictions"] += 1
            if loc is not None:
                mask |= 1 << a
                data[a] = (loc, sup)
        return mask, data

    def storage(self) -> tuple[int, int]:
        tree_bits = self.tree.storage()
        base_bits = sum(loc is not None for loc, _ in self.base.values()) * tree_bits
        memo_bits = sum(loc is not None for loc, _ in self.memo.values()) * tree_bits
        return base_bits, memo_bits


def verify_factor_accounting(c: Case, cut_set: set[int], units: list[Component]) -> dict[str, int]:
    """Verify every original variable, binary edge, and extra_factor is accounted for exactly once."""
    # 1. Variables form exact partition of range(c.n)
    var_owners: list[int] = list(cut_set)
    for u in units:
        var_owners.extend(u.vs)
    assert len(var_owners) == c.n and set(var_owners) == set(range(c.n)), "Variable partition violated"

    # 2. Binary edges accounted for exactly once
    edge_counts = [0] * len(c.edges)
    cut_edges = 0
    comp_internal_edges = 0
    comp_incident_edges = 0
    for idx, (u, v, _) in enumerate(c.edges):
        if u in cut_set and v in cut_set:
            edge_counts[idx] += 1
            cut_edges += 1
        else:
            for unit in units:
                if u in unit.vs_set and v in unit.vs_set:
                    edge_counts[idx] += 1
                    comp_internal_edges += 1
                elif (u in cut_set and v in unit.vs_set) or (v in cut_set and u in unit.vs_set):
                    cvar = u if u in cut_set else v
                    assert cvar in unit.boundary, f"Incident cutset var {cvar} missing from boundary"
                    edge_counts[idx] += 1
                    comp_incident_edges += 1
    assert all(cnt == 1 for cnt in edge_counts), f"Binary edge accounting mismatch: {edge_counts}"

    # 3. Extra hyperfactors accounted for exactly once
    extra_counts = [0] * len(c.extra_factors)
    cut_extra = 0
    comp_internal_extra = 0
    comp_crossing_extra = 0
    for idx, (sc, _) in enumerate(c.extra_factors):
        sc_set = set(sc)
        if sc_set <= cut_set:
            extra_counts[idx] += 1
            cut_extra += 1
        else:
            for unit in units:
                if sc_set <= unit.vs_set:
                    extra_counts[idx] += 1
                    comp_internal_extra += 1
            for unit in units:
                for c_idx, _, _, cut_pos, _, _ in unit.crossing_factors:
                    if c_idx == idx:
                        for _, cvar in cut_pos:
                            assert cvar in unit.boundary, f"Crossing factor var {cvar} missing from boundary"
                        extra_counts[idx] += 1
                        comp_crossing_extra += 1
    assert all(cnt == 1 for cnt in extra_counts), f"Extra factor accounting mismatch: {extra_counts}"

    return {
        "cut_edges": cut_edges,
        "comp_internal_edges": comp_internal_edges,
        "comp_incident_edges": comp_incident_edges,
        "cut_extra_factors": cut_extra,
        "comp_internal_extra_factors": comp_internal_extra,
        "comp_crossing_extra_factors": comp_crossing_extra,
    }


class BoundaryEngine:
    """Exact boundary-factor inference engine with arbitrary-mask support & bounded query LRU."""

    def __init__(
        self,
        c: Case,
        st: collections.Counter,
        *,
        cut: tuple[int, ...] | None = None,
        bag_cap: int = BAG_CAP_DEFAULT,
        boundary_cap: int = BOUNDARY_CAP_DEFAULT,
        selector_cap: int = SELECTOR_CAP_DEFAULT,
        lru_max: int = 64,
        deadline: float | None = None,
    ):
        self.c = c
        self.cut = tuple(c.cut if cut is None else cut)
        self.cut_set = set(self.cut)
        self.st = st
        rel = c.rel()
        self.units = [
            Component(c, vs, self.cut, rel, bag_cap, boundary_cap, lru_max, st, deadline=deadline)
            for vs in residual_components(c, self.cut)
        ]
        self.accounting = verify_factor_accounting(c, self.cut_set, self.units)
        self.cut_factors = original_factors(c, self.cut)
        try:
            self.tree = Junction(
                self.cut,
                [f for f, _ in self.cut_factors] + [u.boundary for u in self.units],
                selector_cap,
                st,
                deadline=deadline,
            )
        except Cap as exc:
            if str(exc) == "bag_cap":
                raise Cap("selector_cap") from exc
            raise
        st["selector_bag_max"] = self.tree.maxbag
        st["component_count"] = len(self.units)

    def answer(self, evidence: dict[int, int], witness: bool = False, deadline: float | None = None):
        c = self.c
        out = [0] * c.n
        # Immediate contradiction check if any evidence mask is empty or disjoint from original domain
        for i, m in evidence.items():
            if not (m & c.dom[i]):
                return tuple(out), None
        results = [u.query(evidence, deadline=deadline) for u in self.units]
        fs = self.cut_factors + [(u.boundary, m) for u, (m, _) in zip(self.units, results)]
        cut_ev = {i: m for i, m in evidence.items() if i in self.cut_set}
        loc = self.tree.calibrate(fs, cut_ev, deadline=deadline)
        if loc is None:
            return tuple(out), None
        for i, m in zip(self.tree.vs, self.tree.support(loc)):
            out[i] = m
        for u, (_, data) in zip(self.units, results):
            allowed = self.tree.marginal(loc, u.boundary)
            for a in bits(allowed):
                self.st["supported_boundary_rows"] += 1
                for i, m in zip(u.vs, data[a][1]):
                    out[i] |= m
        ans = tuple(out)
        if not witness:
            return ans, None
        w = self.tree.witness(loc)
        assert w is not None
        for u, (_, data) in zip(self.units, results):
            a = code(w[i] for i in u.boundary)
            w.update(u.tree.witness(data[a][0]))
        v = tuple(w[i] for i in range(c.n))
        assert validate_witness(c.n, c.dom, c.edges, evidence, v, c.extra_factors)
        return ans, v

    def storage_breakdown(self) -> dict[str, int]:
        pairs = [u.storage() for u in self.units]
        base_b = sum(x for x, _ in pairs)
        memo_b = sum(y for _, y in pairs)
        sel_b = self.tree.storage()
        return {
            "base_bag_bits": base_b,
            "query_bag_bits": memo_b,
            "selector_bag_bits": sel_b,
            "total_nominal_bits": base_b + memo_b + sel_b,
        }


class DirectEngine:
    """Direct exact generic elimination over the full original CSP (no cutset needed)."""

    def __init__(self, c: Case, st: collections.Counter, bag_cap: int, deadline: float | None = None):
        self.c = c
        self.fs = original_factors(c, range(c.n))
        self.tree = Junction(range(c.n), [f for f, _ in self.fs], bag_cap, st, deadline=deadline)

    def answer(self, evidence: dict[int, int], witness: bool = False, deadline: float | None = None):
        loc = self.tree.calibrate(self.fs, evidence, deadline=deadline)
        sup = self.tree.support(loc)
        if loc is None or not witness:
            return sup, None
        w = self.tree.witness(loc)
        assert w is not None
        v = tuple(w[i] for i in range(self.c.n))
        assert validate_witness(self.c.n, self.c.dom, self.c.edges, evidence, v, self.c.extra_factors)
        return sup, v

    def storage_breakdown(self) -> dict[str, int]:
        b = self.tree.storage()
        return {"base_bag_bits": b, "query_bag_bits": 0, "selector_bag_bits": 0, "total_nominal_bits": b}


class TransferDPArm:
    """Specialized exact chain/ring forward-backward transfer DP comparator (with local Junction components)."""

    def __init__(self, c: Case, st: collections.Counter, bag_cap: int = BAG_CAP_DEFAULT, deadline: float | None = None):
        if c.topology not in ("chain", "ring") or not c.cut or c.extra_factors:
            raise Cap("unsupported_topology")
        self.c = c
        self.st = st
        self.cut = c.cut
        self.k = len(c.cut)
        self.is_ring = c.topology == "ring"
        self.pos_of = {v: idx for idx, v in enumerate(self.cut)}
        cut_set = set(self.cut)
        rel = c.rel()

        self.edge_pair: dict[tuple[int, int], tuple[int, ...]] = {}
        for u, v, rows in c.edges:
            if u in cut_set and v in cut_set:
                pu, pv = self.pos_of[u], self.pos_of[v]
                if pv == pu + 1:
                    self.edge_pair[(pu, pv)] = rows
                elif pu == pv + 1:
                    self.edge_pair[(pv, pu)] = rel[(v, u)]
                elif self.is_ring and ((pu == self.k - 1 and pv == 0) or (pu == 0 and pv == self.k - 1)):
                    self.edge_pair[(self.k - 1, 0)] = rel[(self.cut[self.k - 1], self.cut[0])]
                else:
                    raise Cap("unsupported_topology")

        self.unary_units: list[list[Component]] = [[] for _ in range(self.k)]
        self.pair_units: dict[tuple[int, int], list[tuple[Component, tuple[int, int]]]] = collections.defaultdict(list)
        self.disc_units: list[Component] = []
        self.all_units: list[Component] = []

        for vs in residual_components(c, self.cut):
            b_pos = sorted({self.pos_of[u] for u in self.cut if any((u, v) in rel for v in vs)})
            if len(b_pos) > 2:
                raise Cap("unsupported_topology")
            comp = Component(c, vs, self.cut, rel, bag_cap, BOUNDARY_CAP_DEFAULT, 64, st, deadline=deadline)
            self.all_units.append(comp)
            if len(b_pos) == 0:
                self.disc_units.append(comp)
            elif len(b_pos) == 1:
                self.unary_units[b_pos[0]].append(comp)
            else:
                p0, p1 = b_pos
                if p1 == p0 + 1:
                    self.pair_units[(p0, p1)].append((comp, (self.cut[p0], self.cut[p1])))
                elif self.is_ring and p0 == 0 and p1 == self.k - 1:
                    self.pair_units[(self.k - 1, 0)].append((comp, (self.cut[self.k - 1], self.cut[0])))
                else:
                    raise Cap("unsupported_topology")

    def answer(self, evidence: dict[int, int], witness: bool = False, deadline: float | None = None):
        c = self.c
        k = self.k
        out = [0] * c.n
        for i, m in evidence.items():
            if not (m & c.dom[i]):
                return tuple(out), None

        # Disconnected components
        disc_res = []
        for u in self.disc_units:
            mask, data = u.query(evidence, deadline=deadline)
            if not (mask & 1):
                return tuple(out), None
            disc_res.append((u, data))

        # Unary selector components
        node_ok = [c.dom[self.cut[t]] & evidence.get(self.cut[t], FULL) for t in range(k)]
        unary_res: list[list[tuple[Component, dict]]] = [[] for _ in range(k)]
        for t in range(k):
            for u in self.unary_units[t]:
                mask, data = u.query(evidence, deadline=deadline)
                node_ok[t] &= mask
                unary_res[t].append((u, data))
            if not node_ok[t]:
                return tuple(out), None

        # Pair transitions
        def build_trans(p0: int, p1: int):
            rows = list(self.edge_pair.get((p0, p1), (FULL, FULL, FULL, FULL)))
            for a0 in range(D):
                rows[a0] = (rows[a0] & node_ok[p1]) if (node_ok[p0] & (1 << a0)) else 0
            unit_data = []
            for u, (var0, var1) in self.pair_units.get((p0, p1), []):
                mask, data = u.query(evidence, deadline=deadline)
                # Map component boundary order (sorted variable IDs) to (var0, var1)
                swapped = u.boundary == (var1, var0)
                for a0 in bits(node_ok[p0]):
                    allowed_a1 = 0
                    for a1 in bits(rows[a0]):
                        idx = (a1 | (a0 << 2)) if swapped else (a0 | (a1 << 2))
                        if mask & (1 << idx):
                            allowed_a1 |= 1 << a1
                    rows[a0] &= allowed_a1
                unit_data.append((u, swapped, data))
            return tuple(rows), unit_data

        trans_rows = []
        trans_data = []
        for t in range(k - 1):
            r, d = build_trans(t, t + 1)
            trans_rows.append(r)
            trans_data.append(d)
        wrap_rows, wrap_data = (build_trans(k - 1, 0) if (self.is_ring and k >= 3) else (None, []))

        s0_choices = list(bits(node_ok[0])) if (self.is_ring and k >= 3) else [None]
        cut_sup = [0] * k
        pair_sup = [set() for _ in range(k - 1)]
        wrap_sup = set()
        witness_path = None

        for fixed_s0 in s0_choices:
            fwd = [0] * k
            fwd[0] = (1 << fixed_s0) if fixed_s0 is not None else node_ok[0]
            for t in range(k - 1):
                nxt = 0
                rows = trans_rows[t]
                for a0 in bits(fwd[t]):
                    nxt |= rows[a0]
                fwd[t + 1] = nxt & node_ok[t + 1]
                self.st["messages"] += 1
                if not fwd[t + 1]:
                    break
            bwd = [0] * k
            if fixed_s0 is not None and wrap_rows is not None:
                end_m = 0
                for ak in bits(fwd[k - 1]):
                    if wrap_rows[ak] & (1 << fixed_s0):
                        end_m |= 1 << ak
                bwd[k - 1] = end_m
            else:
                bwd[k - 1] = fwd[k - 1]
            if not bwd[k - 1]:
                continue
            for t in reversed(range(k - 1)):
                rows = trans_rows[t]
                prev = 0
                for a0 in bits(fwd[t]):
                    if rows[a0] & bwd[t + 1]:
                        prev |= 1 << a0
                bwd[t] = prev
                self.st["messages"] += 1
            for t in range(k):
                cut_sup[t] |= fwd[t] & bwd[t]
            for t in range(k - 1):
                rows = trans_rows[t]
                for a0 in bits(fwd[t] & bwd[t]):
                    for a1 in bits(rows[a0] & bwd[t + 1]):
                        pair_sup[t].add((a0, a1))
            if fixed_s0 is not None and wrap_rows is not None:
                for ak in bits(fwd[k - 1] & bwd[k - 1]):
                    if wrap_rows[ak] & (1 << fixed_s0):
                        wrap_sup.add((ak, fixed_s0))
            if witness and witness_path is None:
                path = [0] * k
                path[0] = fixed_s0 if fixed_s0 is not None else next(bits(fwd[0] & bwd[0]))
                for t in range(k - 1):
                    path[t + 1] = next(bits(trans_rows[t][path[t]] & bwd[t + 1]))
                witness_path = path

        if not any(cut_sup):
            return tuple(out), None

        for t in range(k):
            out[self.cut[t]] = cut_sup[t]
            for u, data in unary_res[t]:
                for a in bits(cut_sup[t]):
                    for v, m in zip(u.vs, data[a][1]):
                        out[v] |= m
        for t in range(k - 1):
            for u, swapped, data in trans_data[t]:
                for a0, a1 in pair_sup[t]:
                    idx = (a1 | (a0 << 2)) if swapped else (a0 | (a1 << 2))
                    for v, m in zip(u.vs, data[idx][1]):
                        out[v] |= m
        if self.is_ring and k >= 3:
            for u, swapped, data in wrap_data:
                for ak, a0 in wrap_sup:
                    idx = (a0 | (ak << 2)) if swapped else (ak | (a0 << 2))
                    for v, m in zip(u.vs, data[idx][1]):
                        out[v] |= m
        for u, data in disc_res:
            for v, m in zip(u.vs, data[0][1]):
                out[v] |= m

        ans = tuple(out)
        if not witness:
            return ans, None
        assert witness_path is not None
        w: dict[int, int] = {self.cut[t]: witness_path[t] for t in range(k)}
        for t in range(k):
            for u, data in unary_res[t]:
                w.update(u.tree.witness(data[witness_path[t]][0]))
        for t in range(k - 1):
            a0, a1 = witness_path[t], witness_path[t + 1]
            for u, swapped, data in trans_data[t]:
                idx = (a1 | (a0 << 2)) if swapped else (a0 | (a1 << 2))
                w.update(u.tree.witness(data[idx][0]))
        if self.is_ring and k >= 3:
            ak, a0 = witness_path[k - 1], witness_path[0]
            for u, swapped, data in wrap_data:
                idx = (a0 | (ak << 2)) if swapped else (ak | (a0 << 2))
                w.update(u.tree.witness(data[idx][0]))
        for u, data in disc_res:
            w.update(u.tree.witness(data[0][0]))
        v_tup = tuple(w[i] for i in range(c.n))
        assert validate_witness(c.n, c.dom, c.edges, evidence, v_tup, c.extra_factors)
        return ans, v_tup

    def storage_breakdown(self) -> dict[str, int]:
        pairs = [u.storage() for u in self.all_units]
        base_b = sum(x for x, _ in pairs)
        memo_b = sum(y for _, y in pairs)
        return {"base_bag_bits": base_b, "query_bag_bits": memo_b, "selector_bag_bits": 0, "total_nominal_bits": base_b + memo_b}


# ---------------------------------------------------------------------------
# Graph-Only Automatic Cutset Discovery Planners
# ---------------------------------------------------------------------------

def _graph_width(vs, scopes) -> int:
    if not vs:
        return 0
    order = eliminate_minfill(vs, scopes)
    return max((len(b) for _, b in order), default=0)


def _residual_scopes(c: Case, vs: tuple[int, ...], cut_set: set[int]) -> list[tuple[int, ...]]:
    fs = [f for f, _ in original_factors(c, vs)]
    for item in _component_crossing_factors(c, vs, cut_set):
        fs.append(item[5])
    return fs


def _evaluate_cut_plan(
    c: Case,
    cut: tuple[int, ...],
    rel: dict[tuple[int, int], tuple[int, ...]],
    bag_cap: int,
    boundary_cap: int,
    selector_cap: int,
    expected_queries: int = 8,
) -> dict | None:
    """Structurally evaluate a candidate cutset (including C=empty direct plan) without oracle."""
    cut_t = tuple(sorted(set(cut)))
    cut_set = set(cut_t)
    comps = residual_components(c, cut_t)
    total_local_cost = 0
    comp_boundaries = []
    max_res_bag = 0
    for vs in comps:
        crossing = _component_crossing_factors(c, vs, cut_set)
        fs = [f for f, _ in original_factors(c, vs)] + [item[5] for item in crossing]
        order = eliminate_minfill(vs, fs)
        mb = max((len(b) for _, b in order), default=0)
        if mb > bag_cap:
            return None
        max_res_bag = max(max_res_bag, mb)
        bag_storage = sum(D ** len(b) for _, b in order)
        bnd_vars = {i for i in cut_set if any((i, j) in rel for j in vs)}
        for _, _, _, cut_pos, _, _ in crossing:
            for _, u in cut_pos:
                bnd_vars.add(u)
        bnd = tuple(sorted(bnd_vars))
        raw_b = math.prod(c.dom[v].bit_count() for v in bnd)
        if raw_b > boundary_cap:
            return None
        # Count distinct local boundary signatures (including conditioned crossing hyperfactors)
        sigs = set()
        for a_tuple in itertools.product(*(tuple(bits(c.dom[v])) for v in bnd)):
            assigned = dict(zip(bnd, a_tuple))
            sig = []
            for v in vs:
                m = c.dom[v]
                for u, x in zip(bnd, a_tuple):
                    if (u, v) in rel:
                        m &= rel[(u, v)][x]
                sig.append(m)
            if not all(sig):
                continue
            cond_masks = []
            ok = True
            for _, _, mask, cut_pos, res_pos, _ in crossing:
                cm = _condition_hyperfactor(mask, cut_pos, res_pos, assigned)
                if not cm:
                    ok = False
                    break
                cond_masks.append(cm)
            if ok:
                sigs.add((tuple(sig), tuple(cond_masks)))
        distinct_sigs = max(1, len(sigs))
        total_local_cost += distinct_sigs * bag_storage
        comp_boundaries.append(bnd)

    cut_scopes = [f for f, _ in original_factors(c, cut_t)] + comp_boundaries
    sel_order = eliminate_minfill(cut_t, cut_scopes) if cut_t else []
    sel_max_bag = max((len(b) for _, b in sel_order), default=0)
    if sel_max_bag > selector_cap:
        return None
    sel_storage = sum(D ** len(b) for _, b in sel_order)
    score = total_local_cost + sel_storage + expected_queries * sel_storage
    return {
        "cut": cut_t,
        "cut_size": len(cut_t),
        "components": len(comps),
        "max_res_bag": max_res_bag,
        "sel_max_bag": sel_max_bag,
        "local_cost": total_local_cost,
        "selector_cost": sel_storage,
        "score": score,
    }


def _greedy_cut_candidate(
    c: Case,
    strategy: str,
    bag_cap: int,
    boundary_cap: int,
    selector_cap: int,
    max_cut: int | None = None,
) -> tuple[int, ...] | None:
    """Graph-only greedy cutset discovery ('degree', 'minfill', or 'profile_greedy')."""
    rel = c.rel()
    adj: dict[int, set[int]] = {i: set() for i in range(c.n)}
    for u, v, _ in c.edges:
        adj[u].add(v)
        adj[v].add(u)
    for sc, _ in c.extra_factors:
        for u, v in itertools.combinations(sc, 2):
            adj[u].add(v)
            adj[v].add(u)
    limit = min(c.n, max_cut if max_cut is not None else max(12, c.n // 2))
    cut: list[int] = []
    # Check empty cut first
    if _evaluate_cut_plan(c, (), rel, bag_cap, boundary_cap, selector_cap) is not None:
        return ()

    for _ in range(limit):
        cut_set = set(cut)
        comps = residual_components(c, cut_set)
        # Find widest residual component
        wide_comp = None
        wide_bag_vars = None
        worst_w = 0
        for vs in comps:
            fs = _residual_scopes(c, vs, cut_set)
            order = eliminate_minfill(vs, fs)
            mb = max((len(b) for _, b in order), default=0)
            if mb > worst_w:
                worst_w = mb
                wide_comp = vs
                wide_bag_vars = max((b for _, b in order), key=len, default=())
        if worst_w <= bag_cap:
            if _evaluate_cut_plan(c, tuple(cut), rel, bag_cap, boundary_cap, selector_cap) is not None:
                return tuple(sorted(cut))
            return None
        assert wide_comp is not None and wide_bag_vars is not None
        candidates = list(wide_bag_vars) if strategy in ("minfill", "profile_greedy") else list(wide_comp)
        rem_set = set(wide_comp)
        if strategy == "degree":
            pick = max(candidates, key=lambda v: (len(adj[v] & rem_set), -c.dom[v].bit_count(), -v))
        elif strategy == "minfill":
            def mf_score(v: int):
                sub = tuple(x for x in wide_comp if x != v)
                w = _graph_width(sub, _residual_scopes(c, sub, cut_set | {v}))
                return (w, -len(adj[v] & rem_set), c.dom[v].bit_count(), v)
            pick = min(candidates, key=mf_score)
        else:  # profile_greedy
            def pg_score(v: int):
                sub = tuple(x for x in wide_comp if x != v)
                w = _graph_width(sub, _residual_scopes(c, sub, cut_set | {v}))
                n_comps = len(residual_components(c, cut_set | {v}))
                nbs = sorted(adj[v] & rem_set)
                profs = {tuple(rel[(v, nb)][a] if (v, nb) in rel else FULL for nb in nbs) for a in bits(c.dom[v])}
                return (w, -n_comps, len(profs), c.dom[v].bit_count(), v)
            pick = min(candidates, key=pg_score)
        cut.append(pick)
        if _evaluate_cut_plan(c, tuple(cut), rel, bag_cap, boundary_cap, selector_cap) is not None:
            return tuple(sorted(cut))
    return None


def discover_cutset(
    c: Case,
    planner: str,
    bag_cap: int = BAG_CAP_DEFAULT,
    boundary_cap: int = BOUNDARY_CAP_DEFAULT,
    selector_cap: int = SELECTOR_CAP_DEFAULT,
    expected_queries: int = 8,
) -> dict:
    """Run a graph-only planner and return chosen cutset, planning time, and diagnostics."""
    t0 = time.perf_counter()
    rel = c.rel()
    if planner in ("auto_degree", "auto_minfill", "auto_profile_greedy"):
        strat = planner.removeprefix("auto_")
        cand = _greedy_cut_candidate(c, strat, bag_cap, boundary_cap, selector_cap)
        ev = _evaluate_cut_plan(c, cand, rel, bag_cap, boundary_cap, selector_cap, expected_queries) if cand is not None else None
        elapsed = time.perf_counter() - t0
        return {
            "planner": planner,
            "plan_seconds": elapsed,
            "found": ev is not None,
            "chosen_strategy": strat if ev is not None else None,
            "plan": ev,
        }

    # auto_adaptive: evaluate direct C=empty + degree + minfill + profile_greedy; pick lowest score
    evaluated = []
    direct_ev = _evaluate_cut_plan(c, (), rel, bag_cap, boundary_cap, selector_cap, expected_queries)
    if direct_ev is not None:
        evaluated.append(("direct_empty_cut", direct_ev))
    seen_cuts = {()}
    for strat in ("degree", "minfill", "profile_greedy"):
        cand = _greedy_cut_candidate(c, strat, bag_cap, boundary_cap, selector_cap)
        if cand is not None and cand not in seen_cuts:
            seen_cuts.add(cand)
            ev = _evaluate_cut_plan(c, cand, rel, bag_cap, boundary_cap, selector_cap, expected_queries)
            if ev is not None:
                evaluated.append((strat, ev))
    elapsed = time.perf_counter() - t0
    if not evaluated:
        return {"planner": "auto_adaptive", "plan_seconds": elapsed, "found": False, "chosen_strategy": None, "plan": None}
    best_strat, best_ev = min(evaluated, key=lambda pair: (pair[1]["score"], pair[1]["cut_size"], pair[0]))
    return {
        "planner": "auto_adaptive",
        "plan_seconds": elapsed,
        "found": True,
        "chosen_strategy": best_strat,
        "candidates_feasible": len(evaluated),
        "plan": best_ev,
    }


# ---------------------------------------------------------------------------
# Pinned LBF-20M Adapter & Safe-Cutoff DFS Comparator
# ---------------------------------------------------------------------------

def run_lbf20m_arm(
    c: Case,
    qs: list[dict[int, int]],
    mode: str,
    deadline: float,
) -> dict:
    """Execute actual pinned LBF-20M Factorized engine from lbf20m_factor.py."""
    if c.extra_factors:
        return {"status": "cap", "reason": "lbf20m_nonbinary_factor", "setup_s": 0.0, "query_s": 0.0, "answers": [], "storage": {}, "stats": {}}
    # 20M interface only accepts singleton masks
    for q in qs:
        for m in q.values():
            if m.bit_count() != 1:
                return {"status": "cap", "reason": "lbf20m_non_singleton_mask", "setup_s": 0.0, "query_s": 0.0, "answers": [], "storage": {}, "stats": {}}
    clear_all_caches()
    st = collections.Counter()
    t0 = time.perf_counter()
    mc = M20Case(c.root, c.family, c.n, c.dom, c.edges)
    solver = M20Solver(mc)
    ac = solver.ac(mc.domains)
    dom = ac if ac is not None else m20_zero(mc)
    try:
        if time.perf_counter() > deadline:
            raise M20Capped("wall_cap")
        engine = None if not all(dom) else M20Factorized(mc, dom, c.cut, mode, st)
    except M20Capped as exc:
        sec = time.perf_counter() - t0
        return {"status": "cap", "reason": str(exc), "setup_s": sec, "query_s": 0.0, "answers": [], "storage": {}, "stats": dict(st)}
    setup_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    answers = []
    for q in qs:
        if time.perf_counter() > deadline:
            return {"status": "cap", "reason": "wall_cap", "setup_s": setup_s, "query_s": time.perf_counter() - t1, "answers": [], "storage": {}, "stats": dict(st)}
        if engine is None:
            answers.append(m20_zero(mc))
        else:
            answers.append(engine.answer(q))
    query_s = time.perf_counter() - t1
    bb, qb = engine.storage() if engine is not None else (0, 0)
    # Witness verification outside timed queries
    if engine is not None:
        for q, want in zip(qs, answers):
            got, w = engine.answer(q, with_witness=True)
            assert got == want
            if any(want):
                assert validate_witness(c.n, c.dom, c.edges, q, w)
            else:
                assert w is None
    return {
        "status": "exact",
        "reason": "",
        "setup_s": setup_s,
        "query_s": query_s,
        "answers": answers,
        "storage": {"base_bag_bits": bb, "query_bag_bits": qb, "selector_bag_bits": 0, "total_nominal_bits": bb + qb},
        "stats": dict(st),
    }


def run_dfs_arm(c: Case, qs: list[dict[int, int]], node_cap: int = DFS_NODE_CAP, wall_cap_s: float = DFS_WALL_CAP_S) -> dict:
    """Complete AC+DFS witness-cover arm with explicit safe cutoff."""
    t0 = time.perf_counter()
    answers = []
    deadline = t0 + wall_cap_s
    for q in qs:
        rem_wall = max(0.001, deadline - time.perf_counter())
        try:
            ans = dfs_support_oracle(c.n, c.dom, c.edges, q, c.extra_factors, node_cap=node_cap, wall_cap_s=rem_wall)
        except OracleCap:
            return {
                "status": "cap",
                "reason": "dfs_cutoff",
                "setup_s": 0.0,
                "query_s": time.perf_counter() - t0,
                "answers": [],
                "storage": {"base_bag_bits": 0, "query_bag_bits": 0, "selector_bag_bits": 0, "total_nominal_bits": 0},
                "stats": {},
            }
        answers.append(ans)
    query_s = time.perf_counter() - t0
    return {
        "status": "exact",
        "reason": "",
        "setup_s": 0.0,
        "query_s": query_s,
        "answers": answers,
        "storage": {"base_bag_bits": 0, "query_bag_bits": 0, "selector_bag_bits": 0, "total_nominal_bits": 0},
        "stats": {},
    }


# ---------------------------------------------------------------------------
# Frozen Benchmark Generators (Split by Lineage)
# ---------------------------------------------------------------------------

def _relabel_case(
    root: str,
    family: str,
    n: int,
    raw_dom: tuple[int, ...],
    raw_edges: list[tuple[int, int, tuple[int, ...]]],
    raw_cut: tuple[int, ...],
    rng: random.Random,
    topology: str = "general",
) -> Case:
    perm = rng.sample(range(n), n)
    vperm = [rng.sample(range(D), D) for _ in range(n)]
    dom = [0] * n
    for u in range(n):
        m = 0
        for a in bits(raw_dom[u]):
            m |= 1 << vperm[u][a]
        dom[perm[u]] = m
    edges = []
    for u, v, rows in raw_edges:
        rr = [0] * D
        for a in range(D):
            for b in bits(rows[a]):
                rr[vperm[u][a]] |= 1 << vperm[v][b]
        x, y = perm[u], perm[v]
        if x > y:
            x, y = y, x
            rr = [sum(1 << a for a in range(D) if rr[a] & (1 << b)) for b in range(D)]
        edges.append((x, y, tuple(rr)))
    return Case(root, n, tuple(dom), tuple(sorted(edges)), tuple(perm[u] for u in raw_cut), family, topology=topology)


def _standard_queries(c: Case, rng: random.Random) -> list[dict[int, int]]:
    """Public query suite mixing empty, singleton, joint, multi-value mask, and repeated queries."""
    cut = c.cut
    res = [v for v in range(c.n) if v not in set(cut)]
    u0 = cut[0] if cut else 0
    u1 = cut[-1] if cut else c.n - 1
    r0 = res[0] if res else (1 if c.n > 1 else 0)
    r1 = res[-1] if len(res) > 1 else r0
    vals_u0 = list(bits(c.dom[u0]))
    vals_u1 = list(bits(c.dom[u1]))
    vals_r0 = list(bits(c.dom[r0]))
    vals_r1 = list(bits(c.dom[r1]))
    a0 = vals_u0[0]
    a1 = vals_u0[-1]
    b0 = vals_u1[-1]
    x0 = vals_r0[0]
    x1 = vals_r0[-1]
    y0 = vals_r1[0]
    qs = [
        {},
        {u0: 1 << a0},
        {u0: 1 << a1},
        {u1: 1 << b0},
        {r0: 1 << x0},
        {r0: 1 << x1},
        {u0: 1 << a0, u1: 1 << b0},
        {u0: 1 << a0, r0: 1 << x0},
        {r0: 1 << x0, r1: 1 << y0},
        {u0: (1 << a0) | (1 << a1), r0: (1 << x0) | (1 << x1)},  # non-singleton multi-value mask
        {u0: 1 << a0, r0: 1 << x0},  # exact repeated query
    ]
    return qs


def _singleton_only_queries(c: Case) -> list[dict[int, int]]:
    """Singleton-only query suite compatible with pinned LBF-20M interface."""
    cut = c.cut
    res = [v for v in range(c.n) if v not in set(cut)]
    u0 = cut[0] if cut else 0
    u1 = cut[-1] if cut else c.n - 1
    r0 = res[0] if res else (1 if c.n > 1 else 0)
    a0 = list(bits(c.dom[u0]))[0]
    a1 = list(bits(c.dom[u0]))[-1]
    b0 = list(bits(c.dom[u1]))[-1]
    x0 = list(bits(c.dom[r0]))[0]
    x1 = list(bits(c.dom[r0]))[-1]
    return [
        {},
        {u0: 1 << a0},
        {u0: 1 << a1},
        {u1: 1 << b0},
        {r0: 1 << x0},
        {r0: 1 << x1},
        {u0: 1 << a0, u1: 1 << b0},
        {u0: 1 << a0, r0: 1 << x0},
    ]


def generate_dev_stress_cohort(roots_per_family: int = 12) -> list[tuple[Case, list[dict[int, int]]]]:
    """Bounded development tier (6 families x 12 independent roots = 72 roots)."""
    cases: list[tuple[Case, list[dict[int, int]]]] = []

    # 1. block6_overlap12: 6-var residual clique blocks, overlapping boundaries size 1..2
    for idx in range(roots_per_family):
        rng = random.Random(2026120210 + idx)
        k = 6
        blocks = k - 1
        n = k + 6 * blocks
        es = [(i, i + 1, (15, 15, 15, 7)) for i in range(k - 1)]
        for b in range(blocks):
            vs = range(k + 6 * b, k + 6 * (b + 1))
            es.extend((u, v, (15, 15, 15, 7)) for u, v in itertools.combinations(vs, 2))
            es.extend((b, v, (7, 7, 14, 14)) for v in vs)
            if b % 2 == 0:
                es.extend((b + 1, v, (11, 11, 13, 13)) for v in vs)
        c = _relabel_case(f"dev_b6ov12_{idx:02d}", "block6_overlap12", n, (FULL,) * n, es, tuple(range(k)), rng, topology="chain")
        cases.append((c, _singleton_only_queries(c)))

    # 2. block6_mixed_b1_4: 6-var residual blocks, mixed overlapping boundaries sizes 1..4 (up to 4^4=256)
    for idx in range(roots_per_family):
        rng = random.Random(2026120220 + idx)
        k = 5
        blocks = 4  # boundary sizes 1, 2, 3, 4!
        n = k + 6 * blocks
        es = [(i, i + 1, (15, 13, 11, 7)) for i in range(k - 1)]
        boundary_sets = [(0,), (0, 1), (1, 2, 3), (1, 2, 3, 4)]
        for b, bset in enumerate(boundary_sets):
            vs = range(k + 6 * b, k + 6 * (b + 1))
            es.extend((u, v, (15, 15, 15, 7)) for u, v in itertools.combinations(vs, 2))
            for bi, s in enumerate(bset):
                rel_r = ((7, 7, 14, 14), (11, 11, 13, 13), (13, 7, 14, 11), (14, 13, 11, 7))[bi]
                es.extend((s, v, rel_r) for v in vs)
        c = _relabel_case(f"dev_b6mix_{idx:02d}", "block6_mixed_b1_4", n, (FULL,) * n, es, tuple(range(k)), rng)
        cases.append((c, _standard_queries(c, rng)))

    # 3. cyclic_selectors: cyclic ring+chord selector graph (tw=2) with 6-var residual blocks & non-rectangular feasibility
    for idx in range(roots_per_family):
        rng = random.Random(2026120230 + idx)
        k = 6
        n = k + 6 * k
        # Ring + one chord (0, 3) => cyclic 2-tree, treewidth 2 (selector maxbag <= 3)
        es = [(i, (i + 1) % k, (6, 12, 9, 3)) for i in range(k)]
        es.append((0, 3, (15, 14, 13, 11)))
        for b in range(k):
            vs = range(k + 6 * b, k + 6 * (b + 1))
            es.extend((u, v, (15, 15, 15, 7)) for u, v in itertools.combinations(vs, 2))
            es.extend((b, v, (7, 14, 13, 11)) for v in vs)
            es.extend(((b + 1) % k, v, (14, 11, 7, 13)) for v in vs)
        c = _relabel_case(f"dev_cyclic_{idx:02d}", "cyclic_selectors", n, (FULL,) * n, es, tuple(range(k)), rng)
        cases.append((c, _singleton_only_queries(c)))

    # 4. hub_long_range: hub selector + long-range selector chords + 4-var residual blocks
    for idx in range(roots_per_family):
        rng = random.Random(2026120240 + idx)
        k = 6
        n = k + 4 * (k - 1)
        # Hub 0 connected to all selectors + path 1..5 => selector treewidth 2
        es = [(0, i, (14, 13, 11, 7)) for i in range(1, k)]
        es.extend((i, i + 1, (15, 15, 13, 11)) for i in range(1, k - 1))
        for b in range(k - 1):
            vs = range(k + 4 * b, k + 4 * (b + 1))
            es.extend((u, v, (15, 15, 15, 7)) for u, v in itertools.combinations(vs, 2))
            es.extend((0, v, (7, 14, 11, 13)) for v in vs)
            es.extend((b + 1, v, (11, 7, 14, 13)) for v in vs)
        c = _relabel_case(f"dev_hub_{idx:02d}", "hub_long_range", n, (FULL,) * n, es, tuple(range(k)), rng)
        cases.append((c, _standard_queries(c, rng)))

    # 5. wide_adversarial: deliberately wide selector cliques (K7/K8 => selector bag cap 6 exceeded, direct_bag8 solves K7/K8!),
    #    boundary-cap (>256 raw rows) stress cases, and UNSAT adversarial instances
    for idx in range(roots_per_family):
        rng = random.Random(2026120250 + idx)
        mode = idx % 3
        if mode == 0:
            # SAT K7 selector clique (not-both-3) + 3-var residual blocks (bag_cap=6 caps direct6 & selector6; direct8 solves!)
            k = 7
            n = k + 3 * 2
            es = [(u, v, (15, 15, 15, 7)) for u, v in itertools.combinations(range(k), 2)]
            for b in range(2):
                vs = range(k + 3 * b, k + 3 * (b + 1))
                es.extend((u, v, (15, 15, 15, 7)) for u, v in itertools.combinations(vs, 2))
                es.extend((b, v, (7, 14, 11, 13)) for v in vs)
            c = _relabel_case(f"dev_wide_k7_{idx:02d}", "wide_adversarial", n, (FULL,) * n, es, tuple(range(k)), rng)
        elif mode == 1:
            # 5-selector boundary on one component => 4^5 = 1024 > 256 boundary_cap! (direct8 / auto may handle!)
            k = 5
            n = k + 3
            es = [(i, i + 1, (15, 15, 13, 11)) for i in range(k - 1)]
            vs = range(k, k + 3)
            es.extend((u, v, (15, 15, 15, 7)) for u, v in itertools.combinations(vs, 2))
            for s in range(k):
                es.extend((s, v, (14, 13, 11, 7)) for v in vs)
            c = _relabel_case(f"dev_wide_b5_{idx:02d}", "wide_adversarial", n, (FULL,) * n, es, tuple(range(k)), rng)
        else:
            # Deliberately UNSAT K7 clique (4-coloring of K7 is impossible!)
            k = 7
            n = k + 2
            neq = (14, 13, 11, 7)
            es = [(u, v, neq) for u, v in itertools.combinations(range(k), 2)]
            es.append((0, 7, neq))
            es.append((7, 8, neq))
            c = _relabel_case(f"dev_wide_unsat_{idx:02d}", "wide_adversarial", n, (FULL,) * n, es, tuple(range(k)), rng)
        cases.append((c, _singleton_only_queries(c)))

    # 6. random_nonfunc_unsat: random nonfunctional CSPs with SAT/UNSAT mix & disconnected components
    for idx in range(roots_per_family):
        rng = random.Random(2026120260 + idx)
        n = 11
        cut = (0, 1, 2)
        dom = tuple(rng.choice([7, 11, 13, 14, 15]) for _ in range(n))
        es = []
        # Cutset edges
        es.append((0, 1, (6, 12, 9, 3)))
        es.append((1, 2, (14, 13, 11, 7)))
        # Two disjoint residual components {3,4,5,6} and {7,8,9} + disconnected singleton {10}
        for comp_vs, bvars in (((3, 4, 5, 6), (0, 1)), ((7, 8, 9), (1, 2))):
            for u, v in itertools.combinations(comp_vs, 2):
                if rng.random() < 0.7:
                    # Half of roots intentionally tighter to induce UNSAT
                    if idx % 3 == 2:
                        rows = tuple(rng.choice([1, 2, 4, 8, 3, 6, 12]) for _ in range(4))
                    else:
                        rows = tuple(rng.choice([7, 11, 13, 14, 15, 6, 12]) for _ in range(4))
                    es.append((u, v, rows))
            for s in bvars:
                for v in comp_vs[:2]:
                    rows = tuple(rng.choice([7, 11, 13, 14, 6, 12]) for _ in range(4))
                    es.append((s, v, rows))
        c = _relabel_case(f"dev_rand_{idx:02d}", "random_nonfunc_unsat", n, dom, es, cut, rng)
        cases.append((c, _standard_queries(c, rng)))

    return cases


def generate_scale_cohort(
    scales: tuple[int, ...] = (4, 8, 16, 32, 64, 128),
    roots_per_size: int = 2,
) -> list[tuple[Case, list[dict[int, int]]]]:
    """Scaling extrapolation tier: chain6_single, chain6_overlap2, ring4_cyclic across k=4..128."""
    cases: list[tuple[Case, list[dict[int, int]]]] = []
    for fam in ("chain6_single", "chain6_overlap2", "ring4_cyclic"):
        for k in scales:
            for r_idx in range(roots_per_size):
                seed = 2026120300 + 1000 * ("chain6_single", "chain6_overlap2", "ring4_cyclic").index(fam) + 10 * k + r_idx
                rng = random.Random(seed)
                if fam == "chain6_single":
                    bsize = 6
                    blocks = k
                    n = k + bsize * blocks
                    es = [(i, i + 1, (15, 15, 15, 7)) for i in range(k - 1)]
                    for b in range(blocks):
                        vs = range(k + bsize * b, k + bsize * (b + 1))
                        es.extend((u, v, (15, 15, 15, 7)) for u, v in itertools.combinations(vs, 2))
                        es.extend((b, v, (7, 7, 14, 14)) for v in vs)
                    topo = "chain"
                elif fam == "chain6_overlap2":
                    bsize = 6
                    blocks = k - 1
                    n = k + bsize * blocks
                    es = [(i, i + 1, (15, 15, 15, 7)) for i in range(k - 1)]
                    for b in range(blocks):
                        vs = range(k + bsize * b, k + bsize * (b + 1))
                        es.extend((u, v, (15, 15, 15, 7)) for u, v in itertools.combinations(vs, 2))
                        es.extend((b, v, (7, 7, 14, 14)) for v in vs)
                        es.extend((b + 1, v, (11, 11, 13, 13)) for v in vs)
                    topo = "chain"
                else:  # ring4_cyclic
                    bsize = 4
                    blocks = k
                    n = k + bsize * blocks
                    es = [(i, (i + 1) % k, (14, 13, 11, 7)) for i in range(k)]
                    for b in range(blocks):
                        vs = range(k + bsize * b, k + bsize * (b + 1))
                        es.extend((u, v, (15, 15, 15, 7)) for u, v in itertools.combinations(vs, 2))
                        es.extend((b, v, (7, 14, 11, 13)) for v in vs)
                        es.extend(((b + 1) % k, v, (11, 7, 13, 14)) for v in vs)
                    topo = "ring"
                c = _relabel_case(f"scale_{fam}_k{k}_r{r_idx}", fam, n, (FULL,) * n, es, tuple(range(k)), rng, topology=topo)
                cases.append((c, _singleton_only_queries(c)))
    return cases


def generate_query_stream(c: Case, length: int, mode: str, seed: int) -> list[dict[int, int]]:
    """Generate query stream of length L under 'locality' or 'adversarial_shift'."""
    rng = random.Random(seed)
    cut_set = set(c.cut)
    res = [v for v in range(c.n) if v not in cut_set]
    if mode == "locality":
        # Small hot pool of 4 residual evidence patterns repeated heavily
        hot_pool = []
        for idx in range(4):
            v = res[idx % len(res)]
            val = list(bits(c.dom[v]))[idx % c.dom[v].bit_count()]
            u = c.cut[idx % len(c.cut)]
            uval = list(bits(c.dom[u]))[idx % c.dom[u].bit_count()]
            hot_pool.append({v: 1 << val, u: 1 << uval})
        return [hot_pool[rng.randrange(len(hot_pool))] for _ in range(length)]
    else:
        # Adversarial shift: cycle through distinct residual variable/mask combinations to defeat small LRUs
        out = []
        masks = [1, 2, 4, 8, 3, 5, 6, 9, 10, 12, 7, 11, 13, 14]
        for idx in range(length):
            v1 = res[idx % len(res)]
            v2 = res[(idx * 7 + 3) % len(res)]
            m1 = masks[idx % len(masks)] & c.dom[v1]
            m2 = masks[(idx // len(res) + 5) % len(masks)] & c.dom[v2]
            if not m1:
                m1 = 1 << next(bits(c.dom[v1]))
            if not m2:
                m2 = 1 << next(bits(c.dom[v2]))
            q = {v1: m1}
            if v2 != v1:
                q[v2] = m2
            out.append(q)
        return out


# ---------------------------------------------------------------------------
# Exhaustive Audit Suite (Tiny Random + Edge Cases + Caps)
# ---------------------------------------------------------------------------

def run_exhaustive_audit() -> dict:
    """72 random tiny systems (n=4,5,6) + complete edge-case, non-rectangular, ternary, and cap tests."""
    rng = random.Random(2026120201)
    counts = collections.Counter()

    # 1. 72 random tiny systems (24 each n=4,5,6) against independent brute_support
    for n in (4, 5, 6):
        for r in range(24):
            dom = tuple(rng.randint(1, FULL) for _ in range(n))
            es = []
            for i, j in itertools.combinations(range(n), 2):
                if rng.random() < 0.5:
                    es.append((i, j, tuple(rng.randrange(16) for _ in range(D))))
            cut = tuple(sorted(rng.sample(range(n), r % (n + 1))))
            c = Case(f"audit_{n}_{r}", n, dom, tuple(es), cut, "audit")
            eng_b = BoundaryEngine(c, collections.Counter(), lru_max=16)
            eng_d = DirectEngine(c, collections.Counter(), BAG_CAP_DEFAULT)
            qs = (
                [{}]
                + [{i: 1 << v} for i in range(n) for v in range(D)]
                + [{0: 1 << v, n - 1: 1 << w} for v in range(D) for w in range(D)]
                + [{0: 3, n - 1: 12}, {0: 5}, {0: 0}]  # multi-value masks + empty mask
            )
            for q in qs:
                want = brute_support(c.n, c.dom, c.edges, q)
                for eng in (eng_b, eng_d):
                    got, w = eng.answer(q, witness=True)
                    assert got == want, (c.root, q, want, got)
                    assert (w is not None) == bool(any(want))
                    if w is not None:
                        assert validate_witness(c.n, c.dom, c.edges, q, w)
                    counts["support_checks"] += 1
                counts["queries"] += 1
            counts["systems"] += 1

    # 2. Explicit cross-component incompatible evidence
    c_cross = Case("cross_component", 3, (3, 3, 3), ((0, 1, (1, 2, 0, 0)), (0, 2, (2, 1, 0, 0))), (0,), "negative")
    eb = BoundaryEngine(c_cross, collections.Counter())
    got_unsat, w_unsat = eb.answer({1: 1, 2: 1}, witness=True)
    assert got_unsat == (0, 0, 0) and w_unsat is None
    got_sat, w_sat = eb.answer({1: 1}, witness=True)
    assert got_sat == (1, 1, 2) and w_sat == (0, 0, 1)
    counts["cross_component_checks"] += 2

    # 3. Non-rectangular boundary feasibility (x0=x1 over {0,1}; x2=1 only if (x0,x1)=(0,1))
    #    Cartesian unary marginals of (x0,x1) = {0,1}x{0,1} contain (0,1), but joint Q_E does NOT!
    c_nonrect = Case(
        "non_rectangular",
        3,
        (3, 3, 3),
        (
            (0, 1, (1, 2, 0, 0)),  # x0 == x1 in {0,1}
            (0, 2, (3, 1, 0, 0)),  # if x0=0 then x2 in {0,1}; if x0=1 then x2=0
            (1, 2, (1, 3, 0, 0)),  # if x1=0 then x2=0; if x1=1 then x2 in {0,1}
        ),
        (0, 1),
        "non_rectangular",
    )
    eb_nr = BoundaryEngine(c_nonrect, collections.Counter())
    got_nr, w_nr = eb_nr.answer({}, witness=True)
    want_nr = brute_support(c_nonrect.n, c_nonrect.dom, c_nonrect.edges, {})
    assert got_nr == want_nr == (3, 3, 1), (got_nr, want_nr)
    assert w_nr is not None and validate_witness(c_nonrect.n, c_nonrect.dom, c_nonrect.edges, {}, w_nr)
    counts["non_rectangular_checks"] += 1

    # 4. Retraction, repeated evidence, out-of-domain evidence, unsatisfiable local factor
    for q in ({0: 1, 2: 1}, {0: 1}, {0: 1}, {0: 8}, {2: 2}, {}):
        want = brute_support(c_nonrect.n, c_nonrect.dom, c_nonrect.edges, q)
        got, w = eb_nr.answer(q, witness=True)
        assert got == want and (w is not None) == bool(any(want))
        counts["edge_evidence_checks"] += 1

    # 5. Disconnected system, empty cutset, full cutset
    c_disc = Case("disconnected", 4, (3, 3, 3, 3), ((0, 1, (1, 2, 0, 0)), (2, 3, (2, 1, 0, 0))), (), "edge")
    for cut in ((), (0, 1, 2, 3), (0,), (0, 2)):
        c_tmp = Case(c_disc.root, c_disc.n, c_disc.dom, c_disc.edges, cut, "edge")
        eb_t = BoundaryEngine(c_tmp, collections.Counter())
        for q in ({}, {0: 1, 2: 2}, {0: 1, 1: 2}):
            want = brute_support(c_tmp.n, c_tmp.dom, c_tmp.edges, q)
            got, w = eb_t.answer(q, witness=True)
            assert got == want and (w is not None) == bool(any(want))
            counts["boundary_topology_checks"] += 1

    # 6. Cutset-only non-binary (ternary) factor check: x0 + x1 + x2 is even over {0,1}^3
    ternary_mask = sum(
        1 << (a | (b << 2) | (c_v << 4))
        for a in range(2) for b in range(2) for c_v in range(2)
        if (a + b + c_v) % 2 == 0
    )
    c_tern = Case(
        "ternary_cutset",
        4,
        (3, 3, 3, 3),
        ((2, 3, (1, 2, 0, 0)),),
        (0, 1, 2),
        "ternary",
        extra_factors=(((0, 1, 2), ternary_mask),),
    )
    eb_tern = BoundaryEngine(c_tern, collections.Counter())
    for q in ({}, {0: 1, 1: 2}, {0: 1, 1: 1, 3: 2}):
        want = brute_support(c_tern.n, c_tern.dom, c_tern.edges, q, c_tern.extra_factors)
        got, w = eb_tern.answer(q, witness=True)
        assert got == want and (w is not None) == bool(any(want))
        counts["ternary_factor_checks"] += 1

    # 7. Explicit cap checks: boundary_cap, selector_cap, bag_cap
    for kw, expected_reason in (({"boundary_cap": 1}, "boundary_cap"), ({"selector_cap": 0}, "selector_cap")):
        try:
            BoundaryEngine(c_cross, collections.Counter(), **kw)
        except Cap as exc:
            assert str(exc) == expected_reason
            counts["cap_checks"] += 1
        else:
            raise AssertionError(f"Expected Cap({expected_reason})")
    c_k7 = Case("k7_cap", 7, (FULL,) * 7, tuple((i, j, (15, 15, 15, 7)) for i, j in itertools.combinations(range(7), 2)), tuple(range(7)), "cap")
    try:
        BoundaryEngine(c_k7, collections.Counter())
    except Cap as exc:
        assert str(exc) == "selector_cap"
        counts["cap_checks"] += 1
    else:
        raise AssertionError("Expected selector_cap on K7")
    try:
        DirectEngine(c_k7, collections.Counter(), BAG_CAP_DEFAULT)
    except Cap as exc:
        assert str(exc) == "bag_cap"
        counts["cap_checks"] += 1
    else:
        raise AssertionError("Expected bag_cap on DirectEngine K7")

    return {**dict(counts), "mismatches": 0}


# ---------------------------------------------------------------------------
# Unified Arm Dispatcher & Campaign Execution
# ---------------------------------------------------------------------------

ALL_ARMS = (
    "lbf20m_components",
    "lbf20m_query_cache",
    "direct_bag6",
    "direct_bag8",
    "dfs_cover",
    "transfer_dp",
    "boundary_nocache",
    "boundary_lru",
    "boundary_auto",
)


def execute_arm(
    c: Case,
    qs: list[dict[int, int]],
    arm: str,
    wall_cap_s: float = DEFAULT_WALL_CAP_S,
) -> dict:
    """Run one arm cold with explicit planning, setup, query, storage, and witness checks."""
    clear_all_caches()
    deadline = time.perf_counter() + wall_cap_s
    if arm == "lbf20m_components":
        res = run_lbf20m_arm(c, qs, "mdd_components", deadline)
        res["plan_s"] = 0.0
        return res
    if arm == "lbf20m_query_cache":
        res = run_lbf20m_arm(c, qs, "mdd_query_cache", deadline)
        res["plan_s"] = 0.0
        return res
    if arm == "dfs_cover":
        res = run_dfs_arm(c, qs, node_cap=DFS_NODE_CAP, wall_cap_s=min(wall_cap_s, DFS_WALL_CAP_S))
        res["plan_s"] = 0.0
        return res

    st = collections.Counter()
    plan_s = 0.0
    chosen_cut = c.cut
    plan_meta = None

    if arm == "boundary_auto":
        pinfo = discover_cutset(c, "auto_adaptive", BAG_CAP_DEFAULT, BOUNDARY_CAP_DEFAULT, SELECTOR_CAP_DEFAULT, expected_queries=len(qs))
        plan_s = pinfo["plan_seconds"]
        plan_meta = {k: v for k, v in pinfo.items() if k != "plan"}
        if pinfo["plan"] is not None:
            plan_meta["cut_size"] = pinfo["plan"]["cut_size"]
            plan_meta["score"] = pinfo["plan"]["score"]
        if not pinfo["found"]:
            return {
                "status": "cap",
                "reason": "auto_plan_cap",
                "plan_s": plan_s,
                "setup_s": 0.0,
                "query_s": 0.0,
                "answers": [],
                "storage": {},
                "stats": {},
                "plan_meta": plan_meta,
            }
        chosen_cut = pinfo["plan"]["cut"]

    t0 = time.perf_counter()
    try:
        if arm == "direct_bag6":
            engine = DirectEngine(c, st, BAG_CAP_DEFAULT, deadline=deadline)
        elif arm == "direct_bag8":
            engine = DirectEngine(c, st, BAG_CAP_WIDE, deadline=deadline)
        elif arm == "transfer_dp":
            engine = TransferDPArm(c, st, BAG_CAP_DEFAULT, deadline=deadline)
        elif arm == "boundary_nocache":
            engine = BoundaryEngine(c, st, cut=chosen_cut, lru_max=0, deadline=deadline)
        elif arm in ("boundary_lru", "boundary_auto"):
            engine = BoundaryEngine(c, st, cut=chosen_cut, lru_max=64, deadline=deadline)
        else:
            raise ValueError(f"Unknown arm {arm}")
    except Cap as exc:
        return {
            "status": "cap",
            "reason": str(exc),
            "plan_s": plan_s,
            "setup_s": time.perf_counter() - t0,
            "query_s": 0.0,
            "answers": [],
            "storage": {},
            "stats": dict(st),
            "plan_meta": plan_meta,
        }
    setup_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    answers = []
    try:
        for q in qs:
            ans, _ = engine.answer(q, witness=False, deadline=deadline)
            answers.append(ans)
    except Cap as exc:
        return {
            "status": "cap",
            "reason": str(exc),
            "plan_s": plan_s,
            "setup_s": setup_s,
            "query_s": time.perf_counter() - t1,
            "answers": [],
            "storage": {},
            "stats": dict(st),
            "plan_meta": plan_meta,
        }
    query_s = time.perf_counter() - t1
    snap = dict(st)
    storage = engine.storage_breakdown()

    # Witness verification outside timed query loop
    for q, want in zip(qs, answers):
        got, w = engine.answer(q, witness=True, deadline=None)
        assert got == want, (c.root, arm, q, got, want)
        assert (w is not None) == bool(any(want))
        if w is not None:
            assert validate_witness(c.n, c.dom, c.edges, q, w, c.extra_factors)

    return {
        "status": "exact",
        "reason": "",
        "plan_s": plan_s,
        "setup_s": setup_s,
        "query_s": query_s,
        "answers": answers,
        "storage": storage,
        "stats": snap,
        "plan_meta": plan_meta,
    }


def compute_independent_oracle(c: Case, qs: list[dict[int, int]]) -> dict:
    """Compute independent ground-truth answers (distinct from Boundary/Junction arms)."""
    if c.topology in ("chain", "ring") and c.cut and not c.extra_factors:
        try:
            ans = [
                transfer_dp_oracle(c.n, c.dom, c.edges, c.cut, q, is_ring=(c.topology == "ring"))
                for q in qs
            ]
            return {"status": "verified", "method": f"transfer_dp_{c.topology}", "answers": ans}
        except OracleCap as exc:
            pass
    if c.n <= 6:
        try:
            ans = [brute_support(c.n, c.dom, c.edges, q, c.extra_factors) for q in qs]
            return {"status": "verified", "method": "brute_force", "answers": ans}
        except OracleCap:
            pass
    try:
        ans = [dfs_support_oracle(c.n, c.dom, c.edges, q, c.extra_factors, node_cap=100000, wall_cap_s=3.0) for q in qs]
        return {"status": "verified", "method": "independent_ac_dfs", "answers": ans}
    except OracleCap as exc:
        return {"status": "unverified_oracle_cap", "method": str(exc), "answers": None}


def load_retro_20m(retro_archive: Path) -> tuple[str, list[tuple[str, Case, list[dict[int, int]], list[tuple[int, ...]]]]]:
    raw = retro_archive.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    with zipfile.ZipFile(retro_archive) as zf:
        tasks = json.loads(zf.read("lbf20m/tasks.json"))
        oracles = [json.loads(line) for line in zf.read("lbf20m/oracle.jsonl").splitlines() if line.strip()]
    o_map = {(o["cohort"], o["root"]): o for o in oracles}
    out = []
    for cohort, items in tasks.items():
        for item in items:
            a = item["case"]
            c = Case(
                root=a["root"],
                n=a["n"],
                dom=tuple(a["domains"]),
                edges=tuple((u, v, tuple(r)) for u, v, r in a["edges"]),
                cut=tuple(item["cut"]),
                family=f"{cohort}:{a['family']}",
                topology="general",
            )
            ref = o_map[(cohort, c.root)]
            qs = [{int(k): int(v) for k, v in q.items()} for q in ref["queries"]]
            truth = [tuple(x) for x in ref["answers"]]
            out.append((cohort, c, qs, truth))
    return sha, out


def run_campaign(
    out_dir: Path,
    mode: str,
    retro_archive: Path | None,
    mem_cap_gib: float,
    wall_cap_s: float,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=False)
    assert sys.flags.optimize == 0, "Assertions must be enabled (PYTHONOPTIMIZE unset)"
    mem_cap_info = enforce_memory_cap(mem_cap_gib)

    t_start = time.perf_counter()
    audit_res = run_exhaustive_audit()
    print("AUDIT", json.dumps(audit_res), flush=True)

    # Select cohort sizes based on mode (smoke vs full campaign)
    if mode == "smoke":
        dev_cases = generate_dev_stress_cohort(roots_per_family=2)
        scale_cases = generate_scale_cohort(scales=(4, 8, 16, 32), roots_per_size=1)
        stream_lengths = (1, 8, 64)
        stream_root_count = 1
    else:
        dev_cases = generate_dev_stress_cohort(roots_per_family=12)
        scale_cases = generate_scale_cohort(scales=(4, 8, 16, 32, 64, 128), roots_per_size=2)
        stream_lengths = (1, 8, 64, 256)
        stream_root_count = 3

    retro_sha = None
    retro_items = []
    if retro_archive is not None:
        retro_sha, retro_items = load_retro_20m(retro_archive)

    # Freeze exact task corpus digest before running timed arms
    corpus_payload = {
        "mode": mode,
        "retro_archive_sha256": retro_sha,
        "dev_stress": [{"case": c.to_dict(), "queries": qs} for c, qs in dev_cases],
        "scale_extrapolation": [{"case": c.to_dict(), "queries": qs} for c, qs in scale_cases],
    }
    corpus_bytes = (json.dumps(corpus_payload, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    (out_dir / "tasks.json").write_bytes(corpus_bytes)
    corpus_sha = hashlib.sha256(corpus_bytes).hexdigest()

    all_rows: list[dict] = []
    oracle_records: list[dict] = []

    def run_cohort_cases(cohort_name: str, items: list[tuple[Case, list[dict[int, int]], dict | None]], arms: tuple[str, ...]):
        for idx, (c, qs, preset_oracle) in enumerate(items):
            if preset_oracle is not None:
                orc = preset_oracle
            else:
                orc = compute_independent_oracle(c, qs)
            oracle_records.append({
                "cohort": cohort_name,
                "family": c.family,
                "root": c.root,
                "n": c.n,
                "cutset_size": len(c.cut),
                "queries": len(qs),
                "oracle_status": orc["status"],
                "oracle_method": orc["method"],
            })
            # Rotate arm order per root
            off = idx % len(arms)
            ordered_arms = arms[off:] + arms[:off]
            exact_answers_by_arm: dict[str, list] = {}
            for arm in ordered_arms:
                res = execute_arm(c, qs, arm, wall_cap_s=wall_cap_s)
                verified = False
                if res["status"] == "exact":
                    exact_answers_by_arm[arm] = res["answers"]
                    if orc["status"] == "verified":
                        assert res["answers"] == orc["answers"], (cohort_name, c.root, arm, "ORACLE MISMATCH")
                        verified = True
                row = {
                    "cohort": cohort_name,
                    "family": c.family,
                    "root": c.root,
                    "n": c.n,
                    "selectors": len(c.cut),
                    "topology": c.topology,
                    "arm": arm,
                    "status": res["status"],
                    "reason": res["reason"],
                    "oracle_status": orc["status"],
                    "oracle_method": orc["method"],
                    "oracle_verified": verified,
                    "queries": len(qs) if res["status"] == "exact" else 0,
                    "plan_seconds": res["plan_s"],
                    "setup_seconds": res["setup_s"],
                    "query_seconds": res["query_s"],
                    "total_seconds": res["plan_s"] + res["setup_s"] + res["query_s"],
                    "storage": res["storage"],
                    "stats": res["stats"],
                    "plan_meta": res.get("plan_meta"),
                }
                all_rows.append(row)
            # Cross-arm agreement assertion on all exact arms (even if oracle capped)
            if len(exact_answers_by_arm) >= 2:
                vals = list(exact_answers_by_arm.values())
                for other in vals[1:]:
                    assert other == vals[0], (cohort_name, c.root, "CROSS-ARM MISMATCH")

    # 1. Retrospective 20M regression cohort (62 roots, 342 queries)
    if retro_items:
        retro_arms = ("lbf20m_components", "lbf20m_query_cache", "direct_bag6", "direct_bag8", "boundary_nocache", "boundary_lru", "boundary_auto")
        run_cohort_cases(
            "retro_20m",
            [(c, qs, {"status": "verified", "method": "archived_20m_oracle", "answers": truth}) for _, c, qs, truth in retro_items],
            retro_arms,
        )
        print(f"COHORT retro_20m done: {len(retro_items)} roots", flush=True)

    # 2. Bounded development stress tier (72 roots in campaign, 12 in smoke)
    dev_arms = ALL_ARMS
    run_cohort_cases("dev_stress", [(c, qs, None) for c, qs in dev_cases], dev_arms)
    print(f"COHORT dev_stress done: {len(dev_cases)} roots", flush=True)

    # 3. Scaling extrapolation tier (4..128 selectors)
    scale_arms = ("lbf20m_components", "lbf20m_query_cache", "direct_bag6", "direct_bag8", "dfs_cover", "transfer_dp", "boundary_nocache", "boundary_lru")
    run_cohort_cases("scale_extrapolation", [(c, qs, None) for c, qs in scale_cases], scale_arms)
    print(f"COHORT scale_extrapolation done: {len(scale_cases)} roots", flush=True)

    # 4. Query-stream LRU & eviction stress cohort (L=1/8/64/256 x locality/adversarial_shift)
    stream_rows: list[dict] = []
    stream_targets = [c for c, _ in dev_cases if c.family in ("block6_overlap12", "cyclic_selectors")][:stream_root_count * 2]
    lru_configs = (("boundary_nocache", 0), ("boundary_lru16", 16), ("boundary_lru64", 64), ("boundary_lru256", 256))
    for r_i, c in enumerate(stream_targets):
        for s_mode in ("locality", "adversarial_shift"):
            for length in stream_lengths:
                qs = generate_query_stream(c, length, s_mode, seed=2026120400 + r_i * 1000 + length + (0 if s_mode == "locality" else 500))
                ref_ans = None
                for cfg_name, lru_max in lru_configs:
                    clear_all_caches()
                    st = collections.Counter()
                    t0 = time.perf_counter()
                    eng = BoundaryEngine(c, st, lru_max=lru_max)
                    setup_s = time.perf_counter() - t0
                    t1 = time.perf_counter()
                    ans = [eng.answer(q, witness=False)[0] for q in qs]
                    query_s = time.perf_counter() - t1
                    if ref_ans is None:
                        ref_ans = ans
                    else:
                        assert ans == ref_ans, (c.root, s_mode, length, cfg_name)
                    stream_rows.append({
                        "root": c.root,
                        "family": c.family,
                        "stream_mode": s_mode,
                        "stream_length": length,
                        "config": cfg_name,
                        "lru_max": lru_max,
                        "setup_seconds": setup_s,
                        "query_seconds": query_s,
                        "total_seconds": setup_s + query_s,
                        "storage": eng.storage_breakdown(),
                        "query_hits": st["query_hits"],
                        "query_misses": st["query_misses"],
                        "query_evictions": st["query_evictions"],
                        "messages": st["messages"],
                    })
    print(f"COHORT query_streams done: {len(stream_rows)} rows", flush=True)

    # 5. Graph-only automatic cutset discovery comparison
    planner_rows: list[dict] = []
    planner_targets = [(c, qs, "dev_stress") for c, qs in dev_cases]
    if retro_items:
        planner_targets += [(c, qs, "retro_20m") for _, c, qs, _ in retro_items]
    planners = ("auto_degree", "auto_minfill", "auto_profile_greedy", "auto_adaptive")
    for c, qs, src_cohort in planner_targets:
        for pname in planners:
            pinfo = discover_cutset(c, pname, BAG_CAP_DEFAULT, BOUNDARY_CAP_DEFAULT, SELECTOR_CAP_DEFAULT, expected_queries=len(qs))
            row = {
                "source_cohort": src_cohort,
                "family": c.family,
                "root": c.root,
                "n": c.n,
                "planner": pname,
                "found": pinfo["found"],
                "chosen_strategy": pinfo["chosen_strategy"],
                "plan_seconds": pinfo["plan_seconds"],
                "cut_size": pinfo["plan"]["cut_size"] if pinfo["found"] else None,
                "components": pinfo["plan"]["components"] if pinfo["found"] else None,
                "max_res_bag": pinfo["plan"]["max_res_bag"] if pinfo["found"] else None,
                "sel_max_bag": pinfo["plan"]["sel_max_bag"] if pinfo["found"] else None,
                "score": pinfo["plan"]["score"] if pinfo["found"] else None,
            }
            if pinfo["found"]:
                clear_all_caches()
                st = collections.Counter()
                t0 = time.perf_counter()
                eng = BoundaryEngine(c, st, cut=pinfo["plan"]["cut"], lru_max=64)
                setup_s = time.perf_counter() - t0
                t1 = time.perf_counter()
                _ = [eng.answer(q, witness=False)[0] for q in qs]
                query_s = time.perf_counter() - t1
                row["status"] = "exact"
                row["setup_seconds"] = setup_s
                row["query_seconds"] = query_s
                row["total_seconds"] = pinfo["plan_seconds"] + setup_s + query_s
                row["storage"] = eng.storage_breakdown()
            else:
                row["status"] = "cap"
                row["setup_seconds"] = 0.0
                row["query_seconds"] = 0.0
                row["total_seconds"] = pinfo["plan_seconds"]
                row["storage"] = {}
            planner_rows.append(row)
    print(f"COHORT auto_cutset_discovery done: {len(planner_rows)} rows", flush=True)

    mem_stats = process_memory_stats()
    wall_total = time.perf_counter() - t_start

    # Write JSONL records & summary
    (out_dir / "rows.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in all_rows), encoding="utf-8")
    (out_dir / "oracle.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in oracle_records), encoding="utf-8")
    (out_dir / "query_streams.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in stream_rows), encoding="utf-8")
    (out_dir / "auto_planners.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in planner_rows), encoding="utf-8")

    # Build concise cohort/arm summary
    cohort_summary: dict[str, dict] = {}
    for co in sorted({r["cohort"] for r in all_rows}):
        co_rows = [r for r in all_rows if r["cohort"] == co]
        arms_here = sorted({r["arm"] for r in co_rows})
        cohort_summary[co] = {}
        for arm in arms_here:
            ar = [r for r in co_rows if r["arm"] == arm]
            ex = [r for r in ar if r["status"] == "exact"]
            ver = [r for r in ex if r["oracle_verified"]]
            caps = [r for r in ar if r["status"] == "cap"]
            cohort_summary[co][arm] = {
                "roots": len(ar),
                "exact": len(ex),
                "oracle_verified": len(ver),
                "unverified_oracle_cap": len(ex) - len(ver),
                "caps": len(caps),
                "cap_reasons": dict(collections.Counter(r["reason"] for r in caps)),
                "queries": sum(r["queries"] for r in ex),
                "sum_plan_ms": round(1000.0 * sum(r["plan_seconds"] for r in ex), 3),
                "sum_setup_ms": round(1000.0 * sum(r["setup_seconds"] for r in ex), 3),
                "sum_query_ms": round(1000.0 * sum(r["query_seconds"] for r in ex), 3),
                "sum_total_ms": round(1000.0 * sum(r["total_seconds"] for r in ex), 3),
                "base_bag_bits": sum(r["storage"].get("base_bag_bits", 0) for r in ex),
                "query_bag_bits": sum(r["storage"].get("query_bag_bits", 0) for r in ex),
                "selector_bag_bits": sum(r["storage"].get("selector_bag_bits", 0) for r in ex),
            }

    summary = {
        "schema": "lbf20n.expanded-boundary-campaign.v1",
        "scope": "development_only",
        "mode": mode,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "python": {
            "version": sys.version,
            "optimize": sys.flags.optimize,
            "hashseed": os.environ.get("PYTHONHASHSEED"),
        },
        "platform": platform.platform(),
        "memory_cap": mem_cap_info,
        "process_memory": mem_stats,
        "wall_seconds": round(wall_total, 3),
        "new_training_fits": 0,
        "corpus_sha256": corpus_sha,
        "retro_archive_sha256": retro_sha,
        "audit": audit_res,
        "counts": {
            "rows": len(all_rows),
            "oracle_roots": len(oracle_records),
            "oracle_verified_roots": sum(1 for o in oracle_records if o["oracle_status"] == "verified"),
            "oracle_capped_roots": sum(1 for o in oracle_records if o["oracle_status"] != "verified"),
            "query_stream_rows": len(stream_rows),
            "planner_rows": len(planner_rows),
        },
        "cohorts": cohort_summary,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"DONE mode={mode} wall={wall_total:.2f}s peak_rss={mem_stats['peak_rss_mib']} MiB "
        f"rows={len(all_rows)} corpus_sha256={corpus_sha}",
        flush=True,
    )
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="LBF-20N expanded exact boundary-factor gym")
    p.add_argument("--out", type=Path, required=True, help="New output directory (must not exist)")
    p.add_argument("--mode", choices=("smoke", "campaign"), default="smoke")
    p.add_argument("--retro-archive", type=Path, default=None, help="Pinned lbf20m-factorized-receipts.zip")
    p.add_argument("--mem-cap-gib", type=float, default=DEFAULT_MEM_CAP_GIB)
    p.add_argument("--wall-cap-sec", type=float, default=DEFAULT_WALL_CAP_S)
    args = p.parse_args()
    run_campaign(args.out, args.mode, args.retro_archive, args.mem_cap_gib, args.wall_cap_sec)


if __name__ == "__main__":
    main()

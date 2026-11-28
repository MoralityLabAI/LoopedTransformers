#!/usr/bin/env python3
"""OLR-09 checks for workstream F (mechanistic memory scaling).

Sections 1-3 load the pinned olr08b/mms_cache.py (blob 31d09bab9b05) as a module. It imports
only the standard library and numpy. Section 4 reads the spent calibration directories of the
campaign 1 audit archive. Section 5 is a self-contained simulation.

Usage:  python3 -I f_cache_checks.py <checkout>/research/lean_cgrt_hrm400/olr08b/mms_cache.py [<olr08b-full_AUDIT.zip>]
"""
from __future__ import annotations

import hashlib
import heapq
import importlib.util
import json
import random
import sys
import zipfile

import numpy as np


def load(path):
    spec = importlib.util.spec_from_file_location("pinned_mms_cache", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["pinned_mms_cache"] = mod
    spec.loader.exec_module(mod)
    return mod


def ledger_checks(mms) -> None:
    print("== 1. Receipt ledger: nested mutability")
    led = mms.ImmutableReceiptLedger("root-x")
    led.append("step", {"ok": True, "tactic": "simp", "nested": {"k": [1, 2, 3]}})
    led.append("cert", {"ok": True, "cert": {"kernel": True, "axioms": []}})
    print(f"   chain valid after two appends: {led.verify_chain()}")
    try:
        led[0]["op"] = "x"
        top = "mutable"
    except TypeError:
        top = "read-only"
    print(f"   top-level entry fields are {top}")
    snap = led.snapshot()
    snap[1]["receipt"]["cert"]["kernel"] = False           # a reader edits what looks like its own copy
    print(f"   after editing snapshot()[1]['receipt']: ledger[1] kernel = {led[1]['receipt']['cert']['kernel']}  chain valid = {led.verify_chain()}")
    assert led[1]["receipt"]["cert"]["kernel"] is False and led.verify_chain() is False
    print("   => snapshot() aliases the stored receipts. Tampering is detected by verify_chain, not prevented,")
    print("      and an honest reader can invalidate the chain by editing its 'copy'.")
    a = mms.ImmutableReceiptLedger("root-x"); b = mms.ImmutableReceiptLedger("root-x")
    a.append("step", {"ok": True, "hb_raw": 10, "server_ms": 7}); b.append("step", {"ok": True, "hb_raw": 10, "server_ms": 9})
    print(f"   two logically identical runs that differ only in server_ms have equal chain hashes: {a.chain_sha256 == b.chain_sha256}")
    assert a.chain_sha256 != b.chain_sha256
    print("   => chain hashes cannot be compared across reruns; they are not a determinism check.")


def eviction_checks(mms) -> None:
    print("\n== 2. Eviction order: priority then insertion order, not least-recently-used")
    g = {"nodes": ["n" * 50], "edges": []}
    one = mms._estimate_json_bytes(g) + mms._ENTRY_OVERHEAD_BYTES
    c = mms.ProofMemoryCache(budget_mib=(2 * one + 8) / 2**20)   # room for exactly two entries
    c.put_lemma_graph("env", "A", g); c.put_lemma_graph("env", "B", g)
    assert c.get_lemma_graph("env", "A") is not None             # A is now the most recently used
    c.put_lemma_graph("env", "C", g)                             # forces one eviction
    a_alive, b_alive = c.get_lemma_graph("env", "A") is not None, c.get_lemma_graph("env", "B") is not None
    print(f"   inserted A, B; read A; inserted C  ->  A cached: {a_alive}   B cached: {b_alive}")
    assert (a_alive, b_alive) == (False, True)
    print("   => the most recently read entry was evicted. The registration describes the policy as priority/LRU.")
    z = mms.ProofMemoryCache(budget_mib=0.0)
    z.update_exact_stat("k", ok=True, closed=False, hb_raw=5)
    print(f"   at 0 MiB a write is a budget rejection ({z.budget_rejections}) and every read is a miss: get -> {z.get_exact_stat('k')}")


def lifetime_bound(mms) -> None:
    print("\n== 3. Per-episode byte bound (Proposition F.3)")
    rec_bytes = lambda key, tpl: 24 * 4 + len(key) + len(tpl) + mms._ENTRY_OVERHEAD_BYTES
    stat_bytes = lambda key: len(key) + mms._ENTRY_OVERHEAD_BYTES + 48
    key, tpl = "explicit_memory:299:2:rw_lemma_rev", "rw_lemma_rev"          # longest plausible record key
    skey = "ep|" + "A" * 48 + "|ind4|p4|1|rw_lemma_rev"
    for steps in (300, 1200):
        bound = steps * (rec_bytes(key, tpl) + stat_bytes(skey))
        print(f"   T={steps:5d} steps: bytes <= T * ({rec_bytes(key, tpl)} + {stat_bytes(skey)}) = {bound:,} B = {bound/2**20:.3f} MiB")
    print("   No registered tier (64 MiB and up) can bind while the cache lives for one episode.")
    for mib in (64, 4096):
        need = mib * 2**20 / rec_bytes(key, tpl)
        print(f"   to fill {mib:5d} MiB with step records alone: {need:,.0f} records = {need/300:,.0f} persisted 300-step episodes")


def archive_bytes(mms, zpath) -> None:
    print("\n== 4. Archive: observed peak bytes against the record formula (calibration cohort, spent)")
    with zipfile.ZipFile(zpath) as z:
        for stage in ("cal_explicit_memory_64m", "mms_sweep_64mib", "mms_sweep_4096mib"):
            names = [n for n in z.namelist() if n.startswith(stage + "/") and n.endswith(".json")]
            peaks, pred, obs, steps = [], 0, 0, 0
            for n in names:
                r = json.loads(z.read(n))
                peaks.append(r["mms_cache"]["peak_allocated_bytes"])
                obs += r["mms_cache"]["table_bytes"]["episodic_records"]
                for q in r["queues"]:
                    for i, e in enumerate(q["events"]):
                        tpl = e["tactic"] if e["kind"] in ("close", "norm", "struct") else e["kind"]
                        k = f"{q['arm']}:{i}:{e['depth']}:{tpl}"
                        pred += 24 * 4 + len(k) + len(tpl) + mms._ENTRY_OVERHEAD_BYTES
                        steps += 1
            print(f"   {stage:26s} episodes={len(names):3d} max peak={max(peaks):,} B  mean peak={int(np.mean(peaks)):,} B  "
                  f"record bytes predicted/observed={pred:,}/{obs:,}  bytes per step={obs/max(1,steps):.0f}")


class Tree:
    """A random deterministic search tree with one outcome and one canonical cost per (state, action)."""

    def __init__(self, seed, branching=12, depth=3, p_ok=0.25, p_close=0.012):
        self.seed, self.b, self.d = seed, branching, depth
        self.p_ok, self.p_close = p_ok, p_close

    def step(self, path, a):
        h = hashlib.blake2b(repr((self.seed, path, a)).encode(), digest_size=8).digest()
        u = int.from_bytes(h[:4], "little") / 2**32
        cost = 1 + h[4] % 5
        if u < self.p_close:
            return "close", cost
        if u < self.p_close + self.p_ok and len(path) + 1 < self.d:
            return "ok", cost
        return "fail", cost


def run_portfolio(tree, budget, accounting, cache_on, n_arms=4, seed=0):
    """Round-robin over n_arms best-first queues with different priors, one shared meter.
    A UCB-like tie-break reads the meter, as PR 399's UCB cost term does."""
    rng = random.Random(seed)
    prior = [{a: rng.random() for a in range(tree.b)} for _ in range(n_arms)]
    heaps = [[] for _ in range(n_arms)]
    for q in range(n_arms):
        for a in range(tree.b):
            heapq.heappush(heaps[q], (prior[q][a], (), a))
    cache, charged_steps, hb, traj, spent = {}, 0, 0, [], [0] * n_arms
    while charged_steps < budget and any(heaps):
        live = [q for q in range(n_arms) if heaps[q]]
        q = min(live, key=lambda i: (spent[i], i))                # pick the arm that has been charged least so far
        g, path, a = heapq.heappop(heaps[q])
        hit = cache_on and (path, a) in cache
        out, cost = cache[(path, a)] if hit else tree.step(path, a)
        if cache_on:
            cache[(path, a)] = (out, cost)
        pay = cost if (accounting == "canonical" or not hit) else 0
        charged_steps += 1 if (accounting == "canonical" or not hit) else 0
        hb += pay; spent[q] += pay
        traj.append((q, path, a))
        if out == "close":
            return True, traj
        if out == "ok":
            for a2 in range(tree.b):
                heapq.heappush(heaps[q], (g + prior[q][a2], path + (a,), a2))
    return False, traj


def invariance_sim() -> None:
    print("\n== 5. Theorem F.2 in simulation: a shared transition cache under canonical and marginal accounting")
    n, budget = 400, 300
    same = solved_ref = solved_canon = solved_marg = 0
    dup = tot = 0
    for s in range(n):
        ok0, t0 = run_portfolio(Tree(s), budget, "canonical", cache_on=False, seed=s)
        ok1, t1 = run_portfolio(Tree(s), budget, "canonical", cache_on=True, seed=s)
        ok2, t2 = run_portfolio(Tree(s), budget, "marginal", cache_on=True, seed=s)
        same += t0 == t1; solved_ref += ok0; solved_canon += ok1; solved_marg += ok2
        tot += len(t0); dup += len(t0) - len({(p, a) for _, p, a in t0})
    print(f"   {n} random roots, 4 queues, 300 charged steps")
    print(f"   canonical accounting: trajectory identical to the no-cache run on {same}/{n} roots; solved {solved_canon} vs {solved_ref}")
    print(f"   duplicate (state, action) steps in the no-cache run: {100*dup/tot:.1f}%")
    print(f"   marginal accounting (hits are free): solved {solved_marg} vs {solved_ref}  -> this is the memory-adaptive policy, a different arm")
    assert same == n and solved_canon == solved_ref and solved_marg >= solved_ref


def main() -> None:
    mms = load(sys.argv[1])
    ledger_checks(mms)
    eviction_checks(mms)
    lifetime_bound(mms)
    if len(sys.argv) > 2:
        archive_bytes(mms, sys.argv[2])
    invariance_sim()
    print("\nALL ASSERTIONS PASSED")


if __name__ == "__main__":
    main()

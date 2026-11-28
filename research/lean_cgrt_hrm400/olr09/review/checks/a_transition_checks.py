#!/usr/bin/env python3
"""OLR-09 checks for workstream A (obligation transition systems). Standard library only.

1. Theorem A.1 by brute force on random finite systems, and the three ways it fails.
2. Theorem A.2 and Proposition A.3 for best-first search: when expansion preserves the
   pop sequence, and how often discovery declines under S1-, S2- and S3-style pricing.
3. Reachability bounds implied by the two campaigns' reported counts.

Usage:  python3 -I a_transition_checks.py
"""
from __future__ import annotations

import heapq
import math
import random


# ---------------------------------------------------------------- 1. reachability
def random_system(rng, n_states=14, n_actions=5, p_edge=0.35, depth=3):
    menu = {s: [a for a in range(n_actions) if rng.random() < 0.8] for s in range(n_states)}
    delta = {(s, a): rng.randrange(n_states) for s in range(n_states) for a in menu[s] if rng.random() < p_edge}
    acc = {s for s in range(1, n_states) if rng.random() < 0.08}
    return menu, delta, acc, depth


def reach(menu, delta, acc, depth):
    layer, seen = {0}, {0}
    for _ in range(depth):
        layer = {delta[(s, a)] for s in layer for a in menu[s] if (s, a) in delta}
        seen |= layer
    return seen, bool(seen & acc)


def conservative_expand(rng, system, n_new=3):
    menu, delta, acc, depth = system
    menu2 = {s: list(v) for s, v in menu.items()}
    delta2 = dict(delta)
    for s in menu2:
        for a in range(100, 100 + n_new):
            if rng.random() < 0.5:
                menu2[s].append(a)
                if rng.random() < 0.4:
                    delta2[(s, a)] = rng.randrange(len(menu2))
    return menu2, delta2, set(acc), depth + rng.randrange(2)


def check_reachability(rng):
    print("== 1. Theorem A.1 on random finite systems")
    viol = 0
    gained = 0
    for _ in range(5000):
        t = random_system(rng)
        t2 = conservative_expand(rng, t)
        r1, s1 = reach(*t); r2, s2 = reach(*t2)
        viol += not (r1 <= r2 and (not s1 or s2))
        gained += (s2 and not s1)
    print(f"   5000 conservative expansions: monotonicity violations = {viol}; roots that became solvable = {gained}")
    assert viol == 0
    # failure mode 1: top-k truncation of a ranked pool
    lost = 0
    for _ in range(5000):
        t = random_system(rng)
        menu, delta, acc, depth = t
        k = 2
        cut = {s: v[:k] for s, v in menu.items()}                                  # top-k of the old pool
        pool2 = {s: ([100] if rng.random() < 0.5 else []) + v for s, v in menu.items()}  # a new premise ranked first
        cut2 = {s: v[:k] for s, v in pool2.items()}                                # top-k of the larger pool
        s1 = reach(cut, delta, acc, depth)[1]; s2 = reach(cut2, delta, acc, depth)[1]
        lost += (s1 and not s2)
    print(f"   5000 pool enlargements behind a top-2 cut: roots that LOST solvability = {lost}")
    assert lost > 0
    # failure mode 2/3: an old action changes its successor (environment-sensitive tactic, or cap truncation)
    lost = 0
    for _ in range(5000):
        t = random_system(rng)
        menu, delta, acc, depth = t
        delta2 = dict(delta)
        for key in list(delta2):
            if rng.random() < 0.1:
                del delta2[key]                                                    # the step is now truncated
        lost += (reach(*t)[1] and not reach(menu, delta2, acc, depth)[1])
    print(f"   5000 systems with 10% of old steps truncated by a cap: roots that lost solvability = {lost}")
    assert lost > 0


# ---------------------------------------------------------------- 2. discovery
def random_tree(rng, branching=8, depth=3):
    """outcome[(path, a)] in {'fail', 'ok', 'close'}; costs for the hand prior are per action id."""
    return {"b": branching, "d": depth, "seed": rng.randrange(10**9)}


def outcome(tree, path, a, p_ok=0.3, p_close=0.03):
    r = random.Random(hash((tree["seed"], path, a)))
    u = r.random()
    if u < p_close:
        return "close"
    if u < p_close + p_ok and len(path) + 1 < tree["d"]:
        return "ok"
    return "fail"


def best_first(tree, price, extra=(), limit=10**6):
    """price(actions, depth) -> list of costs. `extra` are new failing action ids added to every menu.
    Returns (pop sequence, step index of the first close or None)."""
    heap, serial, pops = [], 0, []
    def expand(path, g):
        nonlocal serial
        acts = list(range(tree["b"])) + list(extra)
        for a, c in zip(acts, price(acts, len(path))):
            serial += 1
            heapq.heappush(heap, (g + c, serial, path, a))
    expand((), 0.0)
    while heap and len(pops) < limit:
        g, _, path, a = heapq.heappop(heap)
        pops.append((path, a))
        out = "fail" if a >= 100 else outcome(tree, path, a)
        if out == "close":
            return pops, len(pops)
        if out == "ok":
            expand(path + (a,), g)
    return pops, None


def check_discovery(rng):
    print("\n== 2. Discovery under a step budget")
    hand = lambda acts, d: [1.0 + 0.25 * (a % 100) + (50.0 if a >= 100 else 0.0) for a in acts]      # new actions priced high
    hand_low = lambda acts, d: [1.0 + 0.25 * (a % 100) - (0.9 if a >= 100 else 0.0) for a in acts]   # new actions priced low
    uniform = lambda acts, d: [1.0 for _ in acts]
    def counted(acts, d):                                                                            # S3: normalised weights
        w = [0.5 ** (a % 100) if a < 100 else 0.4 for a in acts]
        z = sum(w)
        return [-math.log2(x / z) for x in w]
    n = 3000
    same = worse_low = worse_uni = worse_cnt = better_cnt = solved = 0
    for _ in range(n):
        tree = random_tree(rng)
        base, t0 = best_first(tree, hand)
        if t0 is None:
            continue
        solved += 1
        exp_, t1 = best_first(tree, hand, extra=(100, 101))
        same += exp_ == base and t1 == t0                           # Proposition A.3: priced above g*, identical pops
        _, t2 = best_first(tree, hand_low, extra=(100, 101))
        worse_low += t2 is None or t2 > t0
        _, u0 = best_first(tree, uniform); _, u1 = best_first(tree, uniform, extra=(100, 101))
        worse_uni += u0 is not None and (u1 is None or u1 > u0)
        _, c0 = best_first(tree, counted); _, c1 = best_first(tree, counted, extra=(100, 101))
        worse_cnt += c0 is not None and (c1 is None or c1 > c0)
        better_cnt += c0 is not None and c1 is not None and c1 < c0
    print(f"   {solved} solvable random trees, two failing actions added to every menu (a conservative expansion)")
    print(f"   hand prior, new actions priced above g*: identical pop sequence on {same}/{solved}   (Proposition A.3)")
    print(f"   hand prior, new actions priced low     : discovery later on {worse_low}/{solved}")
    print(f"   uniform prior (S1)                     : discovery later on {worse_uni}/{solved}")
    print(f"   normalised counted prior (S3)          : discovery later on {worse_cnt}/{solved}, earlier on {better_cnt}/{solved}")
    assert same == solved and worse_low > 0 and worse_cnt > 0
    # Theorem A.2, the explicit family
    for b in (1, 3, 300):
        order = [False] * (b - 1) + [True]
        assert any(order[:b]) and not any(([False] + order)[:b])
    print("   Theorem A.2 family (b-1 failures then the closer; one failing action added in front): verified for b = 1, 3, 300")


# ---------------------------------------------------------------- 3. bounds
def check_bounds():
    print("\n== 3. Reachability bounds implied by the reported counts")
    for name, n, lo, exhausted_capped, exhausted_clean, s2 in (
        ("campaign 1 (PR 318)", 214, 104, 4, 2, 89),
        ("campaign 2 (PR 399)", 248, 108, 0, 0, 89),
    ):
        up_c, up_u = n - exhausted_capped, n - exhausted_clean
        print(f"   {name}: {lo}/{n} = {100*lo/n:.2f}%  <=  reachable fraction  <=  {up_c}/{n} = {100*up_c/n:.2f}% (capped semantics), {100*up_u/n:.2f}% (uncapped)")
        print(f"      oracle-ordering headroom over S2 at 300 ({100*s2/n:.2f}%): between {100*(lo-s2)/n:+.2f} pp and {100*(up_c-s2)/n:+.2f} pp")
    print("   campaign 2 lower bound uses S2@300 (89) plus the 19 roots only S3@1200 solved; other arms can only raise it.")


def main() -> None:
    rng = random.Random(20261127)
    check_reachability(rng)
    check_discovery(rng)
    check_bounds()
    print("\nALL ASSERTIONS PASSED")


if __name__ == "__main__":
    main()

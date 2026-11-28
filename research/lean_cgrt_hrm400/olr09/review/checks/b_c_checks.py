#!/usr/bin/env python3
"""OLR-09 checks for workstreams B (counterfactual utility) and C (premise transport). numpy only.

B1. Theorem B.6: greedy with respect to an eps-accurate Q loses at most 2*H*eps, and the
    performance-difference identity behind it, on random finite-horizon decision problems.
B2. Lemma B.3: for a budget-oblivious policy one rollout labels every smaller budget;
    a budget-conditioned policy breaks the nesting.
B3. Proposition B.5: independent obligations searched along paths cost a product of
    subtree sizes; searched per component they cost a sum. Closure time is a convolution.
B4. Proposition B.1: ordering independent attempts by p/c minimises expected cost to first success.
C1. Single-premise certificates give a coverage function: submodular, greedy >= (1 - 1/e) OPT.
C2. Multi-premise certificates are not submodular; greedy can be arbitrarily bad.

Usage:  python3 -I b_c_checks.py
"""
from __future__ import annotations

import itertools
import math

import numpy as np


# ------------------------------------------------------------------ B1
def random_dp(rng, n_states=6, n_actions=4, horizon=8):
    """Finite-horizon problem with terminal success: P[t][s, a] is a distribution over next
    states, and close[t][s, a] the probability the step closes the root (reward 1, absorbing)."""
    P = rng.dirichlet(np.ones(n_states), size=(horizon, n_states, n_actions))
    close = rng.uniform(0, 0.15, size=(horizon, n_states, n_actions))
    return P, close


def solve(P, close):
    H, S, A = close.shape
    V = np.zeros((H + 1, S)); Q = np.zeros((H, S, A))
    for t in range(H - 1, -1, -1):
        Q[t] = close[t] + (1 - close[t]) * (P[t] @ V[t + 1])
        V[t] = Q[t].max(axis=1)
    return Q, V


def evaluate(P, close, pol):
    H, S, A = close.shape
    V = np.zeros((H + 1, S))
    for t in range(H - 1, -1, -1):
        a = pol[t]
        idx = np.arange(S)
        V[t] = close[t][idx, a] + (1 - close[t][idx, a]) * np.einsum("sj,j->s", P[t][idx, a], V[t + 1])
    return V


def check_regret(rng):
    print("== B1. Theorem B.6: regret of the greedy policy under an eps-accurate Q")
    worst = 0.0
    for _ in range(300):
        P, close = random_dp(rng)
        Q, V = solve(P, close)
        H = close.shape[0]
        for eps in (0.01, 0.05, 0.2):
            Qh = Q + rng.uniform(-eps, eps, size=Q.shape)
            pol = Qh.argmax(axis=2)
            Vp = evaluate(P, close, pol)
            regret = float((V[0] - Vp[0]).max())
            assert regret <= 2 * H * eps + 1e-12
            worst = max(worst, regret / (2 * H * eps))
    print(f"   900 instances: bound V* - V^pi <= 2 H eps never violated; largest regret / bound = {worst:.3f}")
    print("   The bound is loose because success is absorbing: later errors are discounted by the probability of being still unsolved.")


# ------------------------------------------------------------------ B2
def best_first_run(seed, budget, budget_conditioned=False, branching=6, depth=3):
    import heapq, random
    def out(path, a):
        r = random.Random(hash((seed, path, a))); u = r.random()
        return "close" if u < 0.02 else ("ok" if u < 0.3 and len(path) + 1 < depth else "fail")
    heap, serial, pops = [], 0, []
    def expand(path, g):
        nonlocal serial
        for a in range(branching):
            serial += 1
            # a budget-conditioned scorer prefers shallow actions when little budget remains
            bias = (0.5 * len(path) * (1.0 - (budget - len(pops)) / budget)) if budget_conditioned else 0.0
            heapq.heappush(heap, (g + 1.0 + 0.3 * a + bias, serial, path, a))
    expand((), 0.0)
    while heap and len(pops) < budget:
        g, _, path, a = heapq.heappop(heap)
        pops.append((path, a))
        o = out(path, a)
        if o == "close":
            return pops, True
        if o == "ok":
            expand(path + (a,), g)
    return pops, False


def check_nesting():
    print("\n== B2. Lemma B.3: budget nesting")
    ok = bad = 0
    for seed in range(300):
        long_, _ = best_first_run(seed, 120)
        short, _ = best_first_run(seed, 40)
        ok += long_[: len(short)] == short
        long_c, _ = best_first_run(seed, 120, budget_conditioned=True)
        short_c, _ = best_first_run(seed, 40, budget_conditioned=True)
        bad += long_c[: len(short_c)] != short_c
    print(f"   budget-oblivious best-first: the 40-step run is a prefix of the 120-step run on {ok}/300 roots")
    print(f"   budget-conditioned scorer  : the prefix property fails on {bad}/300 roots")
    assert ok == 300 and bad > 0
    print("   => one rollout of a budget-oblivious reference labels Q(s, a, b) for every b up to its own budget.")


# ------------------------------------------------------------------ B3
def check_product_sum(rng):
    print("\n== B3. Proposition B.5: independent obligations, path search versus component search")
    for k in (2, 3, 4):
        sizes = rng.integers(20, 60, size=k)        # steps to exhaust each component's own search space
        proofs = rng.integers(2, 6, size=k)         # distinct closing paths found in each component
        path_cost = 0; mult = 1
        for j in range(k):
            path_cost += mult * int(sizes[j]); mult *= int(proofs[j])
        print(f"   k={k}: component sizes {sizes.tolist()}, proofs {proofs.tolist()}: path-linearised worst case {path_cost:,} steps; per-component {int(sizes.sum()):,} steps")
    # closure time of a conjunction of independent obligations is the sum of the closure times
    T = [rng.geometric(p, size=200000) for p in (0.05, 0.08, 0.03)]
    total = T[0] + T[1] + T[2]
    pm = [np.bincount(t, minlength=400)[:400] / len(t) for t in T]
    conv = np.convolve(np.convolve(pm[0], pm[1]), pm[2])
    for b in (30, 60, 120):
        print(f"   P(all three closed within {b:3d} steps): simulated {np.mean(total <= b):.4f}   convolution {conv[: b + 1].sum():.4f}   product of marginals P(T_j <= b) {np.prod([np.mean(t <= b) for t in T]):.4f}")
    print("   The product of marginals ignores that the obligations share one budget. It overstates the value.")


# ------------------------------------------------------------------ B4
def check_ratio_rule(rng):
    print("\n== B4. Proposition B.1: p/c ordering for independent attempts")
    def cost(order, p, c):
        exp, alive = 0.0, 1.0
        for i in order:
            exp += alive * c[i]; alive *= 1 - p[i]
        return exp
    bad = 0
    for _ in range(300):
        n = 6
        p = rng.uniform(0.02, 0.6, size=n); c = rng.uniform(0.5, 5.0, size=n)
        best = min(itertools.permutations(range(n)), key=lambda o: cost(o, p, c))
        rule = tuple(np.argsort(-p / c))
        bad += cost(rule, p, c) > cost(best, p, c) + 1e-12
    print(f"   300 instances of 6 attempts, all 720 orders enumerated: the p/c order is optimal on {300-bad}/300")
    assert bad == 0


# ------------------------------------------------------------------ C
def coverage_value(R, certs, w):
    """certs[o] is a list of premise sets; obligation o is covered when one of them is inside R."""
    R = set(R)
    return sum(wo for cs, wo in zip(certs, w) if any(c <= R for c in cs))


def is_submodular(n, f):
    subsets = [frozenset(s) for r in range(n + 1) for s in itertools.combinations(range(n), r)]
    for a in subsets:
        for b in subsets:
            if a <= b:
                for x in range(n):
                    if x not in b and f(a | {x}) - f(a) < f(b | {x}) - f(b) - 1e-12:
                        return False
    return True


def greedy(n, k, f):
    R = set()
    for _ in range(k):
        x = max((i for i in range(n) if i not in R), key=lambda i: f(R | {i}) - f(R))
        R.add(x)
    return R


def check_coverage(rng):
    print("\n== C1. Single-premise certificates: coverage is submodular and greedy is near-optimal")
    n, k = 7, 3
    worst = 1.0; sub = 0
    for _ in range(200):
        certs = [[frozenset({int(p)}) for p in rng.choice(n, size=rng.integers(1, 4), replace=False)] for _ in range(12)]
        w = rng.uniform(0.2, 1.0, size=12)
        f = lambda R, certs=certs, w=w: coverage_value(R, certs, w)
        sub += is_submodular(n, f)
        opt = max(f(set(c)) for c in itertools.combinations(range(n), k))
        worst = min(worst, f(greedy(n, k, f)) / opt)
    print(f"   200 instances: submodular on {sub}/200; worst greedy/OPT = {worst:.3f}  (guarantee 1 - 1/e = {1-1/math.e:.3f})")
    assert sub == 200 and worst >= 1 - 1 / math.e

    print("\n== C2. Multi-premise certificates: not submodular, greedy unbounded")
    viol = 0
    for _ in range(200):
        certs = [[frozenset(int(p) for p in rng.choice(n, size=2, replace=False))] for _ in range(12)]
        w = rng.uniform(0.2, 1.0, size=12)
        viol += not is_submodular(n, lambda R, certs=certs, w=w: coverage_value(R, certs, w))
    print(f"   200 instances with two-premise certificates: submodularity violated on {viol}/200")
    for eps in (0.1, 0.001):
        certs = [[frozenset({0, 1})], [frozenset({2})]]          # o1 needs {a, b}; o2 needs {c}
        w = [1.0, eps]
        f = lambda R: coverage_value(R, certs, w)
        g = greedy(3, 2, f)
        print(f"   explicit counterexample, eps={eps}: greedy picks {sorted(g)} value {f(g):.3f}; optimum {{0, 1}} value {f({0,1}):.3f}; ratio {f(g)/f({0,1}):.3f}")
    # bundling the complementary pair restores coverage structure
    certs_b = [[frozenset({0})], [frozenset({1})]]                # item 0 = bundle {a, b} (size 2), item 1 = {c}
    f_b = lambda R: coverage_value(R, certs_b, [1.0, 0.001])
    print(f"   after bundling {{a, b}} into one item of size 2: submodular = {is_submodular(2, f_b)}; density greedy takes the bundle (1.0/2 > 0.001/1)")
    assert viol > 0


def main() -> None:
    rng = np.random.default_rng(20261127)
    check_regret(rng)
    check_nesting()
    check_product_sum(rng)
    check_ratio_rule(rng)
    check_coverage(rng)
    print("\nALL ASSERTIONS PASSED")


if __name__ == "__main__":
    main()

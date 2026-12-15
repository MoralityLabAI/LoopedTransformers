"""Exact Python Fraction/integer replay of finite_preflight.mjs + Phase A mathematical witnesses.

Evidence class: Class II (exact finite domain witnesses; no neural or timing claim).
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any

from lsa.certificate_search import FiniteSearchBellmanMDP


def coloring_ok(n: int, k: int, edges: list[tuple[int, int]], colors: Any) -> bool:
    return (
        isinstance(colors, list)
        and len(colors) == n
        and all(isinstance(c, int) and not isinstance(c, bool) and 0 <= c < k for c in colors)
        and all(colors[u] != colors[v] for u, v in edges)
    )


def subset_ok(weights: list[int], target: int, ids: Any) -> bool:
    return (
        isinstance(ids, list)
        and len(set(ids)) == len(ids)
        and all(isinstance(i, int) and not isinstance(i, bool) and 0 <= i < len(weights) for i in ids)
        and sum(weights[i] for i in ids) == target
    )


def color_search(n: int, k: int, edges: list[tuple[int, int]]) -> list[int] | None:
    a: list[int] = []

    def visit() -> list[int] | None:
        if len(a) == n:
            return list(a)
        i = len(a)
        for c in range(k):
            if any(v == i and a[u] == c for u, v in edges):
                continue
            a.append(c)
            z = visit()
            a.pop()
            if z is not None:
                return z
        return None

    return visit()


def subset_search(weights: list[int], target: int) -> list[int] | None:
    reach: dict[int, list[int]] = {0: []}
    for i, w in enumerate(weights):
        for s, ids in list(reach.items()):
            if s + w <= target and (s + w) not in reach:
                reach[s + w] = ids + [i]
    return reach.get(target)


def cascade(proposals: list[dict[str, Any]], budget: int, verify, verifier_cost: int = 1) -> dict[str, Any]:
    spent = 0
    calls = 0
    rejected: set[str] = set()
    events: list[str] = []
    baseline = proposals[0]["candidate"] if proposals else None
    for p in proposals:
        cand, cost = p["candidate"], p["cost"]
        if spent + cost > budget:
            break
        spent += cost
        key = json.dumps(cand, sort_keys=True)
        if key in rejected:
            events.append("DEDUP_REJECT")
            continue
        if spent + verifier_cost > budget:
            events.append("BUDGET_EXHAUSTED")
            break
        spent += verifier_cost
        calls += 1
        res = verify(cand)
        events.append(res)
        if res == "PASS":
            return {"status": "CERTIFIED", "candidate": cand, "spent": spent, "calls": calls, "events": events}
        if res == "REJECT":
            rejected.add(key)
        else:
            assert res == "UNKNOWN", f"unrecognized verdict {res}"
    return {"status": "UNRESOLVED", "candidate": None, "baselineDiagnostic": baseline, "spent": spent, "calls": calls, "events": events}


def f_exact(x: Fraction) -> Fraction:
    if x <= Fraction(1, 4):
        return Fraction(1)
    if x <= Fraction(1, 2):
        return Fraction(1) + 8 * (x - Fraction(1, 4))
    if x <= Fraction(5, 4):
        return Fraction(3) - Fraction(8, 3) * (x - Fraction(1, 2))
    return Fraction(1)


def run_all() -> dict[str, Any]:
    # 1. Exact replay of finite_preflight.mjs
    graph_instances = graph_checks = graph_solved = 0
    for n in range(1, 5):
        possible = [(i, j) for i in range(n) for j in range(i + 1, n)]
        for mask in range(1 << len(possible)):
            edges = [possible[idx] for idx in range(len(possible)) if (mask >> idx) & 1]
            for k in (2, 3):
                exists = False
                for a_tup in itertools.product(range(k), repeat=n):
                    a = list(a_tup)
                    oracle = all(a[u] != a[v] for u, v in edges)
                    assert coloring_ok(n, k, edges, a) == oracle
                    exists = exists or oracle
                    graph_checks += 1
                ans = color_search(n, k, edges)
                assert (ans is not None) == exists
                if ans is not None:
                    assert coloring_ok(n, k, edges, ans)
                    graph_solved += 1
                assert not coloring_ok(n, k, edges, [k] * n)
                graph_instances += 1

    subset_instances = subset_checks = subset_solved = 0
    for n in range(1, 5):
        for w0 in itertools.product((1, 2, 3), repeat=n):
            w = list(w0)
            for target in range(sum(w) + 2):
                exists = False
                for mask in range(1 << n):
                    ids = [i for i in range(n) if (mask >> i) & 1]
                    ok = sum(w[i] for i in ids) == target
                    assert subset_ok(w, target, ids) == ok
                    exists = exists or ok
                    subset_checks += 1
                ans = subset_search(w, target)
                assert (ans is not None) == exists
                if ans is not None:
                    assert subset_ok(w, target, ans)
                    subset_solved += 1
                assert not subset_ok(w, 2 * w[0], [0, 0])
                subset_instances += 1

    cascade_cases = accepted_cases = 0
    for truth in range(8):
        for pmask in range(8):
            if (pmask & ~truth) != 0:
                continue
            for budget in range(9):
                props = [{"candidate": c, "cost": 1} for c in (0, 1, 2)]
                r = cascade(props, budget, lambda c, pm=pmask: "PASS" if ((pm >> c) & 1) else "UNKNOWN")
                assert r["spent"] <= budget and r["spent"] >= r["calls"]
                if r["status"] == "CERTIFIED":
                    assert ((truth >> r["candidate"]) & 1) == 1
                    accepted_cases += 1
                else:
                    assert r["candidate"] is None and r["baselineDiagnostic"] == 0
                if (truth & 1) and (pmask & 1) and budget >= 2:
                    assert r["status"] == "CERTIFIED" and r["candidate"] == 0
                cascade_cases += 1

    repeated = [{"candidate": 7, "cost": 1}, {"candidate": 7, "cost": 1}]
    u_calls = [0]
    def _unk_verify(_c):
        u_calls[0] += 1
        return "UNKNOWN" if u_calls[0] == 1 else "PASS"
    r_unk = cascade(repeated, 4, _unk_verify)
    assert r_unk["calls"] == 2 and r_unk["status"] == "CERTIFIED" and r_unk["spent"] == 4
    r_rej = cascade(repeated, 4, lambda _c: "REJECT")
    assert r_rej["calls"] == 1 and r_rej["spent"] == 3 and r_rej["events"][1] == "DEDUP_REJECT"

    # RK2 exact Fraction counterexample
    e = Fraction(0)
    rk = Fraction(0)
    for _ in range(2):
        e = e + f_exact(e) / 2
        rk = rk + f_exact(rk + f_exact(rk) / 4) / 2
    assert e == Fraction(2) and rk == Fraction(1) and f_exact(Fraction(0)) == Fraction(1)

    # Verify exact match with committed finite_receipt.json
    orig = json.loads((Path(__file__).resolve().parent / "finite_receipt.json").read_text(encoding="utf-8"))
    assert graph_instances == orig["graphInstances"] == 150
    assert graph_checks == orig["graphWitnessChecks"] == 6519
    assert graph_solved == orig["graphSolved"] == 125
    assert subset_instances == orig["subsetInstances"] == 1092
    assert subset_checks == orig["subsetWitnessChecks"] == 14928
    assert subset_solved == orig["subsetSolved"] == 867
    assert cascade_cases == orig["cascadeCases"] == 243
    assert accepted_cases == orig["acceptedCases"] == 105

    # 2. Extended Phase A exact witnesses
    # 2a. Independent Smith's rule swap verification across all 4! = 24 permutations
    probs = [Fraction(1, 2), Fraction(1, 3), Fraction(2, 5), Fraction(1, 4)]
    costs = [Fraction(2), Fraction(1), Fraction(2), Fraction(3)]
    # Ratios: 1/4, 1/3, 1/5, 1/12 -> optimal order is [1, 0, 2, 3]
    def exp_cost(perm):
        tot = Fraction(0)
        surv = Fraction(1)
        for idx in perm:
            tot += surv * costs[idx]
            surv *= (Fraction(1) - probs[idx])
        return tot
    perm_costs = {p: exp_cost(p) for p in itertools.permutations(range(4))}
    best_perm = min(perm_costs, key=lambda p: perm_costs[p])
    assert best_perm == (1, 0, 2, 3)

    # 2b. Correlated greedy counterexample + Bellman search DP
    # History states: "s0" (start), "afterA" (A failed), "afterB" (B failed), "afterC" (C failed)
    # Using our Lean Theorem 7 correlated world: A={0..4}, B={0..3}, C={5..7}
    # At s0: p(A)=5/8, p(B)=4/8, p(C)=3/8. After A fails: p(B|!A)=0, p(C|!A)=1!
    mdp = FiniteSearchBellmanMDP(
        states=("s0", "failA", "failB", "failC", "dead"),
        actions=("A", "B", "C"),
        cert_reward=Fraction(1),
        action_cost={"A": 1, "B": 1, "C": 1},
        step_penalty={"A": Fraction(1, 10), "B": Fraction(1, 10), "C": Fraction(1, 10)},
        pass_prob={
            ("s0", "A"): Fraction(5, 8), ("s0", "B"): Fraction(4, 8), ("s0", "C"): Fraction(3, 8),
            ("failA", "A"): Fraction(0), ("failA", "B"): Fraction(0), ("failA", "C"): Fraction(1),
            ("failB", "A"): Fraction(1, 4), ("failB", "B"): Fraction(0), ("failB", "C"): Fraction(3, 4),
            ("failC", "A"): Fraction(1), ("failC", "B"): Fraction(4, 5), ("failC", "C"): Fraction(0),
            ("dead", "A"): Fraction(0), ("dead", "B"): Fraction(0), ("dead", "C"): Fraction(0),
        },
        fail_transitions={
            ("s0", "A"): {"failA": Fraction(3, 8)}, ("s0", "B"): {"failB": Fraction(4, 8)}, ("s0", "C"): {"failC": Fraction(5, 8)},
            ("failA", "A"): {"failA": Fraction(1)}, ("failA", "B"): {"failA": Fraction(1)}, ("failA", "C"): {"dead": Fraction(0)},
            ("failB", "A"): {"failA": Fraction(3, 4)}, ("failB", "B"): {"failB": Fraction(1)}, ("failB", "C"): {"dead": Fraction(1, 4)},
            ("failC", "A"): {"dead": Fraction(0)}, ("failC", "B"): {"dead": Fraction(1, 5)}, ("failC", "C"): {"failC": Fraction(1)},
            ("dead", "A"): {"dead": Fraction(1)}, ("dead", "B"): {"dead": Fraction(1)}, ("dead", "C"): {"dead": Fraction(1)},
        },
    )
    val, pol = mdp.solve(max_budget=2)
    # Optimal at budget 2 starts with A (5/8) then switches to C (100% conditional novel success!)
    # Value = 5/8*1 - 1/10 + 3/8*(1 - 1/10) = 1 - 11/80 = 69/80
    assert val[(2, "s0")] == Fraction(69, 80)
    assert pol[(2, "s0")] == "A"
    assert pol[(1, "failA")] == "C"
    # Greedy (A then B) value at budget 2: 5/8 - 1/10 + 3/8*(0 - 1/10) = 5/8 - 11/80 = 39/80
    greedy_val = mdp.evaluate_policy({(2, "s0"): "A", (1, "failA"): "B"}, 2, "s0")
    assert greedy_val == Fraction(39, 80)
    assert val[(2, "s0")] > greedy_val

    receipt = {
        "evidence_class": "exact_finite_witness; no_neural_or_timing_claim",
        "original_preflight_replay": {
            "graphInstances": graph_instances,
            "graphWitnessChecks": graph_checks,
            "graphSolved": graph_solved,
            "subsetInstances": subset_instances,
            "subsetWitnessChecks": subset_checks,
            "subsetSolved": subset_solved,
            "cascadeCases": cascade_cases,
            "acceptedCases": accepted_cases,
            "unknownRetry": "PASS",
            "rejectDedup": "PASS",
            "endpoint": {"base": 1, "euler": int(e), "rk2": int(rk)},
            "matches_committed_finite_receipt": True,
        },
        "extended_phase_a_witnesses": {
            "smith_rule_24_perms_best": list(best_perm),
            "smith_rule_best_exp_cost": str(perm_costs[best_perm]),
            "correlated_bellman_v_star_b2": str(val[(2, "s0")]),
            "correlated_greedy_v_b2": str(greedy_val),
            "correlated_bellman_policy_s0_b2": pol[(2, "s0")],
            "correlated_bellman_policy_failA_b1": pol[(1, "failA")],
        },
        "verdict": "PASS",
    }
    out_p = Path(__file__).resolve().parent / "exact_preflight_py_receipt.json"
    raw = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    out_p.write_text(raw, encoding="utf-8")
    print(raw)
    print("RECEIPT_SHA256=" + hashlib.sha256(raw.encode("utf-8")).hexdigest())
    return receipt


if __name__ == "__main__":
    run_all()

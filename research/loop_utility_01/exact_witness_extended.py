"""Extended exact finite mathematical witnesses for LOOP-UTILITY-01 (Phase A).

Uses exact Python integer and fractions.Fraction arithmetic (zero floating-point
rounding in algebraic assertions; math.log only for the analytic Pinsker check).
Independently replays all finite_witness.mjs identities and adds exact checks for:
  1. Multi-action (|A| in {2, 3, 4} with zero-utility baseline) oracle, V_Z, static dominance
  2. Exact binary irreducible regret identity: V_oracle - V_Z == sum_z min(P_z, N_z)
  3. Exact binary selectivity TV ceiling: V_Z - V_static <= min(P, N) * TV(P_+, P_-)
  4. Analytic Pinsker / Rate-Distortion ceiling: V_Z - V_static <= pi_churn * sqrt(I/2)
  5. General finite Blackwell stochastic garbling monotonicity: V(P1) <= V(P2)
  6. Costed observation-acquisition obstruction
  7. Endpoint displacement U1, damped-vs-naive separation, anchoring, RK2 midpoint witness
  8. Finite-horizon budgeted Bellman DP optimality against exhaustive policy enumeration

Evidence class: exact finite domain; no neural model or empirical claim.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path
import random


def require_law(ok: bool, label: str) -> None:
    if not ok:
        raise AssertionError(f"Law violated: {label}")


def replay_original_binary_witness() -> dict:
    """Exact Python replay matching finite_witness.mjs counts identically."""
    tables = 0
    gates = 0
    partitions = 0
    affine = 0
    tv_checks = 0
    regret_id_checks = 0
    pinsker_checks = 0

    for n in range(1, 6):
        for t in range(4**n):
            rows = [((t >> (2 * i)) & 3) for i in range(n)]
            pairs = [(z >> 1, z & 1) for z in rows]
            n00 = sum(1 for b, c in pairs if b == 0 and c == 0)
            n01 = sum(1 for b, c in pairs if b == 0 and c == 1)
            n10 = sum(1 for b, c in pairs if b == 1 and c == 0)
            n11 = sum(1 for b, c in pairs if b == 1 and c == 1)
            require_law(n00 + n01 + n10 + n11 == n, "count partition")
            require_law(sum(c - b for b, c in pairs) == n01 - n10, "signed utility")
            require_law(sum(abs(c - b) for b, c in pairs) == n01 + n10, "churn identity")
            tables += 1

            for q in (0, 1, 2):
                v = [2 * (c - b) - q for b, c in pairs]
                oracle = sum(max(x, 0) for x in v)
                group_oracle = sum(
                    max(0, sum(x for i, x in enumerate(v) if i % 2 == j))
                    for j in (0, 1)
                )
                # Exact binary irreducible regret identity
                pos_f = [sum(max(x, 0) for i, x in enumerate(v) if i % 2 == j) for j in (0, 1)]
                neg_f = [sum(max(-x, 0) for i, x in enumerate(v) if i % 2 == j) for j in (0, 1)]
                require_law(
                    oracle - group_oracle == sum(min(pos_f[j], neg_f[j]) for j in (0, 1)),
                    "exact binary irreducible regret identity",
                )
                regret_id_checks += 1

                # Exact cleared-denominator TV ceiling
                p_tot = sum(pos_f)
                n_tot = sum(neg_f)
                v_static = max(p_tot - n_tot, 0)
                gain = group_oracle - v_static
                tv_num = sum(abs(n_tot * pos_f[j] - p_tot * neg_f[j]) for j in (0, 1))
                require_law(
                    2 * p_tot * n_tot * gain <= min(p_tot, n_tot) * tv_num,
                    "binary selectivity TV ceiling",
                )
                tv_checks += 1

                # Analytic Pinsker / Rate-Distortion ceiling for lambda = 0 (q == 0)
                if q == 0 and (p_tot + n_tot) > 0:
                    churn = p_tot + n_tot
                    # Conditional mutual information I(Z; U | churn) in nats
                    mi = 0.0
                    for j in (0, 1):
                        pz = (pos_f[j] + neg_f[j]) / churn
                        if pz <= 0:
                            continue
                        for cnt, marg in ((pos_f[j], p_tot / churn), (neg_f[j], n_tot / churn)):
                            pzu = cnt / churn
                            if pzu > 0 and marg > 0:
                                mi += pzu * math.log(pzu / (pz * marg))
                    mi = max(0.0, mi)
                    # Note v = 2*(c-b), so divide gain and churn by 2*n
                    gain_prob = gain / (2.0 * n)
                    churn_prob = churn / (2.0 * n)
                    require_law(
                        gain_prob <= churn_prob * math.sqrt(0.5 * mi) + 1e-12,
                        "Pinsker rate-distortion selectivity ceiling",
                    )
                    pinsker_checks += 1

                actual_best = -10**9
                group_best = -10**9
                for mask in range(1 << n):
                    score = sum(((mask >> i) & 1) * v[i] for i in range(n))
                    regret = sum(max(v[i], 0) - (((mask >> i) & 1) * v[i]) for i in range(n))
                    require_law(oracle - score == regret and regret >= 0, "oracle regret")
                    if score > actual_best:
                        actual_best = score
                    group_const = all(
                        ((mask >> i) & 1) == ((mask >> (i % 2)) & 1)
                        for i in range(2, n)
                    )
                    if group_const and score > group_best:
                        group_best = score
                    gates += 1
                require_law(actual_best == oracle, "oracle attainability")
                require_law(group_best == group_oracle and group_oracle <= oracle, "feature quotient")
                partitions += 1

    # Affine endpoint bound checks using exact integers (matching finite_witness.mjs)
    for m in range(-5, 6):
        for b in range(-4, 5):
            for x in range(-3, 4):
                for k in range(1, 13):
                    num = x
                    den = 1
                    for _ in range(k):
                        num = (k + m) * num + b * den
                        den *= k
                    base = x + m * x + b
                    L = abs(m)
                    M = abs(m * x + b)
                    err = abs(num - den * base)
                    if L == 0:
                        require_law(err == 0, "constant field")
                    else:
                        require_law(err * L <= M * ((k + L) ** k - (1 + L) * den), "endpoint bound")
                    if m >= 0 and L > 0:
                        require_law(err * L == M * ((k + L) ** k - (1 + L) * den), "sharp affine witness")
                    if k == 1:
                        require_law(err == 0, "K=1 identity")
                    # Damped vs naive separation for k >= 2, L >= 1
                    if k >= 2 and L >= 1:
                        require_law((k + L) ** k < (k * (1 + L)) ** k, "damped beats naive")
                    affine += 1

    return {
        "binary_tables": tables,
        "binary_gate_cost_checks": gates,
        "feature_partition_cost_checks": partitions,
        "affine_endpoint_checks": affine,
        "exact_regret_identity_checks": regret_id_checks,
        "tv_ceiling_checks": tv_checks,
        "pinsker_rd_checks": pinsker_checks,
    }


def check_multi_action_and_blackwell(seed: int = 20261215) -> dict:
    """Exact rational checks for multi-action selection, Blackwell garbling, and VoI obstruction."""
    rng = random.Random(seed)
    multi_action_checks = 0
    blackwell_checks = 0
    voi_obstruction_checks = 0

    for _ in range(250):
        n = rng.randint(4, 9)
        m = rng.randint(2, 4)  # actions 0..m-1, with action 0 = baseline (payoff 0)
        k2 = rng.randint(2, 5)
        k1 = rng.randint(1, k2)
        weights = [Fraction(rng.randint(1, 5)) for _ in range(n)]
        w_sum = sum(weights)
        weights = [w / w_sum for w in weights]

        # Action 0 is baseline (0 utility, 0 cost)
        payoffs = [[Fraction(0)] * n]
        for _a in range(1, m):
            payoffs.append([Fraction(rng.randint(-3, 3), rng.randint(1, 3)) for _ in range(n)])

        # Random stochastic channel P2 : N x K2
        P2 = []
        for _i in range(n):
            raw = [rng.randint(0, 4) for _ in range(k2)]
            if sum(raw) == 0:
                raw[0] = 1
            s = sum(raw)
            P2.append([Fraction(x, s) for x in raw])

        # Random Markov garbling kernel G : K2 x K1
        G = []
        for _y in range(k2):
            raw = [rng.randint(0, 4) for _ in range(k1)]
            if sum(raw) == 0:
                raw[0] = 1
            s = sum(raw)
            G.append([Fraction(x, s) for x in raw])

        # Composed channel P1 = P2 @ G
        P1 = [
            [sum(P2[i][y] * G[y][z] for y in range(k2)) for z in range(k1)]
            for i in range(n)
        ]

        def v_channel(P, K):
            return sum(
                max(
                    sum(weights[i] * P[i][z] * payoffs[a][i] for i in range(n))
                    for a in range(m)
                )
                for z in range(K)
            )

        v_oracle = sum(weights[i] * max(payoffs[a][i] for a in range(m)) for i in range(n))
        v_static = max(sum(weights[i] * payoffs[a][i] for i in range(n)) for a in range(m))
        v1 = v_channel(P1, k1)
        v2 = v_channel(P2, k2)

        require_law(Fraction(0) <= v_static <= v1 <= v2 <= v_oracle, "Blackwell & oracle chain")
        multi_action_checks += 1
        blackwell_checks += 1

        # Costed observation obstruction witness
        gap = v_oracle - v1
        c1 = Fraction(rng.randint(0, 2), 10)
        c2 = c1 + gap + Fraction(1, 100)
        require_law(v2 - c2 < v1 - c1, "costed observation obstruction")
        voi_obstruction_checks += 1

    return {
        "multi_action_checks": multi_action_checks,
        "blackwell_garbling_checks": blackwell_checks,
        "voi_obstruction_checks": voi_obstruction_checks,
    }


def check_rk2_and_anchoring_witnesses() -> dict:
    """Exact rational comparison of Base, Naive, Euler R_K, Anchored H_{K,beta}, and RK2 Midpoint."""
    # Scalar linear field U(z) = 2z => F(z) = z at z = 1 (exact ODE flow is e = 2.71828...)
    z0 = Fraction(1)
    base = Fraction(2)
    # K = 2:
    # Naive U^2(1) = 4
    naive_k2 = Fraction(4)
    # Euler R_2(1) = (1 + 1/2)^2 = 9/4 = 2.25
    euler_k2 = Fraction(9, 4)
    # Anchored H_{2, 1/2}(1) = (1/2)*2 + (1/2)*(9/4) = 17/8 = 2.125
    anchored_k2 = Fraction(1, 2) * base + Fraction(1, 2) * euler_k2
    require_law(anchored_k2 - base == Fraction(1, 2) * (euler_k2 - base), "anchored displacement identity")
    # RK2 Midpoint on F(z) = z with K=1 step (h=1): z_mid = z + (1/2) F(z) = 3/2, z_1 = z + F(z_mid) = 5/2
    rk2_k1 = z0 + (z0 + Fraction(1, 2) * z0)
    require_law(rk2_k1 == Fraction(5, 2), "RK2 midpoint witness")
    # Note: RK2(K=1) is CLOSER to e (2.5 vs 2.718) and FURTHER from discrete base U(1)=2 than Euler K=2 (2.25)!
    require_law(abs(anchored_k2 - base) < abs(euler_k2 - base) < abs(rk2_k1 - base) < abs(naive_k2 - base),
                "displacement ordering anchored < euler < rk2 < naive")
    return {
        "scalar_z1_base": str(base),
        "scalar_z1_anchored_k2_beta05": str(anchored_k2),
        "scalar_z1_euler_k2": str(euler_k2),
        "scalar_z1_rk2_k1": str(rk2_k1),
        "scalar_z1_naive_k2": str(naive_k2),
        "anchor_displacement_ratio": str((anchored_k2 - base) / (euler_k2 - base)),
    }


def check_finite_bellman_optimality() -> dict:
    """Exhaustively verify finite-horizon budgeted Bellman DP against all deterministic policies."""
    # 3 observable states: 0=uncertain_init, 1=likely_repair, 2=likely_regress
    # Actions: 0=coda_probe (cost=1, penalty=1/20), 1=loop_K2 (cost=2, penalty=1/10)
    term_val = [Fraction(0), Fraction(3, 10), Fraction(-1, 5)]
    act_cost = [1, 2]
    step_pen = [Fraction(1, 20), Fraction(1, 10)]
    trans = [
        # action 0 (observe): resolves state 0 into 1 (prob 1/2) or 2 (prob 1/2); leaves 1, 2 fixed
        [[Fraction(0), Fraction(1, 2), Fraction(1, 2)],
         [Fraction(0), Fraction(1), Fraction(0)],
         [Fraction(0), Fraction(0), Fraction(1)]],
        # action 1 (loop): moves state 1 to higher confidence (1), state 0 to 1 (1/3) or 2 (2/3)
        [[Fraction(0), Fraction(1, 3), Fraction(2, 3)],
         [Fraction(0), Fraction(1), Fraction(0)],
         [Fraction(0), Fraction(0), Fraction(1)]],
    ]
    # Note: to make action 1 strictly rewarding on state 1, include loop terminal reward on transition
    # We encode terminal reward via an extra committed state 3 (value +1/2) reached by looping from state 1!
    term_val = [Fraction(0), Fraction(0), Fraction(0), Fraction(1, 2), Fraction(-1, 2)]
    # States: 0=init, 1=probed_good, 2=probed_bad, 3=looped_good, 4=looped_bad
    trans = [
        # action 0 (probe, cost 1): 0 -> 1 (1/2), 2 (1/2); others self-loop
        [
            [Fraction(0), Fraction(1, 2), Fraction(1, 2), Fraction(0), Fraction(0)],
            [Fraction(0), Fraction(1), Fraction(0), Fraction(0), Fraction(0)],
            [Fraction(0), Fraction(0), Fraction(1), Fraction(0), Fraction(0)],
            [Fraction(0), Fraction(0), Fraction(0), Fraction(1), Fraction(0)],
            [Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(1)],
        ],
        # action 1 (loop, cost 2): 0 -> 3(1/2), 4(1/2); 1 -> 3(4/5), 4(1/5); 2 -> 3(1/5), 4(4/5)
        [
            [Fraction(0), Fraction(0), Fraction(0), Fraction(1, 2), Fraction(1, 2)],
            [Fraction(0), Fraction(0), Fraction(0), Fraction(4, 5), Fraction(1, 5)],
            [Fraction(0), Fraction(0), Fraction(0), Fraction(1, 5), Fraction(4, 5)],
            [Fraction(0), Fraction(0), Fraction(0), Fraction(1), Fraction(0)],
            [Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(1)],
        ],
    ]
    S = 5
    B = 3
    memo: dict[tuple[int, int], Fraction] = {}
    opt_pi: dict[tuple[int, int], int | None] = {}

    def V(b: int, s: int) -> Fraction:
        if (b, s) in memo:
            return memo[(b, s)]
        best = term_val[s]
        best_a: int | None = None
        for a in (0, 1):
            if act_cost[a] <= b:
                q = sum(trans[a][s][sp] * V(b - act_cost[a], sp) for sp in range(S)) - step_pen[a]
                if q > best:
                    best = q
                    best_a = a
        memo[(b, s)] = best
        opt_pi[(b, s)] = best_a
        return best

    v_star = V(B, 0)
    # Enumerate ALL stationary-per-budget policies on reachable (b, s) pairs:
    # reachable at b=3: s=0; at b=2: s in {1, 2}; at b=1: s in {3, 4} (none can afford a=1, only a=0 or stop)
    choices_b3 = [None, 0, 1]
    choices_b2 = list(itertools.product([None, 0, 1], repeat=2))
    policies_checked = 0
    best_enum = Fraction(-1000)

    for a_init in choices_b3:
        for a_s1, a_s2 in choices_b2:
            def eval_p(b: int, s: int) -> Fraction:
                if b == 3 and s == 0:
                    act = a_init
                elif b == 2 and s == 1:
                    act = a_s1
                elif b == 2 and s == 2:
                    act = a_s2
                else:
                    act = None
                if act is None or act_cost[act] > b:
                    return term_val[s]
                return sum(trans[act][s][sp] * eval_p(b - act_cost[act], sp) for sp in range(S)) - step_pen[act]

            val = eval_p(B, 0)
            require_law(val <= v_star, "Bellman dominates enumerated policy")
            if val > best_enum:
                best_enum = val
            policies_checked += 1

    require_law(best_enum == v_star, "Bellman optimum attained")
    # Check that observe-then-selectively-loop beats both always-stop (0) and always-loop (-1/10)
    require_law(v_star == Fraction(1, 20), "expected exact Bellman value 1/20")
    return {
        "bellman_policies_checked": policies_checked,
        "bellman_v_star_b3_s0": str(v_star),
        "bellman_optimal_action_b3_s0": opt_pi[(3, 0)],
        "bellman_optimal_action_b2_s1": opt_pi[(2, 1)],
        "bellman_optimal_action_b2_s2": opt_pi[(2, 2)],
        "always_stop_value": str(Fraction(0)),
        "always_loop_value": str(Fraction(-1, 10)),
    }


def main() -> None:
    orig = replay_original_binary_witness()
    bw = check_multi_action_and_blackwell()
    rk = check_rk2_and_anchoring_witnesses()
    bellman = check_finite_bellman_optimality()
    receipt = {
        "evidence_class": "exact finite domain; no neural result",
        "verdict": "PASS",
        "original_replay": orig,
        "multi_action_blackwell": bw,
        "integrator_witnesses": rk,
        "bellman_dp_witness": bellman,
    }
    out_path = Path(__file__).resolve().parent / "exact_witness_extended_receipt.json"
    payload = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    out_path.write_text(payload, encoding="utf-8")
    receipt_sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    print(payload)
    print(f"RECEIPT_SHA256={receipt_sha}")


if __name__ == "__main__":
    main()

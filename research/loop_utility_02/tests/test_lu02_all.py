"""Comprehensive CPU qualification & soundness tests for LOOP-UTILITY-02 (Phases A, B, C, E)."""
from __future__ import annotations

from fractions import Fraction
import time

import pytest

from lsa.canonical import algebra_hash
from lsa.certificate_search import (
    FiniteSearchBellmanMDP,
    ProposalActionSpec,
    SearchBudget,
    SearchContract,
    TerminalStatus,
    Verdict,
    monitorability_coefficient,
)
from research.loop_utility_02.controller import BoundedSearchController, ProposalStepOutput
from research.loop_utility_02.gym import (
    CheckResult,
    generate_family_suite,
    solve_exact_cover_algx,
    solve_graph_coloring_dsatur,
    solve_sat_dpll,
    solve_scheduling_cp,
    solve_subset_sum_mitm,
    verify_certificate,
)
from research.loop_utility_02.parsers import parse_inert_certificate


def _make_contract(budget: SearchBudget) -> SearchContract:
    return SearchContract(
        name="test_lu02_ctrl",
        spec_schema_version="lu02.cert_gym.v1",
        checker_family="multi",
        proposal_actions=(
            ProposalActionSpec("base_k1", "frozen_k1", loop_k=1),
            ProposalActionSpec("loop_k2", "frozen_loop", loop_k=2),
        ),
        history_schema_version="lu02.hist.v1",
        initial_budget=budget,
    )


def test_checker_soundness_against_malformed_duplicates_and_false_claims():
    # 1. Graph coloring: malformed length, out-of-range color, bool masquerading as int, edge conflict
    gc = generate_family_suite("graph_coloring", "small", 1, seed=11)[0]
    n = gc.payload["n"]
    u, v = gc.payload["edges"][0]
    assert verify_certificate(gc, [0] * (n - 1)).verdict == Verdict.REJECT
    assert verify_certificate(gc, [3] * n).verdict == Verdict.REJECT
    assert verify_certificate(gc, [True] + [0] * (n - 1)).verdict == Verdict.REJECT
    bad_edge = [0] * n
    bad_edge[u] = bad_edge[v] = 1
    assert verify_certificate(gc, bad_edge).verdict == Verdict.REJECT
    sol = solve_graph_coloring_dsatur(gc)
    assert sol.status == "SOLVED" and sol.verified is True

    # 2. Subset sum: duplicate index, negative/oob index, wrong sum
    ss = generate_family_suite("subset_sum", "small", 1, seed=12)[0]
    assert verify_certificate(ss, [0, 0]).verdict == Verdict.REJECT
    assert verify_certificate(ss, [-1]).verdict == Verdict.REJECT
    assert verify_certificate(ss, [999]).verdict == Verdict.REJECT
    sol_ss = solve_subset_sum_mitm(ss)
    assert sol_ss.status == "SOLVED" and sol_ss.verified is True

    # 3. Exact cover: overlapping subsets, incomplete cover, duplicate row
    ec = generate_family_suite("exact_cover", "small", 1, seed=13)[0]
    assert verify_certificate(ec, [0, 0]).verdict == Verdict.REJECT
    assert verify_certificate(ec, []).verdict == Verdict.REJECT
    sol_ec = solve_exact_cover_algx(ec)
    assert sol_ec.status == "SOLVED" and sol_ec.verified is True

    # 4. Constrained scheduling: malformed pairs, window violation, overlap
    cs = generate_family_suite("constrained_scheduling", "small", 1, seed=14)[0]
    assert verify_certificate(cs, [[0, 0]] * cs.payload["n_jobs"]).verdict == Verdict.REJECT
    assert verify_certificate(cs, [[0]] * cs.payload["n_jobs"]).verdict == Verdict.REJECT
    sol_cs = solve_scheduling_cp(cs)
    assert sol_cs.status == "SOLVED" and sol_cs.verified is True

    # 5. Synthetic SAT: non-binary values, wrong length
    sat = generate_family_suite("synthetic_sat", "small", 1, seed=15)[0]
    assert verify_certificate(sat, [2] * sat.payload["n_vars"]).verdict == Verdict.REJECT
    assert verify_certificate(sat, [0]).verdict == Verdict.REJECT
    sol_sat = solve_sat_dpll(sat)
    assert sol_sat.status in ("SOLVED", "UNSAT")
    if sol_sat.status == "SOLVED":
        assert sol_sat.verified is True

    # 6. Lean proofs: sorry / axiom / import / meta injection MUST be rejected immediately
    lp = generate_family_suite("lean_proofs", "small", 1, seed=16)[0]
    for evil in ("sorry", "axiom foo : False", "import Init\nomega", "#eval 1", "native_decide"):
        r = verify_certificate(lp, evil)
        assert r.verdict == Verdict.REJECT, f"Evil Lean token not rejected: {evil}"
    assert verify_certificate(lp, "omega").verdict == Verdict.PASS


def test_unsat_instances_cannot_be_certified_by_solvers():
    gc_u = generate_family_suite("graph_coloring", "unsat", 2, seed=21)
    for x in gc_u:
        assert solve_graph_coloring_dsatur(x).status == "UNSAT"
    ss_u = generate_family_suite("subset_sum", "unsat", 2, seed=22)
    for x in ss_u:
        assert solve_subset_sum_mitm(x).status == "UNSAT"
    ec_u = generate_family_suite("exact_cover", "unsat", 2, seed=23)
    for x in ec_u:
        assert solve_exact_cover_algx(x).status == "UNSAT"
    cs_u = generate_family_suite("constrained_scheduling", "unsat", 2, seed=24)
    for x in cs_u:
        assert solve_scheduling_cp(x).status == "UNSAT"
    sat_u = generate_family_suite("synthetic_sat", "unsat", 2, seed=25)
    for x in sat_u:
        assert solve_sat_dpll(x).status == "UNSAT"


def test_controller_unknown_retry_reject_no_refund_and_baseline_separation():
    inst = generate_family_suite("subset_sum", "small", 1, seed=31)[0]
    valid = solve_subset_sum_mitm(inst).certificate
    assert valid is not None

    # 1. UNKNOWN is NOT cached -> second attempt succeeds and certifies!
    calls = [0]

    def flaky_checker(_inst, cand):
        calls[0] += 1
        if calls[0] == 1:
            return CheckResult(Verdict.UNKNOWN, "transient_timeout", 1.0, "flaky", "sha")
        return verify_certificate(_inst, cand)

    ctrl = BoundedSearchController(_make_contract(SearchBudget(4, 4, 200, 10, 5000.0)), checker_fn=flaky_checker)
    rec = ctrl.run(
        inst,
        "test_unknown_retry",
        lambda _i, step, _h, _rem: ProposalStepOutput("a", "frozen_k1", str(valid), tokens_generated=10, loop_stages=1, decode_ms=2.0),
    )
    assert rec.status == TerminalStatus.CERTIFIED
    assert rec.verifier_calls == 2
    assert rec.unknown_verdicts == 1
    assert rec.dedup_reject_hits == 0
    assert rec.tokens_generated == 20  # Both proposals charged!

    # 2. Definitive REJECT IS cached -> second identical proposal skips verifier, NEVER refunds tokens/stages/wall!
    bad = [0, 0]
    ctrl2 = BoundedSearchController(_make_contract(SearchBudget(3, 3, 200, 10, 5000.0)))
    rec2 = ctrl2.run(
        inst,
        "test_reject_dedup",
        lambda _i, step, _h, _rem: ProposalStepOutput("a", "frozen_k1", str(bad), tokens_generated=15, loop_stages=2, decode_ms=3.0),
    )
    assert rec2.status == TerminalStatus.UNRESOLVED
    assert rec2.certified_candidate is None
    assert rec2.baseline_diagnostic == bad
    assert rec2.baseline_was_certified is False
    assert rec2.verifier_calls == 1
    assert rec2.dedup_reject_hits == 2
    assert rec2.tokens_generated == 45  # 3 x 15: zero refund!
    assert rec2.loop_stages_executed == 6  # 3 x 2: zero refund!
    assert rec2.clocks == {"t_rec": 6, "t_obs": 2, "t_ver": 1}


def test_controller_hard_wall_watchdog_and_verifier_unavailable():
    inst = generate_family_suite("graph_coloring", "small", 1, seed=41)[0]
    ctrl_unavail = BoundedSearchController(_make_contract(SearchBudget(3, 3, 100, 10, 5000.0)), verifier_available=False)
    r_un = ctrl_unavail.run(inst, "no_ver", lambda *_: ProposalStepOutput("a", "frozen_k1", "[0]"))
    assert r_un.status == TerminalStatus.VERIFIER_UNAVAILABLE
    assert r_un.certified_candidate is None

    # Wall watchdog halts before exceeding max_proposals
    ctrl_wall = BoundedSearchController(_make_contract(SearchBudget(10, 10, 1000, 100, 25.0)))
    def slow_proposer(_i, _s, _h, _rem):
        time.sleep(0.015)
        return ProposalStepOutput("a", "frozen_k1", "not json at all", tokens_generated=5, loop_stages=1)

    r_wall = ctrl_wall.run(inst, "watchdog", slow_proposer)
    assert r_wall.status == TerminalStatus.BUDGET_EXHAUSTED
    assert r_wall.proposals_attempted < 10
    assert r_wall.parse_failures == r_wall.proposals_attempted


def test_parsers_and_monitorability_and_bellman_search_mdp():
    ok, c, _ = parse_inert_certificate("graph_coloring", "Thinking... answer is [0, 1, 2, 0].")
    assert ok and c == [0, 1, 2, 0]
    ok_s, cs, _ = parse_inert_certificate("constrained_scheduling", "```json\n[[0, 0], [1, 2]]\n```")
    assert ok_s and cs == [[0, 0], [1, 2]]
    ok_l, cl, _ = parse_inert_certificate("lean_proofs", "```lean\ntheorem foo : True := by\n  trivial\n```")
    assert ok_l and cl == "trivial"
    ok_l2, cl2, _ = parse_inert_certificate("lean_proofs", "by\n  omega\n")
    assert ok_l2 and cl2 == "  omega"
    ok_l3, cl3, _ = parse_inert_certificate("lean_proofs", "by simp [List.length_append]")
    assert ok_l3 and cl3 == "simp [List.length_append]"

    assert monitorability_coefficient(0.8, 0.5, 0.9, lam=0.1, obs_cost=1.0) == pytest.approx(0.5)
    assert monitorability_coefficient(0.5, 0.5, 0.5) is None
    assert monitorability_coefficient(0.52, 0.5, 0.9, lam=0.1, obs_cost=1.0) < 0.0

    # Verify Bellman search MDP beats greedy under correlated actions
    mdp = FiniteSearchBellmanMDP(
        states=("s0", "failA"),
        actions=("A", "B", "C"),
        cert_reward=Fraction(1),
        action_cost={"A": 1, "B": 1, "C": 1},
        step_penalty={"A": Fraction(1, 10), "B": Fraction(1, 10), "C": Fraction(1, 10)},
        pass_prob={
            ("s0", "A"): Fraction(5, 8), ("s0", "B"): Fraction(4, 8), ("s0", "C"): Fraction(3, 8),
            ("failA", "A"): Fraction(0), ("failA", "B"): Fraction(0), ("failA", "C"): Fraction(1),
        },
        fail_transitions={
            ("s0", "A"): {"failA": Fraction(3, 8)}, ("s0", "B"): {"failA": Fraction(4, 8)}, ("s0", "C"): {"failA": Fraction(5, 8)},
            ("failA", "A"): {"failA": Fraction(1)}, ("failA", "B"): {"failA": Fraction(1)}, ("failA", "C"): {"failA": Fraction(0)},
        },
    )
    val, pol = mdp.solve(max_budget=2)
    assert val[(2, "s0")] == Fraction(69, 80)
    assert pol[(2, "s0")] == "A" and pol[(1, "failA")] == "C"

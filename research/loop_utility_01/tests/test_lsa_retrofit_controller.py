"""Unit tests for Phase B: LSA-02U v1 controller algebra, hash preservation, and Bellman DP."""
from __future__ import annotations

from fractions import Fraction
import pytest

from lsa.canonical import algebra_hash
from lsa.instances import ArchitectureInstance, CarrySpec, ModuleSpec, ProvenanceStatus, ResidualSpec, SupervisionPoint
from lsa.retrofit import (
    ClockVector,
    ControllerSpec,
    FiniteBellmanMDP,
    ObservationAction,
    RetrofitSpec,
    TrajectoryControllerRuntime,
    recurrent_extension_registry,
)
from lsa.schedule import LastKGradient, VisitSymbol, parse_word


def _sample_canonical_instance() -> ArchitectureInstance:
    m0 = ModuleSpec("B0", 2, 1000, 2000, ResidualSpec(1.0, 1.0))
    m1 = ModuleSpec("B1", 2, 1000, 2000, ResidualSpec(1.0, 1.0))
    v0 = VisitSymbol("a", "B0", frozenset({"h"}), "h")
    v1 = VisitSymbol("b", "B1", frozenset({"h"}), "h")
    word = parse_word("(a.b)^2", {"a": v0, "b": v1})
    return ArchitectureInstance(
        name="toy_tied",
        states=frozenset({"h"}),
        modules={"B0": m0, "B1": m1},
        word=word,
        gradient_mask=LastKGradient(4),
        supervision=(SupervisionPoint(3),),
        carry=CarrySpec(),
    )


def test_canonical_algebra_hash_unchanged_and_deterministic():
    inst = _sample_canonical_instance()
    h1 = algebra_hash(inst)
    h2 = algebra_hash(_sample_canonical_instance())
    assert h1 == h2
    assert len(h1) == 64


def test_stage0_anchor_reuse_layer_visit_accounting():
    spec_reuse = RetrofitSpec(12, 15, stage_budget_k=3, granularity="window", integrator="anchored_euler", anchor_beta=0.5, reuse_stage0_anchor=True)
    spec_naive_anchor = RetrofitSpec(12, 15, stage_budget_k=3, granularity="window", integrator="anchored_euler", anchor_beta=0.5, reuse_stage0_anchor=False)
    spec_rk2 = RetrofitSpec(12, 15, stage_budget_k=2, granularity="window", integrator="rk2_midpoint")
    assert spec_reuse.window_width == 4
    assert spec_reuse.expected_window_layer_visits() == 12  # K * m = 3 * 4
    assert spec_naive_anchor.expected_window_layer_visits() == 16  # (K + 1) * m
    assert spec_rk2.expected_window_layer_visits() == 16  # 2 * K * m


def test_controller_spec_requires_baseline_and_hashes_deterministically():
    base = RetrofitSpec(12, 15, stage_budget_k=1, granularity="window", integrator="baseline")
    euler2 = RetrofitSpec(12, 15, stage_budget_k=2, granularity="window", integrator="euler")
    obs_coda = ObservationAction("base_coda", "Z_pre", layer_cost=12, head_cost=1)
    ctrl = ControllerSpec(
        name="select_k2",
        observable_cuts=("Z_pre", "Z_mid"),
        actions={"baseline": base, "euler_k2": euler2},
        baseline_action_id="baseline",
        observation_actions=(obs_coda,),
        decision_rule="signed_utility_positive",
        cost_weight_lambda=0.01,
        budget_limit=40,
    )
    assert len(ctrl.controller_hash()) == 64
    with pytest.raises(ValueError):
        ObservationAction("forged_auth", "Z_pre", layer_cost=0, verifier_cost=0, modifies_authority=True)


def test_three_clocks_rollback_and_candidate_membrane_protection():
    rt = TrajectoryControllerRuntime(initial_candidates=frozenset({"A", "B", "C", "D"}), budget=40)
    rt.create_root_branch("root", "dig0", prelude_layers=8)
    rt.fork_branch("root", "base_b", scratch_bytes=4096)
    rt.step_recurrence("base_b", "dig_base", layer_visits=4)
    rt.observe_coda("base_b", "B", coda_layers=8, head_calls=1)

    # Neural coda observation must NOT alter certified candidates or t_ver!
    assert rt.certified_candidates == frozenset({"A", "B", "C", "D"})
    assert rt.clocks == ClockVector(t_rec=4, t_obs=1, t_ver=0)

    # Fork a candidate loop branch, step, fail external verification, roll back
    rt.fork_branch("root", "loop_b", scratch_bytes=8192)
    rt.step_recurrence("loop_b", "dig_loop1", layer_visits=8)
    rt.observe_coda("loop_b", "C", coda_layers=8, head_calls=1)
    passed = rt.verify_external("loop_b", allowed_by_verifier=frozenset({"A", "B"}), verifier_cost=1)
    assert not passed
    assert rt.certified_candidates == frozenset({"A", "B"})
    clocks_before_rb = rt.clocks
    budget_before_rb = rt.budget_remaining
    rt.rollback_branch("loop_b")

    # Rollback MUST NOT refund clocks or budget!
    assert rt.clocks == clocks_before_rb
    assert rt.budget_remaining == budget_before_rb
    assert rt.clocks == ClockVector(t_rec=12, t_obs=2, t_ver=1)
    assert rt.branches["loop_b"].rolled_back is True


def test_finite_bellman_mdp_beats_static_policies():
    states = ("init", "good", "bad", "win", "lose")
    actions = ("probe", "loop")
    term = {
        "init": Fraction(0),
        "good": Fraction(0),
        "bad": Fraction(0),
        "win": Fraction(1, 2),
        "lose": Fraction(-1, 2),
    }
    costs = {"probe": 1, "loop": 2}
    pens = {"probe": Fraction(1, 20), "loop": Fraction(1, 10)}
    eye = lambda s: {s: Fraction(1)}
    trans = {
        ("init", "probe"): {"good": Fraction(1, 2), "bad": Fraction(1, 2)},
        ("good", "probe"): eye("good"),
        ("bad", "probe"): eye("bad"),
        ("win", "probe"): eye("win"),
        ("lose", "probe"): eye("lose"),
        ("init", "loop"): {"win": Fraction(1, 2), "lose": Fraction(1, 2)},
        ("good", "loop"): {"win": Fraction(4, 5), "lose": Fraction(1, 5)},
        ("bad", "loop"): {"win": Fraction(1, 5), "lose": Fraction(4, 5)},
        ("win", "loop"): eye("win"),
        ("lose", "loop"): eye("lose"),
    }
    mdp = FiniteBellmanMDP(states, actions, term, costs, pens, trans)
    val, pol = mdp.solve(max_budget=3)
    assert val[(3, "init")] == Fraction(1, 20)
    assert pol[(3, "init")] == "probe"
    assert pol[(2, "good")] == "loop"
    assert pol[(2, "bad")] is None
    assert mdp.evaluate_policy(pol, 3, "init") == val[(3, "init")]
    # Always-stop gives 0; always-loop gives -1/10
    assert mdp.evaluate_policy({}, 3, "init") == Fraction(0)
    assert mdp.evaluate_policy({(3, "init"): "loop"}, 3, "init") == Fraction(-1, 10)


def test_recurrent_extension_registry_marks_fill_honestly():
    reg = recurrent_extension_registry()
    names = {r.name for r in reg}
    assert any("Basil-1B (" in n for n in names)
    assert any("Basil-1B-TSD" in n for n in names)
    assert any("FERN-125M" in n for n in names)
    assert any("Huginn-125M" in n for n in names)
    assert any("Ouro-125M" in n for n in names)
    assert any("Foundry-5M Faithful-TRM" in n for n in names)
    for row in reg:
        assert set(row.cells) == {"S", "Phi", "w", "input", "g", "sigma", "pi", "rho"}
        # Every cell is explicitly VERIFIED or FILL
        for cell in row.cells.values():
            assert cell.provenance.status in (ProvenanceStatus.VERIFIED, ProvenanceStatus.FILL)

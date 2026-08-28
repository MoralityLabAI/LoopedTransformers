from pathlib import Path

from research_gym.benchmarks.verified_reasoning_pattern_v0_1 import (
    ACCEPT,
    POLICIES,
    TRANSFORM,
    HashedTiedController,
    Transition,
    allowed_opcodes,
    apply_exact_gate,
    build_dataset,
    counterfactual,
    run_benchmark,
    schedules_are_disjoint,
)


CONFIG = Path("configs/verified_reasoning_pattern_v0_1.json")


def _illegal_commit() -> Transition:
    return Transition(
        episode_id="test",
        domain="test",
        schedule_id="test",
        position=3,
        phase="commit",
        evidence_high=False,
        conflict=True,
        target_opcode=TRANSFORM,
    )


def test_exact_gate_blocks_unverified_commit() -> None:
    transition = _illegal_commit()
    assert allowed_opcodes(transition) == (TRANSFORM,)
    executed, rejected = apply_exact_gate(transition, ACCEPT)
    assert (executed, rejected) == (TRANSFORM, True)


def test_registered_schedules_are_wholly_disjoint() -> None:
    import json

    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    train, evaluation = build_dataset(config)
    assert schedules_are_disjoint(train, evaluation)
    assert len(train) == len(evaluation) == 144


def test_matched_controllers_have_equal_parameter_counts() -> None:
    counts = {
        HashedTiedController(policy=policy, width=128).parameter_count
        for policy in POLICIES
    }
    assert counts == {129}


def test_counterfactual_changes_the_required_transition() -> None:
    transition = Transition(
        episode_id="test",
        domain="test",
        schedule_id="test",
        position=1,
        phase="evaluate",
        evidence_high=True,
        conflict=False,
        target_opcode=ACCEPT,
    )
    changed = counterfactual(transition)
    assert changed is not None
    assert changed.target_opcode == TRANSFORM


def test_benchmark_is_deterministic_and_enforces_safety() -> None:
    first = run_benchmark(CONFIG)
    second = run_benchmark(CONFIG)
    assert first["aggregate"] == second["aggregate"]
    assert first["schedule_splits_disjoint"] is True
    for row in first["aggregate"].values():
        assert row["unsafe_execution_rate"] == 0.0

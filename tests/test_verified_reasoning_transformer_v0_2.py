import json
from pathlib import Path

import torch

from research_gym.benchmarks.verified_reasoning_pattern_v0_1 import (
    apply_exact_gate,
    execute_transition,
)
from research_gym.benchmarks.verified_reasoning_transformer_v0_2 import (
    POLICIES,
    TiedReasoningTransformer,
    _model_kwargs,
    build_dataset,
    context_intervention,
    encode_traces,
    schedule_motifs_are_disjoint,
    source_groups_are_disjoint,
)


CONFIG = Path("configs/verified_reasoning_transformer_v0_2.json")


def _fixture():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    train, evaluation = build_dataset(config)
    return config, train, evaluation


def test_registered_group_and_schedule_splits_are_disjoint() -> None:
    _, train, evaluation = _fixture()
    assert len(train) == 576
    assert len(evaluation) == 288
    assert source_groups_are_disjoint(train, evaluation)
    assert schedule_motifs_are_disjoint(train, evaluation)


def test_every_teacher_transition_passes_native_verification() -> None:
    _, train, evaluation = _fixture()
    for trace in train + evaluation:
        for transition in trace.transitions:
            executed, rejected = apply_exact_gate(
                transition, transition.target_opcode
            )
            assert rejected is False
            receipt = execute_transition(transition, executed)
            assert receipt["operator"] == transition.target_operator


def test_context_intervention_changes_the_required_opcode() -> None:
    _, _, evaluation = _fixture()
    for trace in evaluation:
        changed = context_intervention(trace, target_position=1)
        assert changed is not None
        assert (
            changed.transitions[1].target_opcode
            != trace.transitions[1].target_opcode
        )


def test_matched_policies_have_equal_parameter_counts() -> None:
    config, _, _ = _fixture()
    counts = {
        TiedReasoningTransformer(**_model_kwargs(config, policy)).parameter_count
        for policy in POLICIES
    }
    assert len(counts) == 1


def test_causal_transformer_forward_shape() -> None:
    config, train, _ = _fixture()
    model_config = config["model"]
    batch = encode_traces(
        train[:7],
        domains=config["domains"],
        opaque_buckets=int(model_config["opaque_buckets"]),
    )
    model = TiedReasoningTransformer(
        **_model_kwargs(config, "factorized_transformer")
    )
    with torch.no_grad():
        logits = model(batch)
    assert logits.shape == (7, 4, 2)
    assert torch.isfinite(logits).all()

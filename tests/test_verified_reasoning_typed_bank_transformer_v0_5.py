import hashlib
import json
from dataclasses import replace
from pathlib import Path

import torch

from research_gym.benchmarks.verified_reasoning_typed_bank_transformer_v0_5 import (
    ACCEPT,
    INSTRUCTIONS,
    MODES,
    POLICIES,
    TRANSFORM,
    TiedTypedBankTransformer,
    _flatten,
    _model_kwargs,
    apply_exact_gate,
    build_dataset,
    counterfactual,
    encode_transitions,
    execute_transition,
    instruction_coverage,
    isolated_cross_step_channel_is_verified,
    length_ranges_are_disjoint,
    native_state_compilation_is_verified,
    source_groups_are_disjoint,
)


CONFIG = Path("configs/verified_reasoning_typed_bank_transformer_v0_5.json")
V04_RESULT = Path("data/benchmarks/verified_reasoning_gated_register_transformer_v0_4.json")


def _fixture():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    train, evaluation = build_dataset(config)
    return config, train, evaluation


def _bundle(config, transitions):
    return encode_transitions(
        transitions,
        domains=config["domains"],
        opaque_buckets=int(config["model"]["opaque_buckets"]),
    )


def test_registration_lineage_and_dataset_boundaries_are_frozen() -> None:
    config, train, evaluation = _fixture()
    assert hashlib.sha256(V04_RESULT.read_bytes()).hexdigest() == config["lineage"]["result_sha256"]
    assert len(train) == 384
    assert len(evaluation) == 288
    assert len(_flatten(train)) == 2880
    assert len(_flatten(evaluation)) == 3312
    assert source_groups_are_disjoint(train, evaluation)
    assert length_ranges_are_disjoint(train, evaluation)
    assert {trace.program_length for trace in train} == {6, 7, 8, 9}
    assert {trace.program_length for trace in evaluation} == {10, 11, 12, 13}
    assert instruction_coverage(train)


def test_native_typed_state_machine_replays_exactly() -> None:
    _, train, evaluation = _fixture()
    assert native_state_compilation_is_verified(train + evaluation)
    observed_modes = {
        row.state.mode for row in _flatten(train) if row.state.mode_valid
    }
    assert observed_modes == set(range(len(MODES)))
    assert {row.instruction for row in _flatten(train)} == set(INSTRUCTIONS)


def test_exact_gate_corrects_wrong_proposal_before_execution() -> None:
    _, train, _ = _fixture()
    transition = _flatten(train)[0]
    wrong = TRANSFORM if transition.target_opcode == ACCEPT else ACCEPT
    executed, rejected = apply_exact_gate(transition, wrong)
    assert rejected is True
    assert executed == transition.target_opcode
    assert execute_transition(transition, executed)["verified"] is True


def test_counterfactual_register_change_flips_required_opcode() -> None:
    _, _, evaluation = _fixture()
    changed_pairs = []
    for transition in _flatten(evaluation):
        changed = counterfactual(transition)
        if changed is not None:
            changed_pairs.append((transition, changed))
    assert len(changed_pairs) > 500
    for original, changed in changed_pairs:
        assert original.instruction == changed.instruction
        assert original.evidence == changed.evidence
        assert original.conflict == changed.conflict
        assert original.target_opcode != changed.target_opcode


def test_all_matched_policies_have_equal_parameter_counts() -> None:
    config, _, _ = _fixture()
    counts = {
        TiedTypedBankTransformer(**_model_kwargs(config, policy)).parameter_count
        for policy in POLICIES
    }
    assert len(counts) == 1


def test_bank_ablation_is_structural_and_parameter_matched() -> None:
    config, train, _ = _fixture()
    batch = _bundle(config, _flatten(train)[:12])
    changed = replace(
        batch,
        left=1 - batch.left,
        right=1 - batch.right,
        mode=(batch.mode + 1) % len(MODES),
    )
    torch.manual_seed(509)
    candidate = TiedTypedBankTransformer(
        **_model_kwargs(config, "typed_bank_transformer")
    ).eval()
    torch.manual_seed(509)
    ablated = TiedTypedBankTransformer(
        **_model_kwargs(config, "bank_ablated_transformer")
    ).eval()
    with torch.no_grad():
        candidate_delta = (candidate(batch) - candidate(changed)).abs().max()
        ablated_delta = (ablated(batch) - ablated(changed)).abs().max()
    assert float(candidate_delta) > 0.0
    assert float(ablated_delta) == 0.0
    assert candidate.parameter_count == ablated.parameter_count


def test_state_isolation_and_forward_shape() -> None:
    config, _, evaluation = _fixture()
    transitions = _flatten(evaluation)
    batch = _bundle(config, transitions[:17])
    model = TiedTypedBankTransformer(
        **_model_kwargs(config, "typed_bank_transformer")
    ).eval()
    assert isolated_cross_step_channel_is_verified(model, transitions, config)
    with torch.no_grad():
        logits = model(batch)
    assert logits.shape == (17, 2)
    assert torch.isfinite(logits).all()

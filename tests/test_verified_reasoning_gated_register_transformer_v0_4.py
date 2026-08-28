import hashlib
import json
from dataclasses import replace
from pathlib import Path

import torch

from research_gym.benchmarks.verified_reasoning_gated_register_transformer_v0_4 import (
    POLICIES,
    TiedGatedRegisterTransformer,
    _model_kwargs,
    build_dataset,
    encode_traces,
    isolated_cross_step_channel_is_verified,
    register_compilation_is_verified,
    schedule_motifs_are_disjoint,
    source_groups_are_disjoint,
)


CONFIG = Path("configs/verified_reasoning_gated_register_transformer_v0_4.json")
V03_RESULT = Path("data/benchmarks/verified_reasoning_register_transformer_v0_3.json")


def _fixture():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    train, evaluation = build_dataset(config)
    return config, train, evaluation


def _bundle(config, traces):
    return encode_traces(
        traces,
        domains=config["domains"],
        opaque_buckets=int(config["model"]["opaque_buckets"]),
    )


def test_repair_source_and_fresh_v04_splits_are_frozen() -> None:
    config, train, evaluation = _fixture()
    assert hashlib.sha256(V03_RESULT.read_bytes()).hexdigest() == config["repair_of"]["result_sha256"]
    assert len(train) == 864
    assert len(evaluation) == 576
    assert source_groups_are_disjoint(train, evaluation)
    assert schedule_motifs_are_disjoint(train, evaluation)
    assert all(trace.group_id.startswith("v04-confirmation-") for trace in train + evaluation)


def test_native_register_and_transition_compilation_are_verified() -> None:
    _, train, evaluation = _fixture()
    assert register_compilation_is_verified(train + evaluation)


def test_information_gate_blocks_all_other_state_tokens() -> None:
    config, _, evaluation = _fixture()
    batch = _bundle(config, evaluation[:8])
    model = TiedGatedRegisterTransformer(
        **_model_kwargs(config, "compiled_register_transformer")
    )
    assert isolated_cross_step_channel_is_verified(model, batch)


def test_register_is_the_only_cross_step_input() -> None:
    config, train, _ = _fixture()
    batch = _bundle(config, train[:6])
    flipped = replace(batch, register_evidence=1 - batch.register_evidence)
    torch.manual_seed(321)
    candidate = TiedGatedRegisterTransformer(
        **_model_kwargs(config, "compiled_register_transformer")
    ).eval()
    torch.manual_seed(321)
    ablated = TiedGatedRegisterTransformer(
        **_model_kwargs(config, "register_ablated_transformer")
    ).eval()
    with torch.no_grad():
        candidate_delta = (candidate(batch) - candidate(flipped)).abs().max()
        ablated_delta = (ablated(batch) - ablated(flipped)).abs().max()
    assert float(candidate_delta) > 0.0
    assert float(ablated_delta) == 0.0
    assert candidate.parameter_count == ablated.parameter_count


def test_all_matched_policies_have_equal_parameter_counts() -> None:
    config, _, _ = _fixture()
    counts = {
        TiedGatedRegisterTransformer(**_model_kwargs(config, policy)).parameter_count
        for policy in POLICIES
    }
    assert len(counts) == 1


def test_gated_transformer_forward_shape() -> None:
    config, train, _ = _fixture()
    batch = _bundle(config, train[:7])
    model = TiedGatedRegisterTransformer(
        **_model_kwargs(config, "compiled_register_transformer")
    )
    with torch.no_grad():
        logits = model(batch)
    assert logits.shape == (7, 4, 2)
    assert torch.isfinite(logits).all()

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import torch

from research_gym.benchmarks.verified_reasoning_register_transformer_v0_3 import (
    POLICIES,
    TiedRegisterTransformer,
    _model_kwargs,
    build_dataset,
    context_intervention,
    encode_traces,
    register_compilation_is_verified,
)
from research_gym.benchmarks.verified_reasoning_transformer_v0_2 import (
    schedule_motifs_are_disjoint,
    source_groups_are_disjoint,
)


CONFIG = Path("configs/verified_reasoning_register_transformer_v0_3.json")
V02_RESULT = Path("data/benchmarks/verified_reasoning_transformer_v0_2.json")


def _fixture():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    train, evaluation = build_dataset(config)
    return config, train, evaluation


def test_repair_source_is_frozen_and_new_splits_are_disjoint() -> None:
    config, train, evaluation = _fixture()
    observed = hashlib.sha256(V02_RESULT.read_bytes()).hexdigest()
    assert observed == config["repair_of"]["result_sha256"]
    assert len(train) == 864
    assert len(evaluation) == 576
    assert source_groups_are_disjoint(train, evaluation)
    assert schedule_motifs_are_disjoint(train, evaluation)
    assert all(trace.group_id.startswith("v03-confirmation-") for trace in train + evaluation)
    assert all(not trace.group_id.startswith(("train-group-", "eval-group-")) for trace in train + evaluation)


def test_compiled_register_exactly_matches_previous_evidence() -> None:
    config, train, evaluation = _fixture()
    traces = train[:4] + evaluation[:4]
    assert register_compilation_is_verified(traces)
    bundle = encode_traces(
        traces,
        domains=config["domains"],
        opaque_buckets=int(config["model"]["opaque_buckets"]),
    )
    assert torch.equal(bundle.register_valid[:, 0], torch.zeros(len(traces), dtype=torch.long))
    assert torch.equal(bundle.register_valid[:, 1:], torch.ones((len(traces), 3), dtype=torch.long))
    assert torch.equal(bundle.register_evidence[:, 1:], bundle.evidence[:, :-1])


def test_intervention_recompiles_register_and_flips_target() -> None:
    config, _, evaluation = _fixture()
    trace = evaluation[0]
    changed = context_intervention(trace, target_position=1)
    assert changed is not None
    bundle = encode_traces(
        [trace, changed],
        domains=config["domains"],
        opaque_buckets=int(config["model"]["opaque_buckets"]),
    )
    assert bundle.register_evidence[0, 1] != bundle.register_evidence[1, 1]
    assert bundle.target[0, 1] != bundle.target[1, 1]


def test_matched_policies_have_equal_parameter_counts() -> None:
    config, _, _ = _fixture()
    counts = {
        TiedRegisterTransformer(**_model_kwargs(config, policy)).parameter_count
        for policy in POLICIES
    }
    assert len(counts) == 1


def test_register_ablation_is_structural_and_parameter_matched() -> None:
    config, train, _ = _fixture()
    bundle = encode_traces(
        train[:5],
        domains=config["domains"],
        opaque_buckets=int(config["model"]["opaque_buckets"]),
    )
    flipped = replace(bundle, register_evidence=1 - bundle.register_evidence)
    torch.manual_seed(123)
    candidate = TiedRegisterTransformer(
        **_model_kwargs(config, "compiled_register_transformer")
    ).eval()
    torch.manual_seed(123)
    ablated = TiedRegisterTransformer(
        **_model_kwargs(config, "register_ablated_transformer")
    ).eval()
    with torch.no_grad():
        candidate_delta = (candidate(bundle) - candidate(flipped)).abs().max()
        ablated_delta = (ablated(bundle) - ablated(flipped)).abs().max()
    assert float(candidate_delta) > 0.0
    assert float(ablated_delta) == 0.0
    assert candidate.parameter_count == ablated.parameter_count


def test_tied_register_transformer_forward_shape() -> None:
    config, train, _ = _fixture()
    batch = encode_traces(
        train[:7],
        domains=config["domains"],
        opaque_buckets=int(config["model"]["opaque_buckets"]),
    )
    model = TiedRegisterTransformer(
        **_model_kwargs(config, "compiled_register_transformer")
    )
    with torch.no_grad():
        logits = model(batch)
    assert logits.shape == (7, 4, 2)
    assert torch.isfinite(logits).all()

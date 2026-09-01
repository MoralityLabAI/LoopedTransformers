import torch

from research_gym.neural.candidate_reasoning_shaper import (
    CandidateReasoningConfig,
    CandidateReasoningShaper,
    build_candidate_reasoning_controls,
)


def _config() -> CandidateReasoningConfig:
    return CandidateReasoningConfig(
        d_model=24,
        nhead=4,
        dim_feedforward=48,
        color_channels=8,
        convolution_channels=12,
        dropout=0.0,
    )


def _batch(*, height=4, width=4):
    colors = torch.zeros(2, 2, 2, height, width, dtype=torch.long)
    mask = torch.zeros_like(colors, dtype=torch.bool)
    shapes = torch.zeros(2, 2, 2, 2, dtype=torch.long)
    pair_mask = torch.tensor([[True, True], [True, False]])
    grids = [
        (0, 0, 0, [[1, 2, 0], [0, 1, 2], [2, 0, 1]]),
        (0, 0, 1, [[2, 1, 0], [0, 2, 1], [1, 0, 2]]),
        (0, 1, 0, [[3, 0], [0, 3]]),
        (0, 1, 1, [[0, 3], [3, 0]]),
        (1, 0, 0, [[4, 4, 0]]),
        (1, 0, 1, [[0, 4, 4]]),
    ]
    for batch, pair, role, grid in grids:
        h, w = len(grid), len(grid[0])
        colors[batch, pair, role, :h, :w] = torch.tensor(grid)
        mask[batch, pair, role, :h, :w] = True
        shapes[batch, pair, role] = torch.tensor([h, w])
    candidate_tokens = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]])
    candidate_mask = candidate_tokens != 0
    candidate_flags = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    return (
        colors,
        mask,
        shapes,
        pair_mask,
        candidate_tokens,
        candidate_mask,
        candidate_flags,
    )


def test_forward_shapes_and_auxiliary_visits() -> None:
    model = CandidateReasoningShaper(
        candidate_token_vocabulary_size=32, config=_config()
    )
    output = model(*_batch())
    assert output.logits.shape == output.confidence.shape == (2,)
    assert tuple(value.shape for value in output.auxiliary_logits) == ((2,), (2,))


def test_one_reasoning_block_is_reused_six_times() -> None:
    model = CandidateReasoningShaper(
        candidate_token_vocabulary_size=32, config=_config()
    )
    calls = []
    hook = model.reasoning_block.register_forward_hook(lambda *_: calls.append(1))
    try:
        model(*_batch())
    finally:
        hook.remove()
    assert len(calls) == 6


def test_controls_have_exact_equal_parameter_counts_under_cap() -> None:
    controls = build_candidate_reasoning_controls(
        candidate_token_vocabulary_size=346
    )
    counts = {policy: model.unique_parameter_count() for policy, model in controls.items()}
    assert len(set(counts.values())) == 1
    assert next(iter(counts.values())) < 1_500_000
    assert controls["single_visit"].visits == 1


def test_spatial_arrangement_changes_representation() -> None:
    torch.manual_seed(211)
    model = CandidateReasoningShaper(
        candidate_token_vocabulary_size=32, config=_config()
    ).eval()
    batch = list(_batch())
    changed = batch[0].clone()
    active = changed[0, 0, 0, :3, :3].clone().flatten().flip(0).reshape(3, 3)
    changed[0, 0, 0, :3, :3] = active
    with torch.no_grad():
        first = model(*batch).logits
        batch[0] = changed
        second = model(*batch).logits
    assert not torch.allclose(first[0], second[0], rtol=0.0, atol=1e-7)


def test_candidate_tokens_change_compatibility_logit() -> None:
    torch.manual_seed(223)
    model = CandidateReasoningShaper(
        candidate_token_vocabulary_size=32, config=_config()
    ).eval()
    batch = list(_batch())
    changed = batch[4].clone()
    changed[0, :3] = torch.tensor([6, 7, 8])
    with torch.no_grad():
        first = model(*batch).logits
        batch[4] = changed
        second = model(*batch).logits
    assert not torch.allclose(first[0], second[0], rtol=0.0, atol=1e-7)


def test_shared_task_candidate_batch_matches_repeated_task_encoding() -> None:
    torch.manual_seed(227)
    model = CandidateReasoningShaper(
        candidate_token_vocabulary_size=32, config=_config()
    ).eval()
    batch = _batch()
    repeated = tuple(
        value[:1].expand((2,) + value.shape[1:]).clone() for value in batch[:4]
    ) + batch[4:]
    shared = tuple(value[:1] for value in batch[:4]) + batch[4:]
    with torch.no_grad():
        repeated_logits = model(*repeated).logits
        shared_logits = model(
            *shared, candidate_task_index=torch.tensor([0, 0])
        ).logits
    torch.testing.assert_close(repeated_logits, shared_logits, rtol=0.0, atol=1e-6)


def test_padding_is_invariant() -> None:
    torch.manual_seed(239)
    model = CandidateReasoningShaper(
        candidate_token_vocabulary_size=32, config=_config()
    ).eval()
    compact = _batch(height=4, width=4)
    padded = _batch(height=9, width=10)
    with torch.no_grad():
        first = model(*compact).logits
        second = model(*padded).logits
    torch.testing.assert_close(first, second, rtol=0.0, atol=1e-6)


def test_output_ablation_removes_output_dependence() -> None:
    torch.manual_seed(211)
    model = CandidateReasoningShaper(
        candidate_token_vocabulary_size=32,
        policy="demo_output_ablated",
        config=_config(),
    ).eval()
    batch = list(_batch())
    changed = batch[0].clone()
    changed[:, :, 1] = torch.where(
        batch[1][:, :, 1], (changed[:, :, 1] + 4) % 10, changed[:, :, 1]
    )
    with torch.no_grad():
        first = model(*batch).logits
        batch[0] = changed
        second = model(*batch).logits
    torch.testing.assert_close(first, second, rtol=0.0, atol=0.0)


def test_auxiliary_loss_reaches_spatial_and_reasoning_parameters() -> None:
    torch.manual_seed(211)
    model = CandidateReasoningShaper(
        candidate_token_vocabulary_size=32, config=_config()
    )
    output = model(*_batch())
    loss = sum(value.square().mean() for value in output.auxiliary_logits)
    loss.backward()
    for parameter in (
        model.grid_encoder.convolutions[0].weight,
        model.reasoning_block.linear1.weight,
        model.candidate_encoder.embedding.weight,
    ):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum().item() > 0

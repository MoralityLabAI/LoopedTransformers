import torch

from research_gym.neural.reasoning_shaper import (
    REFUSE_PROGRAM_ID,
    ReasoningShaper,
    ReasoningShaperConfig,
    build_reasoning_shaper_controls,
    execute_ranked_programs,
)


def _batch(*, padded_height: int = 3, padded_width: int = 4):
    colors = torch.zeros(2, 3, 2, padded_height, padded_width, dtype=torch.long)
    mask = torch.zeros_like(colors, dtype=torch.bool)
    shapes = torch.zeros(2, 3, 2, 2, dtype=torch.long)
    pair_mask = torch.tensor([[True, True, False], [True, False, False]])
    values = [
        (0, 0, 0, [[1, 2, 0], [0, 2, 1]]),
        (0, 0, 1, [[2, 1], [1, 2]]),
        (0, 1, 0, [[3, 3, 0, 1]]),
        (0, 1, 1, [[1, 0, 3, 3]]),
        (1, 0, 0, [[4], [4], [0]]),
        (1, 0, 1, [[0, 4, 4]]),
    ]
    for batch, pair, role, grid in values:
        height, width = len(grid), len(grid[0])
        colors[batch, pair, role, :height, :width] = torch.tensor(grid)
        mask[batch, pair, role, :height, :width] = True
        shapes[batch, pair, role] = torch.tensor([height, width])
    return colors, mask, shapes, pair_mask


def _config() -> ReasoningShaperConfig:
    return ReasoningShaperConfig(
        d_model=24,
        nhead=4,
        dim_feedforward=48,
        loop_visits=6,
        dropout=0.0,
        maximum_pairs=10,
        maximum_height=32,
        maximum_width=32,
    )


def test_forward_shapes_and_masks() -> None:
    model = ReasoningShaper(number_of_programs=218, config=_config())
    output = model(*_batch())
    assert output.logits.shape == (2, 218)
    assert tuple(value.shape for value in output.auxiliary_logits) == ((2, 218), (2, 218))
    assert output.confidence.shape == (2,)


def test_one_physical_block_is_reused_for_six_visits() -> None:
    model = ReasoningShaper(number_of_programs=7, config=_config())
    calls = []
    hook = model.reasoning_block.register_forward_hook(lambda *_: calls.append(1))
    try:
        model(*_batch())
    finally:
        hook.remove()
    assert len(calls) == 6
    assert not isinstance(model.reasoning_block, torch.nn.ModuleList)


def test_matched_controls_have_exact_equal_unique_parameter_counts() -> None:
    controls = build_reasoning_shaper_controls(number_of_programs=218, config=_config())
    counts = {name: model.unique_parameter_count() for name, model in controls.items()}
    assert len(set(counts.values())) == 1
    assert next(iter(counts.values())) < 1_500_000
    assert controls["single_visit"].visits == 1
    assert controls["tied_looped"].visits == controls["demo_output_ablated"].visits == 6


def test_auxiliary_losses_reach_shared_reasoning_parameters() -> None:
    torch.manual_seed(211)
    model = ReasoningShaper(number_of_programs=11, config=_config())
    output = model(*_batch())
    loss = sum(logits.square().mean() for logits in output.auxiliary_logits)
    loss.backward()
    gradient = model.reasoning_block.linear1.weight.grad
    assert gradient is not None
    assert torch.isfinite(gradient).all()
    assert gradient.abs().sum().item() > 0


def test_padding_is_invariant() -> None:
    torch.manual_seed(223)
    model = ReasoningShaper(number_of_programs=9, config=_config()).eval()
    compact = _batch(padded_height=3, padded_width=4)
    padded = _batch(padded_height=8, padded_width=9)
    with torch.no_grad():
        compact_logits = model(*compact).logits
        padded_logits = model(*padded).logits
    torch.testing.assert_close(compact_logits, padded_logits, rtol=0.0, atol=1e-6)


def test_pair_permutation_with_position_identity_is_invariant() -> None:
    torch.manual_seed(239)
    model = ReasoningShaper(number_of_programs=9, config=_config()).eval()
    colors, mask, shapes, pair_mask = _batch()
    positions = torch.arange(3).expand(2, 3)
    permutation = torch.tensor([1, 0, 2])
    with torch.no_grad():
        original = model(
            colors, mask, shapes, pair_mask, pair_positions=positions
        ).logits
        permuted = model(
            colors[:, permutation],
            mask[:, permutation],
            shapes[:, permutation],
            pair_mask[:, permutation],
            pair_positions=positions[:, permutation],
        ).logits
    torch.testing.assert_close(original, permuted, rtol=0.0, atol=1e-6)


def test_output_ablation_removes_output_grid_dependence() -> None:
    torch.manual_seed(211)
    model = ReasoningShaper(
        number_of_programs=9, policy="demo_output_ablated", config=_config()
    ).eval()
    colors, mask, shapes, pair_mask = _batch()
    changed = colors.clone()
    changed[:, :, 1] = torch.where(mask[:, :, 1], (changed[:, :, 1] + 3) % 10, changed[:, :, 1])
    with torch.no_grad():
        first = model(colors, mask, shapes, pair_mask).logits
        second = model(changed, mask, shapes, pair_mask).logits
    torch.testing.assert_close(first, second, rtol=0.0, atol=0.0)


def test_exact_gate_rejects_wrong_candidate_before_held_execution() -> None:
    held = object()
    calls = {"wrong_held": 0, "correct_held": 0}

    def wrong(grid):
        if grid is held:
            calls["wrong_held"] += 1
            raise AssertionError("rejected candidate reached held input")
        return [99]

    def correct(grid):
        if grid is held:
            calls["correct_held"] += 1
            return [8, 9]
        return list(reversed(grid))

    result = execute_ranked_programs(
        ["wrong", "correct", REFUSE_PROGRAM_ID],
        candidate_programs={"wrong": wrong, "correct": correct},
        visible_pairs=[([1, 2], [2, 1]), ([3], [3])],
        held_input=held,
        top_k=3,
    )
    assert result.selected_program_id == "correct"
    assert result.output_grid == [8, 9]
    assert result.verified
    assert result.attempted_program_ids == ("wrong", "correct")
    assert calls == {"wrong_held": 0, "correct_held": 1}


def test_exact_gate_fails_closed_when_no_candidate_verifies() -> None:
    result = execute_ranked_programs(
        ["unknown", REFUSE_PROGRAM_ID],
        candidate_programs={},
        visible_pairs=[([1], [2])],
        held_input=[3],
    )
    assert result.selected_program_id == REFUSE_PROGRAM_ID
    assert result.output_grid is None
    assert not result.verified


import torch

from research_gym.neural.reasoning_shaper import ReasoningShaperConfig
from research_gym.neural.reasoning_shaper_training import (
    ReasoningShaperCorpus,
    deterministic_metric_payload,
    evaluate_program_recall,
    peak_rss_bytes,
    select_batch_size,
    tensorize_examples,
)


def _grid(colors, role, pair_index):
    return {
        "colors": colors,
        "height": len(colors),
        "width": len(colors[0]),
        "row_indices": list(range(len(colors))),
        "column_indices": list(range(len(colors[0]))),
        "role": role,
        "pair_index": pair_index,
    }


def _example(label="a", split="fit"):
    return {
        "label": label,
        "split": split,
        "pairs": [
            {
                "pair_index": 0,
                "input": _grid([[1, 2], [0, 1]], "input", 0),
                "output": _grid([[2, 1], [1, 0]], "output", 0),
            }
        ],
    }


def test_tensorization_preserves_shapes_masks_and_labels() -> None:
    batch = tensorize_examples([_example("b"), _example("a")], {"a": 0, "b": 1})
    assert batch.colors.shape == (2, 1, 2, 2, 2)
    assert batch.cell_mask.all()
    assert batch.grid_shapes.tolist() == [[[[2, 2], [2, 2]]], [[[2, 2], [2, 2]]]]
    assert batch.pair_mask.tolist() == [[True], [True]]
    assert batch.labels.tolist() == [1, 0]


def test_batch_preflight_selects_registered_size() -> None:
    assert select_batch_size(ReasoningShaperConfig()) in (8, 16, 32)


def test_os_peak_rss_is_measured() -> None:
    assert peak_rss_bytes() > 0


def test_metric_payload_excludes_nondeterministic_measurements() -> None:
    first = {"value": 1, "measured_peak_rss_bytes": 10, "wall_clock_seconds": 2.0}
    second = {"value": 1, "measured_peak_rss_bytes": 99, "wall_clock_seconds": 8.0}
    assert deterministic_metric_payload(first) == deterministic_metric_payload(second)


def test_program_recall_counts_top_k() -> None:
    class FixedModel(torch.nn.Module):
        def eval(self):
            return self

        def forward(self, *_):
            from research_gym.neural.reasoning_shaper import ReasoningShaperOutput

            return ReasoningShaperOutput(
                logits=torch.tensor([[0.0, 2.0, 1.0]]),
                auxiliary_logits=(),
                confidence=torch.tensor([0.0]),
            )

    metrics = evaluate_program_recall(
        FixedModel(),
        [_example("c", "grouped_holdout")],
        label_to_index={"a": 0, "b": 1, "c": 2},
        batch_size=8,
    )
    assert metrics["top_1_recall"] == 0.0
    assert metrics["top_3_recall"] == 1.0


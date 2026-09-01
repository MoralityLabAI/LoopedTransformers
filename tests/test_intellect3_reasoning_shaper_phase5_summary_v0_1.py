from research_gym.scripts.summarize_intellect3_reasoning_shaper_phase5_v0_1 import (
    program_label_support,
)


def test_label_support_distinguishes_unseen_exact_ids_from_supported_families() -> None:
    rows = [
        {
            "split": "fit",
            "label": "family|parameter@fit",
            "base_program_id": "family",
        },
        {
            "split": "grouped_holdout",
            "label": "family|parameter@held",
            "base_program_id": "family",
        },
        {
            "split": "grouped_holdout",
            "label": "REFUSE",
            "base_program_id": "REFUSE",
        },
        {"split": "fit", "label": "REFUSE", "base_program_id": "REFUSE"},
    ]
    exact = program_label_support(rows, field="label")
    family = program_label_support(rows, field="base_program_id")
    assert exact["unsupported_grouped_holdout_labels"] == [
        "family|parameter@held"
    ]
    assert exact["unsupported_grouped_holdout_rows"] == 1
    assert family["unsupported_grouped_holdout_labels"] == []
    assert family["unsupported_grouped_holdout_rows"] == 0


from pathlib import Path

import research_gym.benchmarks.intellect3_reasoning_shaper_dataset_v0_1 as dataset
from research_gym.benchmarks.intellect3_reasoning_shaper_v0_1 import (
    ReasoningShaperSealError,
)


ROOT = Path(__file__).resolve().parents[1]
TRAINING_PROFILE = (
    ROOT / "data" / "benchmarks" / "intellect3_logic_arc_agi_training_profile_v0_1.json"
)


def _expect_seal(callable_object: object, message: str) -> None:
    try:
        callable_object()  # type: ignore[operator]
    except ReasoningShaperSealError as error:
        assert message in str(error)
    else:
        raise AssertionError("expected ReasoningShaperSealError")


def test_evaluation_request_is_rejected_before_any_io() -> None:
    missing = Path("this-path-must-not-be-read")
    _expect_seal(
        lambda: dataset.build_reasoning_shaper_dataset(
            config_path=missing,
            receipt_path=missing,
            training_questions_path=missing,
            training_profile_path=missing,
            input_seal_path=missing,
            dataset_output_path=missing,
            manifest_output_path=missing,
            split_name="evaluation",
        ),
        "sealed to the training split",
    )


def test_missing_sanitized_training_questions_fail_closed() -> None:
    _expect_seal(
        lambda: dataset.load_training_question_rows(
            ROOT / ".venv" / "intellect3-cache" / "missing-training-only.jsonl",
            TRAINING_PROFILE,
        ),
        "refusing monolithic parquet access",
    )


def test_source_splits_are_deterministic_and_rare_programs_are_fit_only() -> None:
    programs = {source_index: "common" for source_index in range(10)}
    programs[10] = "rare-a"
    programs[11] = "rare-b"
    first, rare = dataset.assign_source_splits(programs, seed=211)
    second, second_rare = dataset.assign_source_splits(programs, seed=211)
    assert first == second
    assert rare == second_rare
    assert first[10] == first[11] == "fit"
    assert {"fit", "calibration", "grouped_holdout"} <= set(first.values())


def test_pair_encoding_contains_every_model_coordinate_field() -> None:
    pairs = [([[1, 2], [3, 4]], [[4, 3], [2, 1]])]
    encoded = dataset.encode_pairs(pairs)
    assert dataset.decode_pairs(encoded) == pairs
    for role in ("input", "output"):
        grid = encoded[0][role]
        assert grid["role"] == role
        assert grid["pair_index"] == 0
        assert grid["height"] == grid["width"] == 2
        assert grid["row_indices"] == [0, 1]
        assert grid["column_indices"] == [0, 1]


def test_duplicate_demonstrations_collapse_before_splitting() -> None:
    pairs = [([[1, 2]], [[2, 1]])]
    records = [
        {
            "source_index": source_index,
            "question_hash": f"hash-{source_index}",
            "pairs": pairs,
            "label": "arc.v023/flip_h",
            "base_program_id": "arc.v023/flip_h",
        }
        for source_index in (11, 19)
    ]
    collapsed = dataset.collapse_duplicate_records(records)
    assert len(collapsed) == 1
    assert collapsed[0]["source_index"] == 11
    assert collapsed[0]["source_indices"] == [11, 19]
    assert collapsed[0]["question_hashes"] == ["hash-11", "hash-19"]


def test_augmentation_candidates_are_bounded_and_byte_deterministic() -> None:
    pairs = [
        ([[1, 2, 3]], [[3, 2, 1]]),
        ([[4, 0, 5]], [[5, 0, 4]]),
    ]
    first = dataset.augmentation_candidates(pairs, source_index=2256, seed=223)
    second = dataset.augmentation_candidates(pairs, source_index=2256, seed=223)
    assert first == second
    assert 5 <= len(first) <= 7
    assert {family for family, _, _ in first} >= {
        "demonstration_order",
        "color_bijection",
        "whole_task_symmetry",
        "zero_border",
    }
    assert len({dataset.canonical_pairs_sha256(candidate) for _, _, candidate in first}) == len(
        first
    )

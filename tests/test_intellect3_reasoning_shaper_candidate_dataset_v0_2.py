from research_gym.benchmarks.intellect3_reasoning_shaper_candidate_dataset_v0_2 import (
    candidate_tokens,
    evaluate_candidate_families,
    select_candidate_examples,
)


def test_candidate_tokens_are_stable_and_parameter_hash_free() -> None:
    tokens = candidate_tokens(
        "arc.v023/crop_unique_monochrome_frame",
        preserve_colors=False,
        learned=True,
    )
    assert tokens == [
        "crop",
        "unique",
        "monochrome",
        "frame",
        "color-map-eligible",
        "catalog-parameterized",
    ]
    assert not any("@" in token for token in tokens)


def test_visible_copy_family_is_compatible() -> None:
    pairs = [([[1, 2], [0, 1]], [[1, 2], [0, 1]])]
    families = evaluate_candidate_families(pairs)
    copy = next(
        value for value in families if value["base_program_id"] == "arc.v023/copy"
    )
    assert copy["compatible"]
    assert copy["compatibility_mode"] == "direct"
    assert copy["visible_similarity"] == 1.0


def test_selection_is_bounded_and_deterministic() -> None:
    families = [
        {
            "base_program_id": f"family-{index}",
            "candidate_tokens": ["family", str(index)],
            "compatible": index == 0,
            "compatibility_mode": "direct" if index == 0 else "none",
            "visible_similarity": 1.0 - index / 100,
            "catalog_instances": 1,
            "preserve_colors": False,
            "catalog_parameterized": False,
            "source_function": f"family_{index}",
        }
        for index in range(30)
    ]
    first = select_candidate_examples(
        families,
        task_sha256="task",
        maximum_hard_negatives=15,
        maximum_easy_negatives=4,
    )
    second = select_candidate_examples(
        families,
        task_sha256="task",
        maximum_hard_negatives=15,
        maximum_easy_negatives=4,
    )
    assert first == second
    assert len(first) == 20
    assert sum(value["compatible"] for value in first) == 1
    assert {value["selection"] for value in first} == {
        "positive",
        "hard_negative",
        "easy_negative",
    }


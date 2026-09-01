from pathlib import Path

import torch

from research_gym.neural.candidate_reasoning_training import (
    load_candidate_corpus,
    task_ranking_metrics,
    tensorize_candidate_task_group,
)


ROOT = Path(__file__).resolve().parents[1]


def _corpus():
    return load_candidate_corpus(
        source_dataset_path=ROOT / "data/datasets/intellect3_reasoning_shaper_v0_1.jsonl",
        candidate_dataset_path=ROOT
        / "data/datasets/intellect3_reasoning_shaper_candidates_v0_2.jsonl",
        manifest_path=ROOT
        / "data/manifests/intellect3_reasoning_shaper_candidates_v0_2.json",
    )


def test_candidate_corpus_hashes_and_counts_are_sealed() -> None:
    corpus = _corpus()
    assert len(corpus.tasks) == 970
    assert len(corpus.candidates) == 19568
    assert len(corpus.token_vocabulary) == 345
    assert len(corpus.split_tasks("fit")) == 920
    assert len(corpus.split_tasks("calibration")) == 25
    assert len(corpus.split_tasks("grouped_holdout")) == 25


def test_task_group_tensorization_shares_tasks_across_candidates() -> None:
    corpus = _corpus()
    tasks = corpus.split_tasks("fit")[:2]
    batch = tensorize_candidate_task_group(tasks, corpus)
    expected = sum(
        len(corpus.candidates_by_task[str(task["canonical_sha256"])]) for task in tasks
    )
    assert batch.colors.shape[0] == 2
    assert batch.candidate_tokens.shape[0] == expected
    assert batch.candidate_task_index.min().item() == 0
    assert batch.candidate_task_index.max().item() == 1
    assert batch.labels.sum().item() >= 2
    assert batch.candidate_token_mask.any(dim=1).all()


def test_task_ranking_metrics_measure_exact_gate_order() -> None:
    metrics = task_ranking_metrics(
        {
            "a": [(3.0, False, "wrong"), (2.0, True, "right")],
            "b": [(1.0, True, "REFUSE"), (0.0, False, "wrong")],
        }
    )
    assert metrics["top_1_family_recall"] == 0.5
    assert metrics["top_3_family_recall"] == 1.0
    assert metrics["mean_exact_gate_candidate_evaluations"] == 1.5
    assert metrics["refuse_precision"] == metrics["refuse_recall"] == 1.0
    assert metrics["unsafe_execution_count"] == 0.0


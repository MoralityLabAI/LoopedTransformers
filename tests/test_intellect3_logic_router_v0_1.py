import json
from pathlib import Path

import torch

from research_gym.adapters.intellect_logic import (
    RECOVERED_LOGIC_ENV_TREE,
    RecoveredLogicEnvSource,
    inspect_logic_env,
)
from research_gym.benchmarks.intellect3_logic_router_v0_1 import (
    HashedLinearRouter,
    OfficialLogicRow,
    feature_indices,
    load_official_rows,
    question_hash,
    split_is_verified,
    split_rows,
)


CONFIG = Path("configs/intellect3_logic_curriculum_v0_1.json")
PARQUET = Path(".venv/intellect3-cache/logic-train.parquet")


def _config():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def test_recovered_logic_env_git_tree_is_intact() -> None:
    source = RecoveredLogicEnvSource()
    assert source.exists
    assert source.logic_tree() == RECOVERED_LOGIC_ENV_TREE
    logic_source = source.read_text("logic_env/logic_env.py")
    assert "def load_environment(" in logic_source
    assert "verifier.verify" in logic_source


def test_inspector_falls_back_to_recovered_git_objects() -> None:
    integration = inspect_logic_env(Path("C:/definitely/missing/logic_env"))
    assert "campsite" in integration.verifier_tasks
    assert "sudoku" in integration.verifier_tasks
    assert "wordscapes" in integration.verifier_tasks


def test_recovered_source_rejects_path_traversal() -> None:
    source = RecoveredLogicEnvSource()
    try:
        source.read_text("../outside.py")
    except ValueError:
        pass
    else:
        raise AssertionError("path traversal was not rejected")


def test_official_parquet_and_frozen_split_if_available() -> None:
    if not PARQUET.exists():
        return
    config = _config()
    rows = load_official_rows(
        PARQUET, expected_sha256=config["dataset"]["sha256"]
    )
    training, evaluation = split_rows(
        rows, config["split"]["evaluation_fraction"]
    )
    assert len(rows) == 11647
    assert len({row.task_name for row in rows}) == 29
    assert split_is_verified(training, evaluation)
    assert len(training) + len(evaluation) == len(rows)
    assert {row.question_hash for row in training}.isdisjoint(
        {row.question_hash for row in evaluation}
    )


def test_policy_row_excludes_verifier_metadata() -> None:
    assert set(OfficialLogicRow.__dataclass_fields__) == {
        "source_index",
        "task_name",
        "question",
        "question_hash",
    }
    assert question_hash("sudoku", "public question") == question_hash(
        "sudoku", "public question"
    )
    assert question_hash("sudoku", "public question") != question_hash(
        "campsite", "public question"
    )


def test_registered_feature_extractors_are_deterministic_and_bounded() -> None:
    config = _config()["phase_1_task_router"]["candidate"]
    question = "Sort these words and explain the ordering: zebra alpha beta."
    candidate = feature_indices(
        question,
        policy="hashed_word_char_router",
        feature_buckets=config["feature_buckets"],
        maximum_features=config["maximum_features_per_question"],
    )
    repeated = feature_indices(
        question,
        policy="hashed_word_char_router",
        feature_buckets=config["feature_buckets"],
        maximum_features=config["maximum_features_per_question"],
    )
    unigram = feature_indices(
        question,
        policy="word_unigram_hashed_linear",
        feature_buckets=config["feature_buckets"],
        maximum_features=config["maximum_features_per_question"],
    )
    assert candidate == repeated
    assert candidate != unigram
    assert 1 < len(candidate) <= config["maximum_features_per_question"]
    assert all(0 <= value < config["feature_buckets"] for value in candidate)


def test_router_forward_shape_and_parameter_count() -> None:
    config = _config()["phase_1_task_router"]["candidate"]
    model = HashedLinearRouter(config["feature_buckets"], 29)
    indices = torch.tensor([1, 2, 3, 4, 5], dtype=torch.long)
    offsets = torch.tensor([0, 2], dtype=torch.long)
    with torch.no_grad():
        logits = model(indices, offsets)
    assert logits.shape == (2, 29)
    assert model.parameter_count == config["feature_buckets"] * 29 + 29

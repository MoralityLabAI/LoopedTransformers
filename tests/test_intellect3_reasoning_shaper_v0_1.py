import json
from pathlib import Path

import pytest

from research_gym.benchmarks.intellect3_reasoning_shaper_v0_1 import (
    ReasoningShaperSealError,
    load_and_validate_frozen_teacher_receipt,
    require_training_split,
    validate_frozen_teacher_receipt,
)


ROOT = Path(__file__).resolve().parents[1]
RECEIPT_PATH = (
    ROOT
    / "data"
    / "benchmarks"
    / "intellect3_logic_solver_tranche_v0_23_training_iteration_153.json"
)


def test_dataset_access_accepts_training_split() -> None:
    assert require_training_split("training") == "training"


@pytest.mark.parametrize("split_name", ["evaluation", "eval", "validation", ""])
def test_dataset_access_refuses_every_non_training_split(split_name: str) -> None:
    with pytest.raises(ReasoningShaperSealError, match="sealed to the training split"):
        require_training_split(split_name)


def test_frozen_iteration_153_receipt_matches_exact_checkpoint() -> None:
    receipt = load_and_validate_frozen_teacher_receipt(RECEIPT_PATH)
    assert receipt["correct"] + receipt["unsafe_or_unparseable_outputs"] == 313


def test_frozen_receipt_validator_rejects_repaired_checkpoint() -> None:
    receipt = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    receipt["correct"] += 1
    with pytest.raises(ReasoningShaperSealError, match="receipt mismatch"):
        validate_frozen_teacher_receipt(receipt)

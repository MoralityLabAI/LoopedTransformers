from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping


class ReasoningShaperSealError(RuntimeError):
    """Raised when an immutable experiment boundary is violated."""


def require_training_split(split_name: str) -> str:
    """Return the canonical split or refuse all non-training access."""

    normalized = split_name.strip().lower()
    if normalized != "training":
        raise ReasoningShaperSealError(
            "Intellect-3 reasoning-shaper data access is sealed to the training split"
        )
    return normalized


def validate_frozen_teacher_receipt(receipt: Mapping[str, Any]) -> None:
    """Assert the exact iteration-153 teacher checkpoint used by this study."""

    expected = {
        "split": "training",
        "rows": 313,
        "correct": 182,
        "unsafe_or_unparseable_outputs": 131,
        "evaluation_target_leakage": False,
    }
    mismatches = {
        key: {"expected": value, "actual": receipt.get(key)}
        for key, value in expected.items()
        if receipt.get(key) != value
    }
    correct = receipt.get("correct")
    refusals = receipt.get("unsafe_or_unparseable_outputs")
    if isinstance(correct, int) and isinstance(refusals, int):
        if correct + refusals != expected["rows"]:
            mismatches["partition"] = {
                "expected": expected["rows"],
                "actual": correct + refusals,
            }
    else:
        mismatches["partition"] = {
            "expected": expected["rows"],
            "actual": None,
        }
    if mismatches:
        raise ReasoningShaperSealError(
            "Frozen iteration-153 teacher receipt mismatch: "
            + json.dumps(mismatches, sort_keys=True)
        )


def load_and_validate_frozen_teacher_receipt(path: Path) -> dict[str, Any]:
    receipt = json.loads(path.read_text(encoding="utf-8"))
    validate_frozen_teacher_receipt(receipt)
    return receipt

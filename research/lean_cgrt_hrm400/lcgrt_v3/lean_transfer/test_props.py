"""A smaller auxiliary context must preserve explicit proof and goal dependencies."""

import pytest

from lcgrt_v3.lean_router.actions import bind

from .prop_slice import reduce_props


def test_unused_predicate_chain():
    row = bind(
        {
            "context": "def unused : Prop := True\ndef hidden : Prop := unused\ndef required : Prop := True\ndef x : Nat := 1\n",
            "reduced": None,
            "attempts": ["theorem goal : required := by trivial"],
        },
        "k",
    )
    result, names = reduce_props(row, "k")
    assert names == ["hidden", "unused"]
    assert "def required" in result["context"] and "def x" in result["context"]
    assert result["attempts"] == row["attempts"] and result["key"] != row["key"]
    with pytest.raises(ValueError):
        reduce_props({**row, "context": ""}, "k")

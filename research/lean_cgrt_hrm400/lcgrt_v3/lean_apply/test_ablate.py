"""Paired hint removal changes only the allowed lists."""

import pytest

from .ablate import variants
from .parents import packet


@pytest.mark.parametrize("limit", [0, 4, True])
def test_bad_limit(limit):
    with pytest.raises(ValueError, match="limit"):
        packet(None, None, limit)


def test_matched_hints():
    trials = list(variants("base", ["left_hint", "right_hint"]))
    assert [p.premises for p in trials] == [
        ("base", "left_hint", "right_hint"),
        ("base", "left_hint"),
        ("base", "right_hint"),
        ("base",),
    ]
    for plan in trials:
        assert plan.proof[0].startswith("apply base <;> first | rfl | assumption | ")
        for name in ["left_hint", "right_hint"]:
            assert plan.proof[0].count(name) == 2 * int(name in plan.premises)
    with pytest.raises(ValueError):
        list(variants("base", ["one"]))

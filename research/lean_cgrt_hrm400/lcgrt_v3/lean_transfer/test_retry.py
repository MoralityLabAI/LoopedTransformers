"""Reduced contexts keep the actual theorem, all programs and referenced prior lemmas."""

import pytest

from lcgrt_v3.lean_compose.batch import request
from lcgrt_v3.lean_compose.rules import Plan
from lcgrt_v3.lean_mesh.context import Problem

from .retry import reduce


def test_same_declaration_and_explicit_hints():
    prefix = "import Mathlib\nlemma spare : True := trivial\nlemma needed : True := trivial\ntheorem goal : True := by\n"
    p = Problem("case", "Demo", "goal", 4, "Demo.lean", "", prefix, ("Mathlib",))
    inp = request(p, [Plan("apply", ("exact needed",))])
    out, details = reduce(p, inp)
    assert "spare" not in out["context"] and "needed" in out["context"]
    assert inp["attempts"] == out["attempts"]
    assert len(details["removed"]) == 1 and out["key"] != inp["key"]
    with pytest.raises(ValueError):
        reduce(p, {**inp, "key": "wrong"})

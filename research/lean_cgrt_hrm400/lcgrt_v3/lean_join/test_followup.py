"""Checks for the corrected renderer, projections and the fallback template."""

from copy import deepcopy

import pytest

from .binding import binders, term
from .dispatch import least
from .index import variables
from .operator_search import render
from .repair import compare
from .spine import directions, rank
from .test_join import T, record


def test_unicode_binders():
    header = "(x y' z₁ : α) (h₀' : x = y')"
    assert variables(header) == ["x"]
    assert binders(header) == ["x", "y'", "z₁", "h₀'"]
    assert binders("(tmpJoinCode191x : α) (x' : β)") == ["tmpJoinCode191x", "x'"]
    t = {"header": header + " : ∃ a, P a ∧ Q a"}
    assert term(t, "P.intro", {"P.intro": ["x", "foo", "z₁", "y'"]}) == "(_root_.P.intro x _ z₁ y')"
    with pytest.raises(ValueError):
        term(t, "P.bad", {})


def test_controlled_fix():
    pair = [["a", []], ["b", []]]

    def submit(src):
        return record("a _" in src)

    result, proofs = compare(T, [pair], {"a": ["x'"], "b": []}, submit)
    assert result["results"]["original"]["proof"] is None
    assert result["results"]["corrected"]["proof"] in proofs
    assert len(result["trials"]) == 2


def test_projection_and_operator_matching():
    a = ["P", ["F", "$0"]]
    b = ["Q", ["F", "$0"]]
    d = list(directions(["Iff", a, b], []))
    assert d[1:] == [(a, [b], "mpr"), (b, [a], "mp")]
    index = {"P": [("p", a, [], "")], "Q": [("q", b, [], ""), ("r", ["Q", ["G", "$0"]], [], "")]}
    goals = [{"shape": [p, "?"], "target": p + " ?w", "facts": []} for p in "PQ"]
    assert rank(index, goals) == [[["p", ""], ["q", ""]]]
    other = deepcopy(goals)
    other[0]["shape"][1] = "%"
    assert not rank(index, other)
    with pytest.raises(ValueError):
        render(T, [["p", ""], ["q", "mp\nsorry"]], {"p": [], "q": []})


def test_infimum_is_guarded():
    text = "(s : Set A) : ∃ K : Family A, s ⊆ (K : Set A) ∧ ∀ L, K ≤ L"
    allowed = {"Set.mem_iInter": [], "sInf_le": []}
    assert "sInf {K : Family A" in least(text, allowed)
    assert not least(text, {})
    assert not least(T["header"], allowed)
    assert not least(text.replace("Family A", "Family A; #check x"), allowed)

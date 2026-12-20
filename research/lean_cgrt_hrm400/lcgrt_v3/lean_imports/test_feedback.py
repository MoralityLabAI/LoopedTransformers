"""Regression checks for the interactive branch and one-command Lean scoping."""

import pytest

from lcgrt_v3.lean_router.actions import bind

from .feedback import next_hint
from .scope import prune
from .test_imports import FakeExpert, example


def test_next_unseen_hint():
    workers = (FakeExpert(), FakeExpert())
    p = example()
    reply = next_hint(p, workers, "True", [], 800)
    assert reply["packet"] == [{"name": "earlier", "source": "local"}]
    other = next_hint(p, workers, "True", ["earlier"], 800)
    assert other["packet"][0]["source"] == "parent"
    assert next_hint(p, workers, "True", [], 2)["packet"] == []
    for used in [["earlier", "earlier"], ["earlier", "spare", "other"]]:
        with pytest.raises(ValueError):
            next_hint(p, workers, "True", used, 800)
    with pytest.raises(ValueError):
        next_hint(p, workers, "x" * 4097, [], 800)


def make(text):
    return bind({"context": text, "attempts": ["lemma testCase : True := by trivial"], "reduced": None}, "k")


def test_modifier_cannot_bind_next_declaration():
    a = "variable (Y) in\ndef dropped : Prop := True\nvariable {G : Type} [Group G]\n"
    b = a.replace("def dropped : Prop := True", "")
    repaired, lines = prune("k", make(a), make(b))
    assert lines == [1] and repaired == make("\n\nvariable {G : Type} [Group G]\n")
    assert prune("k", make(a), make(a)) == (make(a), [])
    with pytest.raises(ValueError):
        prune("k", make(a), make(a.replace("Group", "Monoid")))


def test_no_detached_omit_across_newline():
    orig = make("omit hz in\n\nlemma L : True := trivial\nvariable (q : Nat)\n")
    cut = make("omit hz in\n\n\nvariable (q : Nat)\n")
    assert prune("k", orig, cut) == (make("\n\n\nvariable (q : Nat)\n"), [1])

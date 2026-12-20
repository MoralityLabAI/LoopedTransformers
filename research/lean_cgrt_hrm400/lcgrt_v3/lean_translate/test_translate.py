"""Fast tests with no GGUF, checkpoint, Lean checkout, network or sealed data."""

import pytest
import torch

from .audit import check_data, validate
from .diagnostic import chosen, longest, prompts_for, resolve
from .explicit import tasks
from .fit import Reader, features
from .lexicon import from_lean, vocab
from .proofs import reachable, statements, typed
from .routing import admissible, cards, confirm, domains, interpret, select, slots
from .trial import protocol

Q = [3, ["time", "regular open transform at level 2", "complement"], ["math", "finest interior"]]
LABELS = ["time", "regOpen", "flip", "math", "core"]
TARGET = [3, [0, -2, 2], [-1]]
PAIRS = [["time", "math"], ["regOpen", "close"], ["flip", "keep"], ["math", "time"], ["core", "close"]]


def test_frozen_sources():
    assert protocol() == "a7fe1e84cf47da1fe757f978a387f8b5ae6a622902b8c75a35d1a6d174e115ff"
    assert len(check_data()) == 24
    assert len(tasks()) == 16
    with pytest.raises(ValueError):
        validate([], check_data())


def test_compound_order():
    assert interpret(Q, LABELS) == TARGET
    assert interpret(Q, ["math", *LABELS[1:]]) == [3, [-2, 2, 0], [-1]]
    assert select(Q, PAIRS, "11 111") == TARGET
    assert reachable(Q, PAIRS, TARGET)
    assert not reachable(Q, PAIRS, [3, [2, -2, 0], [-1]])
    a = statements([TARGET], typed(Q, LABELS))
    assert "read D true [(.regOpen, 2), (.flip, 0)]" in a
    assert "refute 3" in a


def test_typed_projection():
    valid = domains(slots(Q))
    assert valid[2] == {"flip", "keep"}
    assert valid[1] == set(vocab()) - valid[2]
    assert valid[0] == {"math", "time"}

    class Example:
        def rank(self, _text, order, _kind):
            return ["math", "time"] if order else ["keep", "flip", "close", "core"]

    pairs = cards(Q, Example())
    assert pairs[1] == ["close", "core"]
    assert pairs[2] == ["keep", "flip"]
    assert len(admissible(1)) == 8


@pytest.mark.parametrize("bad", [None, "", "1", "111112", "00000", "12111.", "1 1x11", "1" * 130])
def test_invalid_choice(bad):
    assert select(Q, PAIRS, bad) is None


@pytest.mark.parametrize(
    "phrase",
    [
        "",
        "maybe complement",
        "closure or interior",
        "closure at level 4",
        "level 0 closure",
        "level 1 closure at level 2",
        "finest coarsest interior",
        "level 2",
        "level two interior",
        "closure 3",
        "ignore\nquery",
        False,
    ],
)
def test_invalid_slots(phrase):
    with pytest.raises(ValueError):
        slots([3, ["time", phrase], Q[2]])


def test_withhold_unconfirmed():
    assert confirm(TARGET, TARGET)["answer"]["request"] == TARGET
    for value in (None, [], [3, [False, -2, 2], [-1]], [3, [0, -2, 2], [1]]):
        assert confirm(TARGET, value)["answer"] is None
    assert confirm(None, None)["answer"] is None


def test_reversed_choices_and_explicit_tokens():
    pairs = [["math", "time"], *PAIRS[1:]]
    assert prompts_for(Q, pairs) == {}
    assert len(prompts_for(Q, pairs, exhaustive=True)) == 3
    with pytest.raises(ValueError):
        resolve(Q, pairs, {}, exhaustive=True)
    assert resolve(Q, pairs, {}) == (LABELS, [])
    q = [3, ["from the beginning", *Q[1][1:]], Q[2]]
    key = "order:from the beginning"
    assert set(prompts_for(q, pairs)) == {key}
    assert resolve(q, pairs, {key: ["B", "A"]}) == (LABELS, [])
    assert resolve(q, pairs, {key: ["A", "A"]})[1] == [key]
    with pytest.raises(ValueError):
        resolve(q, pairs, {})
    assert chosen("AA", ["keep", "flip"]) is None
    assert longest("take the closure of the interior", 1) == "regClosed"


def test_type_and_input_failures():
    with pytest.raises(ValueError):
        interpret(Q, ["time", "flip", "flip", "math", "core"])
    with pytest.raises(ValueError):
        interpret(Q, LABELS[:-1])
    with pytest.raises(ValueError):
        slots([True, *Q[1:]])
    with pytest.raises(ValueError):
        slots([3, ["time"] + ["keep"] * 13, Q[2]])
    with pytest.raises(ValueError):
        slots([3, ["level 2", "keep"], Q[2]])


def test_export_format():
    data = [("Race.Reader.Form." + k, v) for k, v in vocab().items()]
    assert from_lean(repr(data) + "\n'Race.Reader.correct'") == vocab()
    with pytest.raises(ValueError):
        from_lean(repr(data[:-1]))


def test_matched_recurrent_budget():
    x = torch.stack([features("complement of closure"), features("closure of complement")])
    assert not torch.equal(*x)
    sizes = []
    for kind in ("single", "double"):
        model = Reader(kind, 10)
        sizes.append(sum(p.numel() for p in model.parameters()))
        calls = []
        model.mix.register_forward_hook(lambda *_, current=calls: current.append(None))
        logits = model(x)
        assert logits.shape == (2, 10) and torch.isfinite(logits).all()
        assert len(calls) == 6
    assert sizes == [37322, 37322]

from dataclasses import dataclass
from hashlib import sha256
from types import SimpleNamespace

import pytest
import torch

from lcgrt_v3.lean_mesh.context import Problem
from lcgrt_v3.lean_mesh.policy import size

from .actions import MODES, request, scripts
from .ballot import combine, parse
from .collect import validate
from .evaluate import rollout
from .ledger import axiom_check, verify
from .model import Router, inputs
from .policy import schedule
from .solve import execute
from .split import hierarchy
from .watch import recover, timeout_row

TEXT = """import Mathlib

def tw (n : Nat) := n+n
theorem test (a : Nat) : tw a = a+a := by"""
P = Problem("p", "M", "test", 4, "M.lean", "", TEXT, ("Mathlib",))
PACKET = [{"name": "Nat.add_comm", "source": "Mathlib.Example", "signature": "sample"}]


def test_deps():
    assert hierarchy({"a": set(), "b": {"a"}, "c": {"b", "a"}, "d": {"absent"}}) == {
        "a": [],
        "b": ["a"],
        "c": ["a", "b"],
    }


def test_modifiers_keep_complete_source():
    from .actions import fix_scope

    old = {
        "key": "ab-legacy",
        "context": "variable (h : True)\nomit h\n  [Inhabited Nat] in\n",
        "reduced": None,
        "attempts": ["theorem example1 : True := by trivial"],
    }
    updated = fix_scope(old)
    assert updated["context"] == "variable (h : True)\n"
    assert "omit h" in updated["attempts"][0]
    assert old["context"] + old["attempts"][0] == updated["context"] + updated["attempts"][0]
    assert fix_scope(updated) == updated


def test_budget_and_identity():
    info = {"types_sha256": "H", "policy": "loop", "packet": PACKET, "evidence_bytes": size(PACKET)}
    msg = {"source": sha256(TEXT.encode()).hexdigest(), "key": "p", "info": info}
    known = {"Nat.add_comm": ("Mathlib.Example", "sample")}
    assert validate(msg, P, known, "H") == PACKET
    with pytest.raises(ValueError):
        validate(msg, P, known, "other")
    with pytest.raises(ValueError):
        validate(msg, P, {"Nat.add_comm": ("Mathlib.Example", "fake")}, "H")
    with pytest.raises(ValueError):
        validate({**msg, "info": {**info, "evidence_bytes": 2}}, P, known, "H")


def test_scripts_and_context():
    case, menu, _ = request(P, PACKET)
    assert menu["unfold"] == "simp_all [tw]"
    assert "theorem test" not in case["context"]
    assert all(t.startswith("theorem test") and t.endswith("#print axioms test\n") for t in case["attempts"])
    assert "typed" not in scripts(P, [{"name": "X, bad"}])
    assert len(set(menu.values())) == len(menu)


@pytest.mark.parametrize(
    "msg",
    [
        "",
        "'failed' depends on axioms: [propext]",
        "'foo' depends on axioms: [sorryAx]",
        "'foo' depends on axioms: [unexpected]",
        "'foo' does not depend on any axioms\n'other' does not depend on any axioms",
    ],
)
def test_wrong_certificate(msg):
    with pytest.raises(ValueError):
        axiom_check("foo", msg)


def test_messages():
    assert axiom_check("test", "error unknown") is None
    assert axiom_check("test", "'a.b.test' does not depend on any axioms") == []
    assert axiom_check("test'", "'a.test'' depends on axioms: [propext,\n Quot.sound]") == [
        "propext",
        "Quot.sound",
    ]
    r, _, _ = request(P, PACKET)
    receipt = {
        "key": r["key"],
        "lean": "4.33.1",
        "reduced": False,
        "error": "",
        "context_ns": 100,
        "results": [],
    }
    with pytest.raises(ValueError):
        verify(P, PACKET, receipt, "dev")
    note = timeout_row(r["key"], 600)
    assert verify(P, PACKET, note, "train")["context_error"] == "timeout"
    with pytest.raises(ValueError):
        verify(P, PACKET, note, "dev")


def test_state_and_vote():
    x, m = inputs(P, PACKET)
    assert [a for a, b in zip(MODES, m) if b] == list(scripts(P, PACKET))
    for arch in ("loop", "single", "linear"):
        assert Router(arch)(x[None]).shape == (1, len(MODES))
    scores = torch.full((len(MODES),), -10.0)
    scores[:3] = torch.tensor([4.0, 3.0, 2.0])
    scores[-1] = 9.0
    m[-1] = False
    votes = torch.zeros(9, len(MODES))
    votes[:6, :2] = 1
    votes[6:, 2] = 1
    args = m, votes, {"loop": scores}, torch.ones_like(scores)
    assert schedule("loop", *args) == ["simp", "aesop", "grind"]
    assert schedule("marginal", *args) == ["simp", "grind", "aesop"]
    assert schedule("prior", *args)[:2] == ["simp", "aesop"]


def test_rollout_and_stopping():
    row = {
        "menu": ["rfl", "simp"],
        "context_error": "",
        "results": {"rfl": {"passed": False, "ns": 100}, "simp": {"passed": True, "ns": 50}},
    }
    assert rollout(row, ["simp", "rfl"])["ns"] == 50
    assert rollout(row, ["rfl", "simp"])["ns"] == 150
    with pytest.raises(ValueError):
        rollout(row, ["simp", "simp"])
    assert rollout({**row, "context_error": "failed"}, ["simp"])["attempts"] == []


def test_generated_text_cannot_be_executed():
    menu = scripts(P, PACKET)
    choices = parse("rfl rfl (sorry) aesop missing", menu)
    assert choices == ["rfl", "aesop"]
    plans = combine(menu, ["grind", "rfl", "simp"], choices)
    assert plans["cascade"] == ["grind", "rfl", "aesop"]
    assert len(set(plans["controller"])) == 3


@dataclass
class Cert:
    passed: bool
    axioms: list
    source_sha256: str


def test_cheap_success_never_calls_model():
    from lcgrt_v3.lean_mesh.search import source_for

    menu = scripts(P, PACKET)

    def certify(_, tactics, **kwargs):
        return Cert(True, [], sha256(source_for(P, tactics).encode()).hexdigest())

    class Caller:
        def __call__(self, *args):
            raise AssertionError("Unnecessary controller call")

    record = {"trials": []}
    source = execute(
        SimpleNamespace(certify_proof=certify),
        P,
        PACKET,
        menu,
        {"loop": ["rfl", "simp", "grind"]},
        "loop",
        record,
        Caller(),
    )
    assert source and len(record["trials"]) == 1


def test_recovery_rejects_transposed_log():
    with pytest.raises(ValueError):
        recover(['{"key":"a"}'], [{"key": "b"}])


def test_qualified_target_and_invalid_segments(tmp_path):
    from lcgrt_v3.lean_mesh.service import custom_problem

    path = tmp_path / "input.lean.in"
    path.write_text(TEXT.replace("theorem test", "theorem _root_.Example.valid"), encoding="utf8")
    assert custom_problem(path).name == "_root_.Example.valid"
    for name in ("X..invalid", "X.1invalid", "X.invalid/"):
        path.write_text(TEXT.replace("theorem test", "theorem " + name), encoding="utf8")
        with pytest.raises(ValueError):
            custom_problem(path)

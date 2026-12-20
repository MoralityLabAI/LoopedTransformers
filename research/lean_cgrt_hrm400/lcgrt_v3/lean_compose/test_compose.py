"""The lightweight tests do not need Lean. Use real compiler receipts for end-to-end replay."""

from types import SimpleNamespace

import pytest

from lcgrt_v3.lean_guidance.split import digest
from lcgrt_v3.lean_mesh.search import source_for

from .batch import request
from .evaluate import replay, standalone, validate
from .rules import Plan, propose, split_goal
from .solve import attempt, combine


def task(stmt, ctx="", name="fresh"):
    header = f"lemma {name} {stmt} := by"
    return SimpleNamespace(
        key="abc", header=header, prefix=f"import Mathlib\n{ctx}\n{header}\n", name=name, imports=("Mathlib",)
    )


def difference():
    p = task("(left right : X) : ‖left - right‖ ≤ max ‖left‖ ‖right‖")
    lemma = {"name": "Metric.bound", "signature": "∀ (x y : X), ‖x + y‖ ≤ max ‖x‖ ‖y‖"}
    return p, lemma


def test_balanced():
    assert split_goal("theorem f (h : (n : Nat) → P n) : Q (a := 2) := by")[1] == "Q (a := 2)"
    assert split_goal("lemma f (x : X : False := by") == ("", "")
    assert split_goal("lemma f : P := by trivial") == ("", "")


def test_symbolic_renaming_and_signature():
    p, row = difference()
    (plan,) = propose(p, [row])
    assert plan.proof == ("simpa only [sub_eq_add_neg, norm_neg] using Metric.bound left (-right)",)
    assert not propose(p, [{"name": row["name"]}])
    assert not propose(p, [dict(row, signature="∀ n, n = n")])
    assert not propose(p, [dict(row, name="x\n#eval 1")])
    assert not propose(p, [dict(row, name="fresh")])
    assert propose(p, [row, row]) == [plan]


def test_no_lookup_by_title():
    p = task(
        "(a b : F) (ha : Good a) (hb : Good b) : Good (a - b)",
        "lemma closed_neg {t : F} (h : Good t) : Good (-t) := proof\n"
        "lemma closed_add {x y : F} (a : Good x) (b : Good y) : Good (x + y) := proof",
    )
    assert propose(p, [])[0].proof[-1] == "exact closed_add ha (closed_neg hb)"
    q = task("(a b : F) (ha : Good a) (hb : Good b) : Good (a - b)")
    assert not propose(q, [])
    assert not propose(task(": True", name="hasBoundedCoeffs_sub"), [])


def test_dynamic_induction():
    p = task(
        "(hm : Multiplicative z) (unit : z 1 = 1) (t : U) (m : Nat) : z (t ^ m) = z t ^ m",
        "structure Multiplicative (z : U → V) : Prop where\n  mul : ∀ a b, z (a * b) = z a * z b",
    )
    proof = propose(p, [])[0].proof
    assert proof[0] == "induction m with" and "hm.mul" in proof[-1] and "[unit]" in proof[1]
    assert "\n  | zero" in request(p, propose(p, []))["attempts"][0]


def test_typed_preimage():
    p = task(
        "(z : U) : ∃ a, lift a = z", "def lift (x : A) : U := WithAbs.toAbs m (Ideal.Quotient.mk (ker k) x)"
    )
    packet = [
        {
            "name": "Ideal.Quotient.mk_surjective",
            "signature": "∀ {I : Ideal A}, Function.Surjective ⇑(Ideal.Quotient.mk I)",
        }
    ]
    a, b = propose(p, packet)
    assert "(I := (ker k))" in a.proof[0] and "WithAbs.ofAbs z" in a.proof[0]
    assert b.proof == ("exact Ideal.Quotient.mk_surjective z",)
    assert not propose(p, [])


def test_fallback_budget():
    a = Plan("custom", ("simp",))
    menu = {"a": "simp", "b": "rfl", "c": "omega", "d": "grind"}
    assert [x.worker for x in combine([a], menu, list(menu))] == ["custom", "b", "c"]
    with pytest.raises(ValueError):
        combine([], menu, ["b", "b"])
    with pytest.raises(ValueError):
        combine([], menu, ["other"])
    with pytest.raises(ValueError):
        propose(task(": True"), [], limit=4)


def test_receipt_enforces_exact_compiler_input():
    p, row = difference()
    plans = propose(p, [row])
    receipt = {
        "lean": "4.33.1",
        "key": request(p, plans)["key"],
        "context_ns": 42,
        "error": "",
        "reduced": False,
        "results": [["'Project.fresh' depends on axioms: [propext]", 4]],
    }
    ok = validate(p, plans, receipt)
    src = source_for(p, plans[0].proof)
    assert ok[0]["passed"] and ok[0]["sha256"] == digest(src)
    for bad in (
        {"lean": "4.33.0"},
        {"key": "x"},
        {"results": []},
        {"reduced": True},
        {"error": "error broken"},
        {"results": [["'other' does not depend on any axioms", 4]]},
        {"results": [["'fresh' depends on axioms: [sorryAx]", 4]]},
    ):
        with pytest.raises(ValueError):
            validate(p, plans, {**receipt, **bad})
    with pytest.raises(ValueError):
        validate(p, [Plan("x", ("rfl",))], receipt)
    fail = validate(p, plans, dict(receipt, results=[["error tactic failed", 3]]))
    assert not fail[0]["passed"]


def test_replay_stops_and_charges_failed_attempts(monkeypatch):
    p = task(": True")
    plans = combine([], {"a": "rfl", "b": "trivial", "c": "grind"}, ["a", "b", "c"])
    lookup = {digest(source_for(p, pl.proof)): {"passed": i > 0, "ns": 1} for i, pl in enumerate(plans)}
    result = replay(p, plans, lookup)
    assert result["winner"] == "b" and len(result["attempts"]) == 2
    calls = []

    def check(gym, target, proof, label, record):
        calls.append(label)
        return "proof" if label == "b" else None

    monkeypatch.setattr("lcgrt_v3.lean_compose.solve.certify", check)
    assert attempt(None, p, plans, {}) == "proof" and calls == ["a", "b"]
    with pytest.raises(ValueError):
        attempt(None, p, plans + plans, {})


def test_standalone_rejects_wrong_digest(tmp_path):
    src = "import Mathlib\nlemma fresh : True := by trivial\n#print axioms fresh\n"
    (tmp_path / "standalone.jsonl").write_text(
        '{"file":"abc.lean","report":"error fail","sha256":"bad"}\n', encoding="utf8"
    )
    with pytest.raises(ValueError):
        standalone(tmp_path, {"abc": src})

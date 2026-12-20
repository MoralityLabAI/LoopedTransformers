"""Regression checks for data, local context constraints and early stopping."""

import asyncio
from types import SimpleNamespace

import pytest
import torch

from lcgrt_v3.lean_mesh.policy import size
from lcgrt_v3.lean_router.ledger import axiom_check

from . import solve
from .additional import projected
from .assess import metric, scope
from .data import heads, mentions, query
from .model import ARCH, CAP, SEEDS, Experts, Worker, encode, parameters
from .plan import additions, bundle, scores
from .service import answer, choose, requested, shortlist
from .specialize import binders, propose


def example():
    header = "theorem nextLemma (x y : X) : P x y := by"
    ctx = """import Mathlib
section RouterParent0
lemma parent (x : X) : P x x := by hidden
end RouterParent0

def P (x y : X) : Prop := x = y
lemma base (x : X) : ∀ z, P x z := by
  secretTactic
theorem other (z : X) : P z z := by rfl
"""
    return SimpleNamespace(
        header=header,
        prefix=ctx + header + "\n",
        line=ctx.count("\n") + 1,
        key="fresh",
        name="nextLemma",
        module="Demo",
        imports=("Mathlib",),
    )


def experts():
    torch.manual_seed(9)
    model = object.__new__(Experts)
    model.nets = {a: [Worker(a).eval() for _ in SEEDS] for a in ARCH}
    return model


def test_prior_declarations_only():
    row = query(example())
    assert [r["name"] for r in row["candidates"]] == ["other", "base", "P"]
    assert "secret" not in str(row) and "hidden" not in str(row)
    assert all(":=" not in r["signature"] for r in row["candidates"])


def test_ambiguous_reference():
    rows = heads("lemma N.test : P := rfl\nlemma K.test : Q := rfl\nlemma fresh : T := old", "fresh")
    q = {"candidates": rows}
    assert not mentions(q, "test")
    assert mentions(q, "exact N.test") == ["N.test"]
    assert not mentions(q, "N.test_suffix")


def test_matched_controls_and_padding():
    assert {parameters(Worker(a)) for a in ("single", "graph", "trm")} == {3289}
    (x, g, m), names, _ = encode(query(example()))
    assert len(names) == m.sum() == 3
    assert torch.equal(g[3:], torch.zeros_like(g[3:]))
    for a in ARCH:
        net = Worker(a)
        y = net(x[None], g[None], m[None])
        assert y.shape == (1, CAP) and torch.isfinite(y).all()
        x2 = x.clone()
        x2[3:] = 9
        assert torch.allclose(net(x2[None], g[None], m[None])[0, :3], y[0, :3])


def test_shortlist_dedup_and_cap():
    q = query(example())
    q["candidates"] = [{"kind": "lemma", "name": f"fact{i}", "signature": ": P x x"} for i in range(80)]
    (_, _, mask), names, lex = encode(q)
    assert len(names) == len(set(names)) == CAP == mask.sum()
    assert len(lex) == 80
    assert set(lex[:16]) <= set(names)


def test_no_labels_in_rank():
    with pytest.raises(ValueError):
        scores(experts(), dict(query(example()), labels=[]))


def test_new_context_keeps_only_unseen_names():
    q = query(example())
    assert projected(q, ["P", "base", "other"]) == ["base", "other"]
    with pytest.raises(ValueError):
        projected(q, ["missing"])
    with pytest.raises(ValueError):
        projected(q, ["base", "base"])


def test_top_three_membership():
    assert shortlist(list("abcde"), list("ecbad")) == list("cbade")
    assert shortlist([], []) == []
    with pytest.raises(ValueError):
        shortlist(["a", "a"], ["a"])
    with pytest.raises(ValueError):
        shortlist(["a"], ["b"])
    row = query(example())
    orders = {"trm": ["P", "other", "base"], "graph": ["base", "other", "P"]}
    assert requested(row, orders, "hybrid", True) == ["base", "other"]


def test_mcp_limits():
    q = query(example())
    for b in [2, 32, 75, 145, 800]:
        out = choose(q, ["base", "other", "P"], b)
        assert size(out["packet"]) == out["evidence_bytes"] <= b
    for b in (True, 801, -1):
        with pytest.raises(ValueError):
            choose(q, ["other"], b)
    with pytest.raises(ValueError):
        choose(q, ["parent"])
    with pytest.raises(ValueError):
        choose(q, ["other"], limit=4)


def test_dynamic_context_and_empty_pool():
    model = experts()
    q = query(example())
    resp = answer(model, q, "hybrid", "hash", target="base", additional_only=True)
    assert all(c["name"] != "base" for c in resp["packet"])
    for m in ("linear", "graph", "single", "hybrid", "trm", "lexical"):
        assert answer(model, dict(q, candidates=[]), m, "hash")["packet"] == []
    with pytest.raises(ValueError):
        answer(model, q, "graph", "hash", target="x" * 4097)


def test_header_residual_gate():
    r = query(example())
    assert not scope(r, ["P"]).get("novel")
    r["candidates"].append({"name": "zoo"})
    assert scope(r, ["P", "other"])["novel"] == ["other"]
    assert metric(["other", "base"], ["base", "x"]) == {"first": 1, "any3": 1, "recall": 0.5, "complete": 0}
    with pytest.raises(ValueError):
        metric(["x"], ["a", "a"])


def test_specialization():
    p = example()
    packet = choose(query(p), ["base"])["packet"]
    assert [x.proof[0] for x in propose(p, packet)] == ["simpa using base x y", "simpa using base x"]
    assert not propose(p, [dict(packet[0], signature="unsafe")])
    assert not propose(p, [{"name": "base"}])
    assert binders("{ι : Type*} [Finite ι] (x y : A) (hτ : Q x y) : ∀ (i : ι), Z i") == [
        ("x", "A"),
        ("y", "A"),
        ("hτ", "Q x y"),
    ]
    assert not binders("(a : X} : P")


def test_bundle_deduplicates_scripts():
    p = example()
    plans = additions([{"name": "base"}])
    job, record, opts = bundle(p, {"x": plans, "y": plans[::-1]})
    assert len(job["attempts"]) == len(opts) == 2
    assert record["schedules"]["x"] == record["schedules"]["y"][::-1]
    with pytest.raises(ValueError):
        bundle(p, {"bad": plans + plans})
    with pytest.raises(ValueError):
        additions([{"name": "base\nsorry"}])
    with pytest.raises(ValueError):
        axiom_check("foo", "'bar' depends on axioms: [sorryAx]")


def test_lazy_no_remote_call(monkeypatch):
    p = example()
    plans = propose(p, choose(query(p), ["base"])["packet"])

    async def blocked():
        raise AssertionError("Eager external lookup")

    monkeypatch.setattr(solve, "attempt", lambda *args: "proof")
    rec = {}
    assert asyncio.run(solve.dispatch(None, p, plans, rec, blocked)) == "proof"
    assert len(rec["schedule"]) == 2


def test_lazy_fallback_does_not_reset_budget(monkeypatch):
    p = example()
    plans = propose(p, choose(query(p), ["base"])["packet"])
    calls = []

    async def fallback():
        calls.append("fetch")
        return plans + additions([{"name": "base"}])

    def rejected(gym, p, items, rec):
        calls.append(len(items))

    monkeypatch.setattr(solve, "attempt", rejected)
    rec = {}
    assert asyncio.run(solve.dispatch(None, p, plans, rec, fallback)) is None
    assert calls == [2, "fetch", 1]
    assert len({item["proof"] for item in rec["schedule"]}) == 3
    with pytest.raises(ValueError):
        asyncio.run(solve.dispatch(None, p, plans + plans, rec, fallback))

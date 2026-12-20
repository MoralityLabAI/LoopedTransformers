"""Local tests for data isolation, recurrent masks, binding and proposal constraints."""

import json

import pytest
import torch

from lcgrt_v3.lean_guidance.split import save
from lcgrt_v3.lean_mesh.context import Problem
from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.lean_transfer.data import query

from .corpus import applications, boundary, statements
from .data import inputs
from .parents import ancestors, propose
from .plan import FILES, strategies
from .pointer import MODES, Pointer, batch, greedy, labels
from .readout import check_lock


def problem():
    prefix = """import Mathlib
section RouterParent0
lemma outer (z : Nat) : z = z := rfl
end RouterParent0
lemma earlier (x : Nat) (h : x = 2) : x = 2 := h
theorem current (b : Bool) (y : Nat) (hy : y = 2) : y = 2 := by"""
    return Problem(
        "t",
        "Desingularization.Sample",
        "current",
        6,
        "Desingularization/Sample.lean",
        "",
        prefix,
        ("Mathlib",),
    )


def record():
    row = query(problem())
    return inputs(row, row["candidates"][0])


def test_boundary():
    text = "theorem t (x : F (a := v)) : P x := h x"
    assert text[boundary(text) :] == ":= h x"
    for bad in (
        "theorem t : let x := a; P x := h",
        "theorem t : by exact T := h",
        "lemma f : -- hi := body",
        "theorem x (a } : Q := y",
    ):
        assert boundary(bad) is None


def test_body_isolation():
    def row(rhs):
        files = {
            "Desingularization/Sample.lean": "import Mathlib\nlemma earlier (x : Nat) : x = x := rfl\n"
            "theorem current (z : Nat) : z = z := " + rhs + "\nlemma later : True := trivial\n"
        }
        p, q, body = next(statements(files, ["Desingularization.Sample"], False))
        assert rhs == body and p.prefix.endswith(":= by")
        assert "later" not in p.prefix
        return q

    assert row("earlier z") == row("by\n  rfl")


def test_applications():
    row = query(problem())
    for rhs in ("earlier (x := y) hy", "earlier y z", "earlier y hy.symm", "earlier y", "earlier (y) hy"):
        assert not list(applications(row, rhs))
    assert list(applications(row, "earlier y hy\n earlier y hy")) == [(row["candidates"][0], ["y", "hy"])]


def test_locations():
    r = record()
    assert greedy(r) == ["y", "hy"]
    assert labels({**r, "actual": ["y", "hy"]}) == [1, 2] + [-100] * 6
    with pytest.raises(ValueError):
        labels({**r, "actual": ["hy"]})
    x, mask, left, right = batch([r])
    assert left[0, 1, 0] and right[0, 2, 1] and not right[0, 1, 2]
    assert mask.sum() == 6
    assert not mask[0, 2:].any() and not mask[0, :, 3:].any()
    assert torch.isfinite(x).all()


def test_models_and_padding():
    data = batch([record()])
    nets = [Pointer(m) for m in MODES]
    counts = {sum(p.numel() for p in net.parameters()) for net in nets}
    assert counts == {2241}
    for net in nets:
        logits = net(*data)
        assert torch.isfinite(logits).all()
        assert (logits[~data[1]] == -1e4).all()
        assert logits[0, :2, :3].requires_grad


def test_parent_scope():
    p = problem()
    assert [r["name"] for r in ancestors(p)] == ["outer"]
    assert [r["name"] for r in query(p)["candidates"]] == ["earlier"]
    with pytest.raises(ValueError, match="Unrecognized"):
        propose(p, {"packet": [{"source": "parent", "name": "earlier"}]}, None)


def test_plans():
    p = problem()
    row = query(p)
    c = row["candidates"][0]
    rec = {"row": row, "packet": {"key": p.key, "packet": [{**c, "source": "local"}]}}
    d = {c["name"]: {k: ["y", "hy"] for k in ("greedy", *MODES)}}
    result = strategies(p, rec, d)
    assert result["graph"][0].proof == ("simpa using earlier y hy",)
    assert all(1 <= len(seq) <= 3 and len({s.proof for s in seq}) == len(seq) for seq in result.values())
    d["earlier"]["graph"] = ["arbitrary", "hy"]
    with pytest.raises(ValueError, match="Unbound"):
        strategies(p, rec, d)
    rec["packet"]["packet"][0]["signature"] = "changed"
    with pytest.raises(ValueError, match="Mismatched"):
        strategies(p, rec, d)


def test_freeze(tmp_path):
    for f in FILES:
        path = tmp_path / f
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b'{"files":{}}')
    save(tmp_path / "freeze.json", {"files": {f: sha(tmp_path / f) for f in FILES}})
    check_lock(tmp_path)
    (tmp_path / "jobs.jsonl").write_text(json.dumps({"changed": True}))
    with pytest.raises(ValueError, match="Changed"):
        check_lock(tmp_path)

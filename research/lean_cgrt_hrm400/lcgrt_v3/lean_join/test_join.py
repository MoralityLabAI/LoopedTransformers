"""Unit checks for untrusted actions, masking, role pairing and replay."""

from copy import deepcopy

import pytest
import torch

from lcgrt_v3.lean_focus.kernel import digest

from .index import DIM, WIDTH, positions, variables
from .learn import METHODS, Mesh, label, split
from .mine import parts, safe
from .policy import choice, messages, proof, run, verdict
from .screen import source
from .service import check, compact

HEADER = "(x : ℕ) : ∃ taskWitness, (x ≤ taskWitness) ∧ (taskWitness ≤ x)"
T = {"key": digest(HEADER)[:16], "header": HEADER}
A = [["Nat.le_refl", ["x"]], ["Nat.le_refl", ["x"]]]
B = [["Nat.le_refl", ["x"]], ["Nat.zero_le", ["n"]]]
ALLOWED = {"Nat.le_refl": ["x"], "Nat.zero_le": ["n"]}


def plans():
    return {k: deepcopy([A, B]) for k in METHODS}


def record(ok=True):
    return {
        "ns": 21,
        "targets": [],
        "errors": [] if ok else ["failed"],
        "reports": ["'join_" + T["key"] + "' depends on axioms: [propext]"],
    }


def test_extract_compound():
    assert set(parts("h (f (g x)) y")) == {"(f (g x))", "(g x)"}
    assert list(positions(["P", "?"], ["P", ["obj", "$0"]])) == [["obj", "$0"]]
    assert list(positions(["P", "?"], ["Q", ["obj", "$0"]])) == []
    assert variables("{α : Type} [inst : Foo α] (f : α → (α × α)) (a b : α)") == ["f", "a", "b"]
    assert not safe("h : ℕ := by sorry")
    assert not safe("h\n#check Nat")


def test_tamper_rejected():
    goals = [1, 2]
    r = {"key": digest(goals), "plans": plans()}
    assert check(goals, r, ALLOWED) == r["plans"]
    with pytest.raises(ValueError):
        check([2, 1], r, ALLOWED)
    r["plans"]["mesh"][1][0][1] = ["other"]
    with pytest.raises(ValueError):
        check(goals, r, ALLOWED)
    with pytest.raises(ValueError):
        source({**T, "header": HEADER + "!"}, "rfl")
    assert compact([A, A, B]) == [A, B]
    with pytest.raises(ValueError):
        proof(T, [["by sorry", []], A[1]], "mesh")


def test_actions_and_director():
    assert proof(T, A, "mesh") == "exact ⟨_, (_root_.Nat.le_refl x), (_root_.Nat.le_refl x)⟩"
    assert proof(T, A, "implicit") == "exact ⟨_, (_root_.Nat.le_refl _), (_root_.Nat.le_refl _)⟩"
    p = plans()
    ballot = {"prompt": digest(messages(T, p)), "key": T["key"], "raw": "1"}
    assert choice(T, p, ballot) == 1
    assert choice(T, p, {**ballot, "raw": "1\n#eval 2"}) is None
    assert choice(T, p, {**ballot, "raw": "8"}) is None
    with pytest.raises(ValueError):
        choice(T, p, {**ballot, "key": "other"})


def test_lattice_only_removes_exact_pair():
    calls = []

    def run_one(src):
        calls.append(src)
        return record(len(calls) == 2)

    result = run(T, plans(), "mesh", None, run_one)
    assert len(result["calls"]) == 2 and result["success"] == digest(calls[1])
    assert result["work_ns"] == 42
    assert calls[0] != calls[1]
    assert not verdict(T, record(False))
    with pytest.raises(ValueError):
        verdict(T, {**record(), "reports": ["'join_" + T["key"] + "' depends on axioms: [sorryAx]"]})


def test_learning_labels_and_groups():
    rows = [{"module": str(i), "key": str(i)} for i in range(180)]
    fit, dev = split(rows)
    assert len(fit) == 120 and len(dev) == 60 and not {x["module"] for x in fit} & {x["module"] for x in dev}
    with pytest.raises(ValueError):
        split(rows + rows[:1])
    y = label(([A[0]], [A[1], B[1]], None), ["Nat.zero_le", "Nat.le_refl"])
    assert y.sum() == 1 and y[1] == 1


def test_model_mask_and_permutation():
    torch.manual_seed(10)
    net = Mesh().eval()
    x = torch.randn(2, WIDTH**2, DIM)
    mask = torch.ones(2, WIDTH**2, dtype=torch.bool)
    mask[:, 7::9] = False
    mask[:, 0:WIDTH] = False
    with torch.no_grad():
        score = net(x, mask)
        assert torch.isfinite(score).all()
        changed = x.clone()
        changed[~mask] = 9.0
        assert torch.allclose(net(changed, mask), score)
        assert not torch.allclose(net(x, mask, True), score)
        perm = torch.randperm(WIDTH)
        idx = torch.arange(WIDTH**2).reshape(WIDTH, WIDTH)[perm][:, perm].flatten()
        assert torch.allclose(net(x[:, idx], mask[:, idx]), score[:, idx], atol=1e-5)

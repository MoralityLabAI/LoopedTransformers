import pytest
import torch

from .corpus import block, digest, require_check, save, statement
from .logic import Unsupported, compile_prefix, plan, render
from .rank import TRAINED, Features, Ranker
from .search import commit, initial, key, solve
from .service import packet, reconstruct

EXAMPLE = """import Mathlib
structure Relations (T : Type) where
  rel : T → T → Prop
  laws : Equivalence rel
  pred : T → Prop
  forward : ∀ a b, pred a → rel a b → pred b
  other : Nat → T → Prop

variable (d : Relations A)
lemma demo {a b c : A} (chain1 : d.rel a b) (h' : d.rel c b)
    (ha : d.pred a) : d.pred c := by"""
LOCAL = """theorem step (A : Type) (a b : A) (P : A → Prop) (E : A → A → Prop)
    (go : ∀ x y, E x y → P x → P y) (e : E a b) (f : P a) : P b := by"""


def test_projected_laws_and_names():
    g = compile_prefix(EXAMPLE)
    r = solve(g, "plan")
    assert len(r["proof"]) == 3
    assert "d.laws.symm h'" in " ".join(r["proof"])
    assert "have chain1 " not in " ".join(r["proof"])
    assert not any("other" in e.term for e in g.edges)
    assert solve(g, "plan", 2)["proof"] == []
    assert not plan(compile_prefix(EXAMPLE, omit_facts={"ha"}))


def test_identity_and_abstain():
    assert solve(compile_prefix(LOCAL), "plan", 1)["proof"] == ["exact go a b e f"]
    assert solve(compile_prefix(LOCAL.replace(": P b :=", ": P a :=")), "plan", 0)["proof"] == ["exact f"]
    assert not solve(compile_prefix(LOCAL.replace("E a b", "E b a")))["proof"]
    assert not solve(compile_prefix(LOCAL.replace("P x → P y", "P x ∧ P y")))["proof"]
    with pytest.raises(Unsupported):
        compile_prefix(LOCAL + " exact f")
    with pytest.raises(Unsupported):
        compile_prefix(LOCAL.replace("a b :", "a b " + " ".join(f"x{i}" for i in range(11)) + " :"))


def test_reject_unjustified_changes():
    g = compile_prefix(EXAMPLE)
    s = initial(g)
    ids = plan(g)
    with pytest.raises(ValueError):
        commit(g, s, ids[-1])
    with pytest.raises(ValueError):
        commit(g, s, ids[0], s.eliminate(key(g.goal), {"no"}))
    s2 = commit(g, s, ids[0])
    assert s2 != s and s2.is_refinement_of(s)
    with pytest.raises(ValueError):
        commit(g, s2, ids[0])


def test_packet_replay():
    data = packet(LOCAL, "plan", 1)
    assert reconstruct(LOCAL, "plan", 1, data)[1] == ["exact go a b e f"]
    for altered in [
        {"steps": [False]},
        {"steps": [-1]},
        {"steps": [0, 0]},
        {"source": ""},
        {"status": "abstain"},
        {"budget": 0},
        {"mode": "loop"},
    ]:
        with pytest.raises(ValueError):
            reconstruct(LOCAL, "plan", 1, {**data, **altered})
    bad = LOCAL.replace(": P b :=", ": a = b :=")
    assert reconstruct(bad, "plan", 1, packet(bad, "plan", 1)) == ([], [])
    with pytest.raises(ValueError):
        packet(LOCAL, "plan", 129)


@pytest.mark.parametrize("family", ["path", "mark", "fork", "reverse"])
def test_teacher(family):
    src = statement(family, 53)
    g = compile_prefix(src)
    proof = render(g, plan(g))
    assert proof and proof[-1].startswith("exact ")
    assert "#print axioms" in block(src, proof)
    assert sorted(g.facts) == sorted(compile_prefix(src.replace("\n", "\r\n")).facts)


@pytest.mark.parametrize("mode", TRAINED)
def test_permutation_and_padding(mode):
    model = Ranker(mode).eval()
    g = compile_prefix(EXAMPLE)
    x = Features(g).matrix(set(g.facts), list(range(4))).unsqueeze(0)
    mask = torch.ones((1, 4), dtype=torch.bool)
    y = model(x, mask)
    torch.testing.assert_close(y.flip(1), model(x.flip(1), mask))
    mask[0, 0] = False
    torch.testing.assert_close(model(x, mask)[:, 1:], model(x[:, 1:], mask[:, 1:]))


def test_receipt_mismatch(tmp_path):
    src = statement("path", 1)
    save(tmp_path / "train.check.json", {"sha256": digest(src), "axiom_free": ["path1"]})
    (tmp_path / "train.lean").write_bytes((src + " extra").encode())
    with pytest.raises(ValueError):
        require_check(tmp_path, "train", src)

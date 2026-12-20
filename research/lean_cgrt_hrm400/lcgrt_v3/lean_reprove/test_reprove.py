"""Unit tests for ranking, in-scope access, solver history and proof hygiene."""

import asyncio
import json
from types import SimpleNamespace

import pytest
import torch

from .host import line, save
from .index import DIM, Index, match, tree
from .models import logits, net
from .search import Ledger, search
from .service import shortlist
from .solve import read_cases, tactic, theorem, verify_proofs

A = ("apply", "A.first")
B = ("apply", "A.second")
C = ("simp", "A.first")
D = ("back", "A.second")


def test_missing_scope_and_export(tmp_path):
    entries = [
        ["A", "A.first", [["Eq", "Nat", ["foo", "?2"], "?1"], []]],
        ["B", "B.hidden", [["Eq", "Nat", ["foo", "?2"], "?1"], []]],
    ]
    save(tmp_path / "signatures.jsonl", "".join(line(x) + "\n" for x in entries))
    save(tmp_path / "scopes.jsonl", line(["T", ["A"]]) + "\n")
    book = Index(tmp_path)
    q = entries[0][2]
    opts = book.candidates(q, "T")
    assert opts and {name for _, (_, name), _ in opts} == {"A.first"}
    assert not book.candidates(q, "T", "A.first")
    with pytest.raises(KeyError):
        book.candidates(q, "foreign")
    assert all(len(f) == DIM for _, _, f in opts)
    with pytest.raises(ValueError):
        save(tmp_path / "scopes.jsonl", "mismatch")


def test_match():
    assert match(tree(["f", "?5"]), tree(["f", ["g", "?"]])) == (1, 0, 1)
    assert match(tree(["f", "?"]), tree(["g", "?"])) == (0, 1, 0)
    with pytest.raises(ValueError):
        tree([])


def test_pool():
    invalid = ("apply", "Other")
    pool = {k: [A, B, C, D] for k in ("loop", "dual", "linear", "shape", "router")}
    pool["router"] = [invalid, C, B]
    assert shortlist(pool, "mesh", []) == [C, A, B, D]
    assert shortlist(pool, "mesh", [B, D]) == [C, A]
    assert shortlist(pool, "shape", [A, B, C, D]) == []


def test_feedback_and_private_ledgers():
    checked = []

    def test(_, paths):
        checked.extend(paths)

        def response(p):
            if p == (A, B):
                return {"status": "solved", "axioms": ["propext"]}
            if p in ((), (A,)):
                return {"status": "open", "goals": [[["f" if not p else "g", "?"], []]]}
            return {"status": "failed"}

        return [response(p) for p in paths]

    def answer(_, goal, mode, used):
        assert not used
        return {"actions": [A, C] if goal[0][0] == "f" else [B]}

    ledger = Ledger({"origin": "T"}, test)
    service = SimpleNamespace(respond=answer)
    for mode in ("shape", "mesh"):
        out = asyncio.run(search(ledger, mode, service))
        assert out["winner"] == (A, B)
        assert sum(len(r["actions"]) for r in out["rounds"]) == 3
    assert checked == [(), (A,), (C,), (A, B)]


def test_failed_receipt_and_mcp_mismatch():
    l = Ledger({}, lambda _, paths: [{"status": "solved", "axioms": ["sorryAx"]}])
    with pytest.raises(ValueError):
        l.get([()])
    l = Ledger({"origin": "T"}, lambda _, paths: [{"status": "open", "goals": [["P", []]]}])

    async def wrong(*_):
        return {"actions": [C]}

    with pytest.raises(ValueError):
        asyncio.run(search(l, "mesh", SimpleNamespace(respond=lambda *_: {"actions": [B]}), wrong))


@pytest.mark.parametrize("k", ["linear", "loop", "dual", "router"])
def test_permutation_and_padding(k):
    torch.manual_seed(55)
    m = net(k)
    x = torch.randn(2, 5, DIM)
    valid = torch.tensor([[True] * 4 + [False], [True] * 3 + [False] * 2])
    votes = [torch.randn(2, 5) for _ in range(3)]
    y = logits(m, x, valid, votes)
    order = [1, 4, 0, 3, 2]
    actual = logits(m, x[:, order], valid[:, order], [v[:, order] for v in votes])
    torch.testing.assert_close(y[:, order], actual, atol=1e-5, rtol=1e-5)
    x[~valid] = 105
    torch.testing.assert_close(y, logits(m, x, valid, votes))
    assert (y[~valid] < -100).all()


def test_script_guard(tmp_path):
    for t in ["#check True", "a\\b", "Bad\n#check True", ""]:
        with pytest.raises(ValueError):
            theorem({"target": t}, [A])
    assert "premise_replay" in tactic([A])
    p = tmp_path / "Paper.txt"
    p.write_text('REPROVE {"origin":"custom","target":"Foo"}\n')
    assert read_cases(p)[0]["target"] == "Foo"
    (tmp_path / "solutions.jsonl").write_text(json.dumps({"target": "Foo", "search": {"winner": []}}))
    (tmp_path / "Solutions.txt").write_text("'proofOfFoo' depends on axioms: [propext, sorryAx]")
    with pytest.raises(ValueError):
        verify_proofs(tmp_path)

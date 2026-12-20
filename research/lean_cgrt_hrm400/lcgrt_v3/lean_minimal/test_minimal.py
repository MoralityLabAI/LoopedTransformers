"""Finite checks for the proof discovery code and independent dispatcher validation."""

from itertools import combinations, product
from random import Random

import pytest

from lcgrt_v3.lean_orbit.sharp import EXAMPLE, verify

from .emit import Compiler
from .expert import CandidateState, prune
from .explain import short_proof, witness_graph
from .planner import parse, prompt
from .regions import (
    COVERS,
    ORDER,
    WORDS,
    basis,
    children,
    compatible,
    expand,
    maximum,
    saturate,
)
from .replay import check_axioms
from .service import run, validate


def test_concrete_point_order():
    nums = dict(zip(WORDS, verify(EXAMPLE)))
    assert len(ORDER) == 1144 and len(COVERS) == 134
    assert set(ORDER) == {(u, v) for u, v in product(WORDS, repeat=2) if nums[u] & ~nums[v] == 0}
    assert len(witness_graph()) == 126


def test_explanation():
    rows = short_proof()
    assert len(rows) == 14 and sum(r["minimum"] for r in rows) == 18
    assert sorted(i for r in rows for i in r["example"]) == list(range(18))


@pytest.mark.parametrize(
    "waves,bound", [("", 12), ("A", 14), ("B", 14), ("AA", 18), ("AB", 15), ("BA", 14), ("BB", 14)]
)
def test_witness_search(waves, bound):
    top, proof, _ = saturate(waves)
    edges = compatible(top)
    chosen = maximum(edges)
    assert len(chosen) == bound
    assert all((edges[i] >> j) & 1 for i, j in combinations(chosen, 2))
    nums = dict(zip(WORDS, verify(EXAMPLE)))
    for t, (parent, move) in proof.items():
        pos, neg = basis(t)
        assert expand(pos, neg) == t
        assert not t[0] & t[1]
        assert any(
            all(nums[w] >> i & 1 for w in pos) and not any(nums[w] >> i & 1 for w in neg) for i in range(18)
        )
        if parent:
            assert (t, move) in children(parent, move[0].upper())


def test_exact_solver_against_brute_force():
    rng = Random(83)
    for n in range(1, 11):
        edges = [0] * n
        for i, j in combinations(range(n), 2):
            if rng.randrange(2):
                edges[i] |= 1 << j
                edges[j] |= 1 << i
        for mask in ((1 << n) - 1, rng.randrange(1 << n)):
            ids = [i for i in range(n) if mask >> i & 1]
            best = max(
                len(a)
                for k in range(len(ids) + 1)
                for a in combinations(ids, k)
                if all((edges[i] >> j) & 1 for i, j in combinations(a, 2))
            )
            assert len(maximum(edges, mask)) == best


def test_provenance_and_cardinality():
    top, proof, _ = saturate("AA")
    chosen = [top[i] for i in maximum(compatible(top))]
    source = Compiler(proof).render(chosen)
    assert "theorem lower" in source
    assert "sorry" not in source and "native_decide" not in source
    with pytest.raises(ValueError):
        Compiler(proof).render(chosen[:-1])
    with pytest.raises(ValueError):
        Compiler(proof).render([chosen[0]] * 18)
    bad = {**proof, chosen[0]: (None, ("a", "a"))}
    with pytest.raises(ValueError):
        Compiler(bad).witness(chosen[0])
    with pytest.raises(ValueError):
        check_axioms("sorryAx")


def test_controller_whitelist():
    assert parse("XY", "BA") == "BA"
    assert parse("YY", "BA") == "AA"
    for bad in ("spin", "xy", "XY\nYY", "AA", "X", None, "XXX"):
        assert parse(bad, "AB") is None
    context = {"A": {"signal": 1}, "B": {"signal": 2}}
    assert "signal" not in str(prompt("basic", "AB", context))
    assert "signal" in str(prompt("expert", "AB", context))
    with pytest.raises(ValueError):
        saturate(["BA"])


def test_mcp_validation():
    row = run({}, "AA", "degree")
    assert len(validate("AA", "degree", row)[0]) == 18
    for edits in (
        {"selected": [0, 0]},
        {"selected": [True]},
        {"schedule": "BB"},
        {"rules": 0},
        {"selected": [999]},
    ):
        with pytest.raises(ValueError):
            validate("AA", "degree", {**row, **edits})


def test_branch_restriction():
    root = CandidateState({str(i): frozenset({"out", "take"}) for i in range(3)})
    edges = [2, 1, 0]
    node = prune(root, edges, [0])
    assert node.domains["1"] == root.domains["1"]
    assert node.domains["2"] == frozenset({"out"})
    with pytest.raises(ValueError):
        prune(node, edges, [0, 2])
    assert "take" in root.domains["2"]

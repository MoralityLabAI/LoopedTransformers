"""Proof replay, malformed inputs, witness inference, and ranking parity."""

import random
from hashlib import sha256
from pathlib import Path

import pytest

from .base import base, transition
from .explain import rows
from .lower import Compiler
from .order import (
    COVERS,
    DOWN,
    EDGES,
    GO,
    OPS,
    RULES,
    UP,
    WORDS,
    N,
    basis,
    bits,
    entails,
    reduce,
)
from .search import check, compress, graph, roots, saturate
from .space import critical_pairs, synthesize, validate


@pytest.fixture(scope="module")
def case():
    return synthesize()


@pytest.fixture(scope="module")
def graph_a():
    return saturate("AAA")


def test_word_table():
    assert N == len(set(WORDS)) == 697 and len(RULES) == 90
    assert sum(map(len, EDGES)) == 4608 and len(COVERS) == 2188
    assert sum(mask.bit_count() for mask in UP) == 94178
    for i, w in enumerate(WORDS):
        assert reduce(w) == (w, [])
        assert UP[i] & DOWN[i] == 1 << i
        for op in OPS:
            assert reduce(op + w)[0] == WORDS[GO[op][i]]
            assert transition(op, w)
            for j in EDGES[i]:
                assert entails(GO[op][i], GO[op][j])


def test_cover_all():
    src = base()
    assert sum(line.startswith("  | k") and "=> exact ⟨(.r" in line for line in src.splitlines()) == 6 * N
    assert "theorem upper" in src and "theorem inj" in src


def test_example(case):
    assert len(critical_pairs()) == 24
    signed = validate(case)
    assert len(case[0]) == 35 and len(set(signed)) == 1394
    assert case[-1] == 20040395038
    for i, ns in enumerate(EDGES):
        assert all(not signed[i] & ~signed[j] for j in ns)


def test_bad_example(case):
    a, b, c, _ = case
    for bad in ((a, b, c, 0), (a, b, c, 1 << 35), (c, b, a, 1), ([0] + a[1:], b, c, 1)):
        with pytest.raises(ValueError):
            validate(bad)


def test_short_proof(case):
    table = rows(case)
    assert len(table) == 26 and sum(len(r["points"]) == 2 for r in table) == 9
    assert sorted(v for r in table for v in r["points"]) == list(range(35))


def test_derivations(graph_a):
    top, proof, stages = graph_a
    assert stages == [2188, 992, 1054, 1054]
    assert len(set(top)) == len(top)
    c = Compiler(proof)
    for t in top[:32]:
        assert c.witness(t).startswith("point")
    bad = {top[0]: (None, (1, 1))}
    with pytest.raises(ValueError):
        Compiler(bad).witness(top[0])
    with pytest.raises(ValueError):
        c.edge(*COVERS[0][::-1])
    with pytest.raises(ValueError):
        c.render(top[:34])


def test_compression(graph_a):
    top, _, _ = graph_a
    for t in top:
        assert not t[0] & t[1]
        a, b = basis(t)
        assert all(t[0] >> i & 1 for i in a)
        assert all(t[1] >> j & 1 for j in b)
    assert len(roots()) == 2188
    assert compress([(1, 0), (1, 2)]) == [(1, 2)]
    with pytest.raises(ValueError):
        compress([(3, 1)])
    with pytest.raises(ValueError):
        saturate("D")


def test_stopping_and_conflicts(graph_a):
    top = graph_a[0][:60]
    edges = graph(top)
    i, j = next((i, j) for i, e in enumerate(edges) for j in range(i + 1, len(top)) if not e >> j & 1)
    for bad in ([], [False], [len(top)], [-1], [0, 0], [i, j]):
        with pytest.raises(ValueError):
            check(top, bad)
    assert len(check(top, [0, next(bits(edges[0]))])) == 2


def test_protocol():
    from .plan import parse

    assert parse(" AAA\n") == "AAA" and parse("ACB") == "ACB"
    for bad in ("", "A", "ABCD", None, "ABC.", "BBB extra", "abc"):
        assert parse(bad) is None
    assert (
        sha256(Path(__file__).with_name("PLAN.md").read_bytes()).hexdigest()
        == "7e84bfc17beeab02e62361f3e1ed3a121b6717880c4d688ce4593edde7fb28c0"
    )


def test_features(graph_a):
    import torch

    from .mesh import BatchedInputs, attrs, inputs

    rng = random.Random(4)
    for size in (1, 2, 29, 64, 129):
        top = rng.sample(graph_a[0], size)
        out = list(map(attrs, top))
        e = graph(top)
        for edges in (e, [0] * size, [(1 << size) - 1 - (1 << i) for i in range(size)]):
            fast = BatchedInputs(out, edges)
            for mask in (1, (1 << size) - 1, rng.randrange(1, 1 << size)):
                assert torch.equal(fast(mask), inputs(out, edges, mask))
    with pytest.raises(ValueError):
        BatchedInputs([[0], [1]], [2, 0])
    with pytest.raises(ValueError):
        fast(0)


def test_certificate():
    src = Path(__file__).with_name("LeanTriple.lean").read_text(encoding="utf8")
    assert src.startswith("import Mathlib\n") and src.count("import ") == 1
    assert "theorem minimum" in src and "IsLeast" in src
    assert src.count("List.forall_mem_cons.mpr") == 595
    for token in ("sorry", "admit", "\naxiom ", "native_decide", "unsafe "):
        assert token not in src

"""Regression tests for the proof language, finite example, planner and query boundary."""

from itertools import product

import pytest

from .batch import LOCAL, collect, dual, validate
from .emit import certificate, route
from .graph import LAWS, bfs, moves, table, targets, valid
from .query import apply, code, decide, lean_check
from .rank import METHODS, features
from .service import check
from .sharp import EXAMPLE, append, verify


def test_enumeration():
    states, rows = table()
    assert [sum(len(w) == i for w in states) for i in range(8)] == [1, 4, 8, 16, 14, 12, 6, 2]
    assert len(states) == 63 and len(rows) == 252
    assert len(LAWS) == 26 and len(LOCAL) == 52 and len(targets()) == 380
    assert all(not pre for _, steps in rows.values() for pre, _, _ in steps)
    assert all(v in states for v, _ in rows.values())


def test_duality_and_cost():
    for u, v in LOCAL:
        path, _ = bfs(u, v)
        assert valid(u, v, path)
        assert valid(v.swapcase(), u.swapcase(), dual(path))
        assert route(path)
        for w, r in moves(u, 5).items():
            assert len(features(u, w, v, r)) == 26
            assert u.swapcase() in moves(w.swapcase(), 5)
    assert bfs("aBaA", "aA", 0) == ([], 0)


def test_18_point_space():
    values = verify(EXAMPLE)
    assert len(set(values)) == 126
    fine, coarse, x = EXAMPLE
    with pytest.raises(ValueError):
        verify((fine, coarse, 0))
    with pytest.raises(ValueError):
        verify((coarse, fine, x))
    with pytest.raises(ValueError):
        verify(([0] + fine[1:], coarse, x))
    for i, word in enumerate(table()[0]):
        w = "".join(c if c.isupper() else "c" + c.upper() + "c" for c in word)
        assert code(w) == i and code("c" + w) == 63 + i
        assert apply(w) == values[i] and apply("c" + w) == values[63 + i]


def test_all_short_queries():
    values = verify(EXAMPLE)
    for n in range(9):
        for w in product("ABc", repeat=n):
            s = "".join(w)
            assert values[code(s)] == apply(s)


def test_queries():
    assert decide("AccB", "A")["equal"]
    assert decide("cc", "")["equal"]
    assert decide("AcAcAcA", "AcA")["equal"]
    assert decide("A", "B")["differing_points"]
    assert "Example.one_test" in lean_check("A", "B")
    assert "exact_test" in lean_check("AcAcAcA", "AcA")
    with pytest.raises(ValueError):
        lean_check("A] sorry", "B")


def test_reject_bad_traces():
    assert not valid("aBaA", "aA", ["aBaA", "aBA", "aA"])
    assert not valid("a", "b", ["a", "aa", "a", "b"])
    assert not valid("a", "b", ["a", "sorry", "b"])
    with pytest.raises(ValueError):
        route(["a", "A"])
    r = {"start": "a", "goal": "b", "plans": {k: {"path": ["a", "b"], "seconds": 0} for k in METHODS}}
    check("a", "b", r)
    with pytest.raises(ValueError):
        check("b", "a", r)
    r["plans"]["linear"]["path"] = ["a", "aa"]
    with pytest.raises(ValueError):
        check("a", "b", r)


def test_rebuild_symbolic(tmp_path):
    packet = collect(None, "bfs")
    paths = validate(packet, "bfs")
    certificate(tmp_path, paths)
    append(tmp_path)
    text = (tmp_path / "LeanOrbit.lean").read_text(encoding="utf8")
    assert "theorem exact_test" in text and "theorem sharp" in text
    assert "sorry" not in text and "native_decide" not in text
    packet["routes"].pop()
    with pytest.raises(ValueError):
        validate(packet, "bfs")
    paths["aa", "a"] = ["bb", "b"]
    with pytest.raises(ValueError):
        certificate(tmp_path, paths)

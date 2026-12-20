"""Independent finite checks for inclusion, interpolation and meeting proof paths."""

import random
from itertools import product

import pytest
import torch

from .algebra import le, query, run
from .decide import exhaust, solve
from .emit import theorem
from .examples import RULES
from .fit import DIM, Recursive
from .graph import Task, corpus, neg, oracle, replay, source
from .search import Search, project
from .service import dispatch


def words(alphabet, depth):
    return [w for i in range(depth + 1) for w in product(alphabet, repeat=i)]


def test_all_signed_pairs():
    ws = words(range(-2, 3), 3)
    points = list(product((True, False), range(3), range(3)))
    values = {w: [run(w, *pt) for pt in points] for w in ws}
    assert len(ws) == 156
    for p, q in product(ws, repeat=2):
        expected = all(a & ~b == 0 for a, b in zip(values[p], values[q], strict=True))
        assert query(2, p, q)["included"] == expected


def test_alignment():
    """Check every pair of word representatives against monotone grid reachability."""

    def path(a, b):
        row = [True] + [False] * (len(b) + 2)
        for x in (0, *a, 0):
            nxt = [False]
            for j, y in enumerate((0, *b, 0)):
                nxt.append(x <= y and (row[j] or row[j + 1] or nxt[-1]))
            row = nxt
        return row[-1]

    ws = words((-2, -1, 1, 2), 3)
    for p, q in product(ws, repeat=2):
        assert le(p, q) == path(p, q)
        assert le(p, q) == le(neg(q), neg(p))


def test_prefix_cut():
    ws = words((-2, -1, 1, 2), 2)
    for w, c, u in product(ws, repeat=3):
        if le(w, c + u):
            assert any(le(w[:k], c) and le(w, w[:k] + u) for k in range(len(w) + 1))


def test_large_levels():
    rng = random.Random(113)
    for _ in range(256):
        p, q = [tuple(rng.choice((-999999, -3, -1, 0, 2, 7, 999999)) for _ in range(18)) for _ in range(2)]
        ans = query(999999, p, q)
        if not ans["included"]:
            assert (ans["masks"][0] & ~ans["masks"][1]) != 0


def test_cycle_and_unknown():
    t = Task.read(RULES[1])
    ref = solve(list(t))
    assert ref["status"] == "refuted" and "Block.reject" in ref["lean"]
    assert solve(list(t), 1) == {"status": "unknown", "expanded": 1, "lean": None}
    assert dispatch(t, None, limit=0)["status"] == "unknown"
    assert solve(RULES[-1], 0)["status"] == "proved"
    assert solve(RULES[-2])["status"] == "refuted"
    assert len(project([source(t)], [source(t)])) == 0


def test_paths():
    for t in corpus(87, 3, 3, 4, 6):
        ref = oracle(t)
        assert ref and replay(t, ref)
        assert exhaust(t)["status"] == "proved"
        for mode in ("forward", "backward", "alternate", "narrow"):
            result = Search(t, None, "weak").initial().finish(mode, 30)
            assert replay(t, result["path"])
            assert len(result["steps"]) >= 3
            assert "D.link" in theorem(t, result["path"], 0)


def test_example_premises():
    for t, expected in zip(
        RULES,
        ["proved", "refuted", "proved", "refuted", "proved", "refuted", "refuted", "proved"],
        strict=True,
    ):
        assert solve(t)["status"] == expected
    with pytest.raises(ValueError):
        theorem(RULES[0], [(0, ()), (1, ())], 0)
    with pytest.raises(ValueError):
        theorem(RULES[0], [(0, (True,))], 0)


@pytest.mark.parametrize(
    "bad",
    [
        [True, [1], []],
        [2, [3], []],
        [2, 0, [0], 1, [], []],
        [2, False, [], 0, [], []],
        [2, 0, [], 1, [], [[0, [], 67, []]]],
        [2, 1, [], 1, [], [[0, [-5], 1, []]]],
    ],
)
def test_reject_invalid_requests(bad):
    with pytest.raises(ValueError):
        solve(bad)


def test_recurrent_budget():
    for kind in ("single", "double"):
        m = Recursive(kind)
        calls = []
        m.mix.register_forward_hook(lambda *_, trace=calls: trace.append(1))
        logits = m(torch.ones(1, 4, DIM), torch.tensor([[True, True, False, False]]))
        assert len(calls) == 6 and sum(p.numel() for p in m.parameters()) == 1521
        assert logits[0, -1].item() == -1e4

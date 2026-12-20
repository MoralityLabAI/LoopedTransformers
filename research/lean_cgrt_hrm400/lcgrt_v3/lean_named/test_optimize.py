"""Minimum checks beyond the shortest variable path bound."""

import random
from itertools import combinations

from .emit import packet
from .optimize import disjoint, hitting, optimize
from .solve import Task, restrict, solve


def test_countermodel_for_a_self_loop():
    t = Task.read([1, 0, [1], 0, [], [[0, [1], 0, []]]])
    base = packet(t)
    assert not base["minimum_certified"]
    answer = optimize(t, base)
    assert answer["minimum_certified"] and answer["blocks"] == [[0]]
    assert "Named.packing" in answer["lean"] and answer["lower_bound"] == 1
    assert not solve(restrict(t, [])).proved


def test_packing_and_cover():
    # Pairwise intersecting sets can require two hits. No size-two packing exists.
    masks = [3, 5, 6]
    assert len(disjoint(masks, lambda: None)) == 1
    assert hitting(masks, 1, lambda: None) is None
    assert hitting(masks, 2, lambda: None).bit_count() == 2


def test_tiny_certified_sizes():
    rng = random.Random(9091)

    def term():
        return rng.randrange(2), rng.choice([(), (1,), (-1,), (1, -1)])

    def fact():
        return *term(), *term()

    for _ in range(80):
        t = Task(1, *fact(), tuple(fact() for _ in range(5)))
        r = solve(t)
        if not r.proved:
            continue
        expected = next(
            k for k in range(6) if any(solve(restrict(t, sub)).proved for sub in combinations(range(5), k))
        )
        out = optimize(t, packet(t))
        assert solve(restrict(t, out["indices"])).proved
        assert out["lower_bound"] <= expected <= len(out["indices"])
        if out["minimum_certified"]:
            assert expected == len(out["indices"])

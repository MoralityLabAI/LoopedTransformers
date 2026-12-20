"""Independent oracle checks and adversarial retrieval proposals."""

import random

import pytest
import torch

from lcgrt_v3.lean_order.algebra import le
from lcgrt_v3.lean_order.decide import exhaust
from lcgrt_v3.lean_order.graph import Task

from .emit import packet, rating, script
from .retrieve import best, features, groups, logits, net, slack
from .service import answer
from .solve import curate, restrict, separates, solve


def tiny():
    return Task.read(
        [4, 0, [2], 2, [-4], [[0, [], 1, [4]], [1, [4], 2, [-3]], [1, [4], 2, [-3]], [1, [], 0, []]]]
    )


def test_derived_rules():
    a = Task.read([4, 0, [2], 1, [4], [[0, [], 1, [4]]]])
    for t, rule in ((a, "left"), (a.dual(), "right")):
        r = solve(t)
        assert r.proved and r.support() == [0]
        assert rule in [s[0] for s in r.trace().values()]
        with pytest.raises(ValueError):
            r.model()
        assert solve(t._replace(n=999999)).proved
    for t in (
        a._replace(start=(4,), end=(2,), facts=((0, (), 1, (2,)),)),
        a.dual()._replace(end=(-4,), start=(-2,), facts=((1, (-2,), 0, ()),)),
    ):
        assert not solve(t).proved


@pytest.mark.parametrize("i,j", [(1, 2), (2, 2), (1, 1)])
def test_nested_fixed_points(i, j):
    t = Task.read([2, 0, [i, j], 0, [j], []])
    for u in (t, t.dual()):
        r = solve(u)
        assert r.proved and len(r.trace()) == 2


def test_inputs():
    for w in ([True], [0], [5], [-5], ["1"], [1] * 25):
        with pytest.raises(ValueError):
            script([4, 0, w, 1, [], []], 0)
    for bad in (True, -1, "0\n#check True"):
        with pytest.raises(ValueError):
            packet(tiny(), index=bad)
    for proposal in ([-1], [True], [0, 0], [5]):
        with pytest.raises(ValueError):
            curate(tiny(), proposal)
    with pytest.raises(ValueError):
        answer([2, 0, [], 1, [], [[i, [1] * 24, i, []] for i in range(11)]], None)


def test_no_premises_and_certificates():
    for w in ((), (-1,), (2, -1), (-1, 2), (-2, -2, 1), (1, -2, 1)):
        for v in ((), (1,), (-2, 1), (2, -2), (-1, -1, 1), (1, -2, 1)):
            t = Task(2, 63, w, 63, v, ())
            r = solve(t)
            assert r.proved == le(w, v)
            if not r.proved:
                assert separates(t, r.model())
                assert not separates(t, (0, [], [], [0] * 64))
    out = packet([999999, 63, [999999], 63, [999999], []])
    assert out["indices"] == [] and out["minimum_certified"]


def test_core_and_missed_proposal():
    t = Task.read([4, 0, [2], 2, [], [[0, [], 1, [4]], [1, [4], 2, []], [1, [4], 2, []], [1, [], 0, []]]])
    ids, p, cuts = curate(t, [3])
    assert p.proved and len(ids) == 2 and ids[0] == 0 and len(cuts) == 2
    assert all(not r.proved and separates(r.task, r.model()) for r in cuts)
    assert packet(t, [3])["minimum_certified"]
    no = packet(tiny(), [0])
    assert no["status"] == "refuted" and no["indices"] == [0, 1, 2, 3] and not no["minimum_certified"]
    assert "Named.Masks.witness" in no["lean"]


def test_graph_policy():
    t = tiny()
    assert groups(t) == [[0], [1, 2]]
    assert rating(t)[t.dst] == 2
    assert best(t, groups(t), slack(t), True) == [0, 1]
    x, a = features(t)
    for kind in ("linear", "single", "double"):
        model = net(kind)
        p = logits(model, x[None], a[None])
        assert p.shape == (1, len(t.facts))
        assert torch.isfinite(p).all()
        p.sum().backward()
        assert all(v.grad is not None for v in model.parameters())
    assert (
        sum(v.numel() for v in net("single").parameters())
        == sum(v.numel() for v in net("double").parameters())
        == 2033
    )


def test_differential():
    rng = random.Random(458911)

    def word():
        return tuple(rng.choice((1, -1, 2, -2)) for _ in range(rng.randrange(5)))

    def edge():
        return rng.randrange(3), word(), rng.randrange(3), word()

    for _ in range(240):
        t = Task(2, *edge(), tuple(edge() for _ in range(rng.randrange(8))))
        r = solve(t)
        assert r.proved == solve(t.dual()).proved
        assert len(r.why) <= len(r.terms) ** 2 and r.popped <= len(r.why)
        assert exhaust(t)["status"] == ("proved" if r.proved else "refuted")
        rating_t = rating(t)
        assert all(rating_t[b] <= rating_t[a] + 1 for a, _, b, _ in t.facts)
        if r.proved:
            ids = r.support()
            assert len(ids) >= rating_t[t.dst] and solve(restrict(t, ids)).proved
        else:
            assert separates(t, r.model())
            assert r.popped == len(r.why)

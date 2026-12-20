"""Independent exact arithmetic and fail-closed tests for the bounded ranker."""

from fractions import Fraction as F
from random import Random

import numpy as np
import pytest
import torch
from research_gym.core import CandidateState

from .exact import (
    ZERO,
    adaptive,
    audit,
    check_equation,
    dense,
    direct,
    exact_top,
    interval,
    refine,
    step,
)
from .service import allowed, terms_in
from .train import SCALE, Bounded, quantize
from .vector import COMMON, LIMIT, score_grid, winners
from .witness import apply, assemble, substitute


def reference(row, p):
    a, b = row[:8], F(row[-1])
    z, y = p[:8], p[-1]
    for _ in range(2):
        z = [max(F(0), v + (s + y) / 4) for v, s in zip(a, z)]
    return (*z, b + F(3, 16) * (sum(z[:4]) - sum(z[4:])) + y / 8)


def test_scalar_and_recurrent_equations():
    rand = Random(11)
    examples = [[rand.randint(-10000, 10000) for _ in range(9)] for _ in range(80)]
    examples.extend([[0] * 9, [2**100] * 9, [-(2**100)] * 9, [-2] * 8 + [7], [1, -1] * 4 + [0]])
    for r in examples:
        v = check_equation(r, direct(r))
        z = [max(F(0), (4 * a + v) / 3) for a in r[:8]]
        assert reference(r, (*z, v)) == (*z, v)
        p, u, scale = ZERO, (F(0),) * 9, 1
        for _ in range(12):
            q = step(r, p, scale)
            u = reference(r, u)
            scale *= 256
            assert tuple(F(n, scale) for n in q) == u
            lo, hi = interval(p, q)
            assert lo <= v * scale * 5 <= hi
            p = q
        with pytest.raises(ValueError):
            check_equation(r, v + 1)


def test_decisions():
    rand = Random(33)
    for n in range(1, 41):
        rows = [[rand.randint(-10, 10) for _ in range(9)] for _ in range(n)]
        t = adaptive(rows)
        top = audit(rows, t)
        assert top == exact_top(rows)
        assert t["winner"] is None or top == [t["winner"]]
        assert t["updates"] <= n * 16


def test_ties_and_abstention():
    rows = [[0] * 8 + [10], [0] * 8 + [11], [0] * 8 + [11]]
    assert adaptive(rows)["remaining"] == [1, 2]
    assert adaptive(rows)["winner"] is None
    assert adaptive(rows[:2], 1)["winner"] is None
    assert adaptive(rows[:2])["winner"] == dense(rows[:2]) == 1
    t = adaptive(rows)
    t["winner"] = 2
    with pytest.raises(ValueError):
        audit(rows, t)


def test_prune_requires_strict_proof():
    state = CandidateState({"top": frozenset(["0", "1"])})
    rhs = CandidateState({"top": frozenset(["1"])})
    assert refine(state, {"0": (0, 1), "1": (1, 2)}) == state
    assert refine(state, {"0": (0, 1), "1": (2, 3)}) == rhs
    with pytest.raises(ValueError):
        refine(state, {"0": (0, 1), "1": (1, 2)}, rhs)
    with pytest.raises(ValueError):
        refine(state, {"0": (1, 0), "1": (2, 3)})
    with pytest.raises(ValueError):
        refine(state, {"1": (2, 3)})


@pytest.mark.parametrize("bad", [[], [[0] * 8], [[False] * 9], [[0.1] * 9]])
def test_bad_anchor(bad):
    with pytest.raises(ValueError):
        adaptive(bad)
    with pytest.raises(ValueError):
        exact_top(bad)


def test_float_worker_matches_quantized_grid():
    m = Bounded().double()
    row = [2, 6, -2, 5, 2, 0, -5, 1, -11]
    with torch.no_grad():
        m.inputs[-1].weight.zero_()
        m.inputs[-1].bias.copy_(torch.tensor(row, dtype=torch.double) / SCALE)
        x = torch.zeros(1, 2, 26, dtype=torch.double)
        assert quantize(m.inputs(x))[0][0] == row
        p = ZERO
        for t in range(1, 7):
            p = step(row, p, 256 ** (t - 1))
            got = m(x, torch.tensor([[True, False]]), t).tolist()[0]
            assert got == [p[8] / (256**t * SCALE), -1e4]
    with pytest.raises(ValueError):
        quantize(torch.tensor([float("nan")]))


def test_vector_sweep_limits_and_ties():
    rng = np.random.default_rng(33)
    mat = rng.integers(-LIMIT, LIMIT + 1, size=(44, 70, 9), dtype=np.int64)
    mat[0] = LIMIT
    mat[1] = -LIMIT
    mat[2, :4] = 0
    s = score_grid(mat)
    for i, j in np.ndindex(mat.shape[:2]):
        assert int(s[i, j]) == direct(mat[i, j].tolist()) * COMMON
    mask = np.ones(s.shape, dtype=bool)
    mask[:, 0] = False
    top, tied = winners(mat, mask)
    assert list(top[:2]) == [1, 1] and tied[:2].all()
    with pytest.raises(ValueError):
        winners(mat, ~np.ones_like(mask))
    mat[0, 0, 0] = np.iinfo(np.int64).min
    with pytest.raises(ValueError):
        score_grid(mat)
    with pytest.raises(ValueError):
        score_grid(mat.astype(float))


def test_mined_term_is_in_scope():
    sig = "∀ f, Foo q (Foo.choice f hf) (Foo.second f hg) = Foo.choice f hf"
    assert terms_in(sig, "Foo", ["f", "hf"]) == ["Foo.choice"]
    assert terms_in("X.Foo.choice f hf", "Foo", ["f", "hf"]) == []
    assert substitute("w x.wrong w", "a") == "(a) x.wrong (a)"
    assert not allowed("X\n#print axioms X")
    with pytest.raises(ValueError):
        apply("X\nsorry", "example")
    with pytest.raises(ValueError):
        assemble("term", ["name"])

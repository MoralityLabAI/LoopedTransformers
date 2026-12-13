import math
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from research_gym.scripts.loopscope_toy import LoopedChase, make_batch
from research_gym.scripts.rlens3050 import relevance_rules, trace, fit, roots, score_root


def test_backward_rules_and_restore():
    m = nn.LayerNorm(4, elementwise_affine=False)
    x = torch.tensor([[-2., -0.5, 0.5, 2.]], requires_grad=True)
    v = torch.tensor([[1., 2., 4., -1.]])
    native_gelu, native_ln = F.gelu(x), m(x)
    original = F.gelu
    with relevance_rules(m):
        yg, yn = F.gelu(x), m(x)
        assert torch.equal(yg, native_gelu) and torch.equal(yn, native_ln)
        gg = torch.autograd.grad(yg.sum(), x)[0]
        gn = torch.autograd.grad((yn * v).sum(), x)[0]
        assert torch.allclose(gg, 0.5 * (1 + torch.erf(x / math.sqrt(2))))
        scale = (x.var(-1, unbiased=False, keepdim=True) + m.eps).rsqrt()
        assert torch.allclose(gn, (v - v.mean(-1, keepdim=True)) * scale)
    assert F.gelu is original
    assert torch.equal(m(x), native_ln)


def fixture():
    torch.set_num_threads(2)
    torch.manual_seed(7)
    m = LoopedChase(8, 32, 2, 4).eval().requires_grad_(False)
    cfg = dict(n_nodes=8, max_train_depth=3, loops=4, fixed_depth=True)
    rows, x, h = roots(make_batch, cfg, 202612130000, 4, set())
    return m, cfg, rows, x, h


def test_native_forward_parity_and_equal_dose():
    m, cfg, rows, x, h = fixture()
    with torch.no_grad():
        native = m.readout(m(x, 4)[-1])
        j, sj, _ = trace(m, x, 4)
        r, sr, _ = trace(m, x, 4, relp=True)
        assert torch.equal(native, j) and torch.equal(j, r)
        assert all(torch.equal(a, b) for a, b in zip(sj, sr))
        zero, _, _ = trace(m, x, 4, shift=(0, torch.zeros(32)))
        assert torch.equal(native, zero)
        shift = torch.ones(32) * 0.1
        _, st, actual = trace(m, x, 4, shift=(0, shift))
        assert torch.equal(st[0][:, :-1], sj[0][:, :-1])
        assert torch.allclose(actual[0], shift.norm().expand(len(x)))
    j, norms = fit(m, x, 4, 8, 2, False)
    r, _ = fit(m, x, 4, 8, 2, True)
    assert not torch.allclose(j, r)
    row = score_root(m, x[:1], h[0], rows[0], {"J": j, "R": r}, 0.1 * norms, 3, 4)
    assert len(row["readouts"]) == 4 and set(row["interventions"]) == {"1", "3"}
    for s, arms in row["interventions"].items():
        for a in arms.values():
            assert math.isclose(a["delivered_norm"], float(0.1 * norms[int(s)-1]), rel_tol=1e-4)


def test_batch_fit_and_split_collision():
    m, cfg, _, x, _ = fixture()
    for relp in (False, True):
        a, n = fit(m, x, 4, 8, 1, relp)
        b, q = fit(m, x, 4, 8, 4, relp)
        assert torch.allclose(a, b, atol=2e-6, rtol=1e-4)
        assert torch.allclose(n, q, atol=2e-6, rtol=1e-4)
    seen = set()
    roots(make_batch, cfg, 202612130000, 4, seen)
    with pytest.raises(ValueError, match="duplicate graph root"):
        roots(make_batch, cfg, 202612130000, 4, seen)

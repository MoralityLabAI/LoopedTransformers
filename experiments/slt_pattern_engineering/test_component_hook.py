import pytest
import torch
from torch import nn

from component_hook import ComponentCredit
from component_response import factor_response


def fixture(seed):
    rng = torch.Generator().manual_seed(seed)
    rnd = lambda *s: torch.randn(*s, generator=rng, dtype=torch.double)
    layer = nn.Linear(5, 5).double()
    with torch.no_grad():
        layer.weight.copy_(rnd(5, 5) / 3)
        layer.bias.copy_(rnd(5) / 3)
    return layer, rnd(2, 3, 5), rnd(5, 3), rnd(3, 5), rnd(4, 5, 5)


@pytest.mark.parametrize('seed', range(8))
def test_pass_credit(seed):
    layer, x, v, u, deltas = fixture(seed)
    copies = layer.weight.detach().repeat(4, 1, 1).requires_grad_()
    h = x
    for w in copies:
        h = torch.tanh(nn.functional.linear(h, w, layer.bias))
    pg = torch.autograd.grad(h.square().mean(), copies)[0]
    expected = factor_response(pg, deltas, v, u)
    with ComponentCredit(layer, v, u, 4) as cap:
        h = x
        for _ in range(4):
            h = torch.tanh(layer(h))
        full = torch.autograd.grad(h.square().mean(), layer.weight)[0]
        actual = cap.finish(deltas)
        assert torch.allclose(full, pg.sum(0), atol=1e-12, rtol=1e-12)
        for a, b in zip(actual, expected):
            assert torch.allclose(a, b, atol=1e-12, rtol=1e-12)
    assert len(layer._forward_hooks) == 0


def test_incomplete_and_stale():
    layer, x, v, u, deltas = fixture(7)
    with ComponentCredit(layer, v, u, 1) as cap:
        z = layer(x)
        with pytest.raises(ValueError, match='incomplete'):
            cap.finish(deltas)
        torch.autograd.grad(z.sum(), layer.weight)
        with torch.no_grad():
            layer.weight.add_(.01)
        with pytest.raises(ValueError, match='stale'):
            cap.finish(deltas)


def test_reject_dependent():
    layer, _, v, u, _ = fixture(7)
    with pytest.raises(ValueError, match='dependent'):
        ComponentCredit(layer, v[:, [0, 0]], u[[0, 0]], 1)

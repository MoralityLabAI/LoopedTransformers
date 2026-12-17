"""LMT-01: compress the decoder-tangent game to the number of loop depths."""
import math

import torch

from tangent import cg


def cached_tangent(decode, z, gs, ridge=.01, steps=512, cg_steps=128):
    """Only one CG solve per depth. Return direction, bounds, Jd, and cost."""
    if ridge <= 0 or steps < 1 or cg_steps < 1:
        raise ValueError('positive ridge and iteration counts required')
    value, vjp = torch.func.vjp(decode, z)
    if gs.shape[1:] != value.shape or len(gs) < 2:
        raise ValueError('incompatible depth gradients')
    calls = 0

    def jvp(v):
        return torch.func.jvp(decode, (z,), (v,))[1].detach()

    def metric(v):
        nonlocal calls
        calls += 1
        return vjp(jvp(v))[0].detach() + ridge * v

    q = torch.stack([vjp(g)[0].detach().flatten() for g in gs])
    x = torch.stack([cg(metric, u.reshape_as(z), steps=cg_steps).flatten() for u in q])
    hx = torch.stack([metric(u.reshape_as(z)).flatten() for u in x])
    # All following game iterations take place in depth space, not latent space.
    c = q @ x.T
    s = (x @ hx.T + hx @ x.T) / 2
    r = q - hx
    b = c + c.T - s + (r @ r.T) / ridge
    scale = gs.flatten(1).norm(dim=1).max().item()
    if scale == 0:
        return torch.zeros_like(z), 0., 0., torch.zeros_like(value), calls
    eta = math.sqrt(2 * math.log(len(gs)) / steps) / scale
    logp = torch.zeros(len(gs), dtype=z.dtype, device=z.device)
    total = torch.zeros_like(logp)
    best, lower, upper = total.clone(), 0., float('inf')
    for t in range(1, steps + 1):
        p = logp.softmax(0)
        energy = (p @ s @ p).item()
        upper = min(upper, math.sqrt(max(0., (p @ b @ p).item())))
        coeff = p / math.sqrt(energy) if energy > 0 else torch.zeros_like(p)
        total += coeff
        avg = total / t
        lo = (c @ avg).min().item()
        if lo > lower:
            best, lower = avg.clone(), lo
        logp -= eta * (c @ coeff)
    dz = (best @ x).reshape_as(z)
    dw = jvp(dz)
    norm = math.sqrt(dw.square().sum().item() + ridge * dz.square().sum().item())
    if norm > 1:
        dz, dw = dz / norm, dw / norm
    lower = (gs.flatten(1) @ dw.flatten()).min().item()
    return dz, lower, upper, dw, calls


def self_test():
    dtype = torch.float64
    z = torch.tensor([.3, -.2, .5], dtype=dtype)
    a = torch.tensor([[1., 2., 0.], [0., 1., 1.], [1., 0., -1.], [2., 1., 1.]], dtype=dtype)
    decode = lambda v: torch.sin(a @ v)
    gs = torch.tensor([[1., -.2, .3, .2], [.2, 1., -.3, .5]], dtype=dtype)
    ridge = .1
    j = torch.func.jacrev(decode)(z)
    h = j.T @ j + ridge * torch.eye(3, dtype=dtype)
    q = gs @ j
    diff = q[0] - q[1]
    hinv_diff = torch.linalg.solve(h, diff)
    p = (-(q[1] @ hinv_diff) / (diff @ hinv_diff)).clamp(0, 1)
    mix = q[1] + p * diff
    exact = math.sqrt((mix @ torch.linalg.solve(h, mix)).item())
    dz, lo, hi, dw, calls = cached_tangent(decode, z, gs, ridge=ridge)
    assert lo <= exact + 1e-10 and hi >= exact - 1e-10 and hi-lo < .02, (lo, hi, exact)
    assert dw.square().sum() + ridge * dz.square().sum() <= 1 + 1e-10
    assert (dw - j @ dz).norm() < 1e-10
    assert calls <= 8
    _, lo1, hi1, _, calls1 = cached_tangent(decode, z, gs, ridge=ridge, cg_steps=1)
    assert lo1 <= exact + 1e-10 and hi1 >= exact - 1e-10 and calls1 <= 4
    _, lo0, hi0, _, _ = cached_tangent(lambda v: v * 0, z, torch.ones(2, 3, dtype=dtype))
    assert lo0 == hi0 == 0
    print(f'cached tangent checks passed; exact={exact:.9f}, bracket=[{lo:.9f}, {hi:.9f}], '
          f'metric products={calls}; one-CG bracket=[{lo1:.9f}, {hi1:.9f}], products={calls1}')


if __name__ == '__main__':
    self_test()

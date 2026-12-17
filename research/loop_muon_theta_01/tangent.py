"""Matrix-free regularized decoder-tangent maximin oracle (CPU-tested)."""
import math

import torch


def cg(matvec, b, steps=128, rtol=1e-10):
    x = torch.zeros_like(b)
    r = b.clone()
    p = r.clone()
    rr = r.square().sum()
    target = rtol * b.norm().item()
    for _ in range(steps):
        if rr.sqrt().item() <= target:
            break
        ap = matvec(p)
        denom = (p * ap).sum()
        if denom <= 0:
            raise ValueError('metric must be positive definite')
        alpha = rr / denom
        x = x + alpha * p
        r = r - alpha * ap
        new_rr = r.square().sum()
        p = r + new_rr / rr * p
        rr = new_rr
    return x


def robust_tangent(decode, z, gs, ridge=.01, steps=256, cg_steps=128):
    """Return dz, primal/dual estimates, and local physical displacement.

    decode(z) returns a single flattened weight vector (or tensor), with the
    same shape as gs[0]. Decode must be deterministic and differentiable.
    Exact-arithmetic certificates assume exact JVP/VJP and ridge > 0.
    """
    if ridge <= 0 or steps < 1 or cg_steps < 1:
        raise ValueError('positive ridge and iteration counts required')
    value, vjp = torch.func.vjp(decode, z)
    if gs.shape[1:] != value.shape or len(gs) < 2:
        raise ValueError('incompatible depth gradients')

    def jvp(v):
        return torch.func.jvp(decode, (z,), (v,))[1].detach()

    def metric(v):
        return vjp(jvp(v))[0].detach() + ridge * v

    qs = torch.stack([vjp(g)[0].detach() for g in gs])
    a = qs.flatten(1)
    # ||J^T g||_(J^T J + ridge I)^-1 <= ||g||_F.
    scale = gs.flatten(1).norm(dim=1).max().item()
    if scale == 0:
        return torch.zeros_like(z), 0., 0., torch.zeros_like(value)
    eta = math.sqrt(2 * math.log(len(gs)) / steps) / scale
    logp = torch.zeros(len(gs), dtype=z.dtype, device=z.device)
    total = torch.zeros_like(z)
    best, lower, upper = total.clone(), 0., float('inf')
    for t in range(1, steps + 1):
        q = (logp.softmax(0) @ a).reshape_as(z)
        x = cg(metric, q, steps=cg_steps)
        hx = metric(x)
        energy = (x * hx).sum().item()
        residual = q - hx
        # Completing the square gives an upper bound even for inexact CG.
        upper2 = 2 * (q * x).sum().item() - energy + residual.square().sum().item() / ridge
        upper = min(upper, math.sqrt(max(0., upper2)))
        d = x / math.sqrt(energy) if energy > 0 else torch.zeros_like(x)
        total += d
        avg = total / t
        lo = (a @ avg.flatten()).min().item()
        if lo > lower:
            best, lower = avg.clone(), lo
        logp -= eta * (a @ d.flatten())
    # Recheck feasibility of final average using the physical metric.
    delta = jvp(best)
    norm = math.sqrt(delta.square().sum().item() + ridge * best.square().sum().item())
    if norm > 1:
        best, delta = best / norm, delta / norm
        lower = (a @ best.flatten()).min().item()
    return best, lower, upper, delta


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
    # Two-depth dual is a scalar convex quadratic; minimize analytically.
    diff = q[0] - q[1]
    hinv_diff = torch.linalg.solve(h, diff)
    p = (-(q[1] @ hinv_diff) / (diff @ hinv_diff)).clamp(0, 1)
    mix = q[1] + p * diff
    exact = math.sqrt((mix @ torch.linalg.solve(h, mix)).item())
    dz, lo, hi, dw = robust_tangent(decode, z, gs, ridge=ridge, steps=256)
    assert lo <= exact + 1e-10 and hi >= exact - 1e-10 and hi-lo < .02, (lo, hi, exact)
    assert dw.square().sum() + ridge * dz.square().sum() <= 1 + 1e-10
    assert (dw - j @ dz).norm() < 1e-10
    assert abs((gs @ dw).min().item() - lo) < 1e-10
    # One CG step gives a deliberately loose, still valid dual upper bound.
    _, lo1, hi1, _ = robust_tangent(decode, z, gs, ridge=ridge, steps=64, cg_steps=1)
    assert lo1 <= exact + 1e-10 and hi1 >= exact - 1e-10
    # Anchor finite differences at the original weight, not the reconstruction.
    eps = 1e-5
    assert ((decode(z + eps * dz) - decode(z)) / eps - dw).norm() < 2e-5
    _, lo0, hi0, _ = robust_tangent(lambda v: v * 0, z, torch.ones(2, 3, dtype=dtype))
    assert lo0 == hi0 == 0
    print(f'4 tangent checks passed; exact={exact:.9f}, bracket=[{lo:.9f}, {hi:.9f}], '
          f'inexact-CG bracket=[{lo1:.9f}, {hi1:.9f}]')


if __name__ == '__main__':
    self_test()

"""RFW-01 stage A: isolated fast-weight writes, CPU development only."""
import argparse
import json
import math
from pathlib import Path

import torch


def ns_polar(g, steps=12):
    """Rank-preserving classical Newton-Schulz, FP32 or FP64; not Muon proper."""
    x = g / g.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
    for _ in range(steps):
        x = 1.5 * x - 0.5 * ((x @ x.mT) @ x)
    return x


def match_norm(d, budget):
    return d * (budget / d.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-12))


def capped(d, budget):
    return d * (budget / d.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-12)).clamp(max=1)


def line_search(d, k, e, budget):
    y = d @ k
    a = (e * y).sum(dim=(-2, -1), keepdim=True) / y.square().sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
    return capped(a.clamp_min(0) * d, budget)


def trust_region(k, e, budget):
    """Frobenius-constrained least squares via SVD and scalar dual search (2D oracle)."""
    u, s, vh = torch.linalg.svd(k, full_matrices=False)
    keep = s > s.max() * max(k.shape) * torch.finfo(k.dtype).eps
    s, u, vh = s[keep], u[:, keep], vh[keep, :]
    if s.numel() == 0 or budget.item() == 0:
        return e.new_zeros(e.shape[0], k.shape[0])
    b = e @ vh.mT
    def solve(lam):
        return (b * (s / (s.square() + lam))) @ u.mT
    z = solve(0.)
    if z.norm() <= budget:
        return z
    lo, hi = 0., 1.
    while solve(hi).norm() > budget:
        hi *= 2
    for _ in range(60):
        mid = (lo + hi) / 2
        if solve(mid).norm() > budget:
            lo = mid
        else:
            hi = mid
    return solve(hi)


def interventions(k, p, e):
    """Common residual, equal Frobenius cap; oracle key/protection access."""
    g = e @ k.mT
    budget = g.norm(dim=(-2, -1), keepdim=True)
    polar = ns_polar(g)
    eye = torch.eye(k.shape[-2], dtype=k.dtype, device=k.device)
    null = eye - p @ torch.linalg.pinv(p)
    shielded = g @ null
    return {
        'raw': g,
        'raw_line': line_search(g, k, e, budget),
        'polar_equal': match_norm(polar, budget),
        'polar_line': line_search(polar, k, e, budget),
        'dual_cap': capped(e @ torch.linalg.pinv(k), budget),
        'trust_region': trust_region(k, e, budget),
        'shield_line': line_search(shielded, k, e, budget),
        'shield_dual_cap': capped(e @ torch.linalg.pinv(null @ k) @ null, budget),
        'shield_trust_region': trust_region(null @ k, e, budget) @ null,
    }


def test():
    torch.manual_seed(92)
    d = 8
    k = torch.eye(d, dtype=torch.float64)[:, :3]
    p = torch.eye(d, dtype=torch.float64)[:, 3:6]
    e = torch.diag(torch.tensor([1., 2., 4.], dtype=k.dtype))
    a = interventions(k, p, e)
    assert torch.allclose(a['raw'] @ k, e)
    assert (a['polar_equal'] @ k - e).norm() > .1
    # For orthonormal keys: normalized polar squared relative residual.
    s = torch.linalg.svdvals(e)
    expected = 2 - 2 * s.sum() / (math.sqrt(3) * s.norm())
    assert torch.allclose((a['polar_equal'] @ k - e).square().sum() / e.square().sum(), expected, atol=1e-8)
    assert torch.allclose(a['shield_dual_cap'] @ p, torch.zeros_like(e), atol=1e-10)
    assert torch.allclose(a['shield_dual_cap'] @ k, e, atol=1e-10)
    assert torch.equal(ns_polar(torch.zeros(4, 5)), torch.zeros(4, 5))
    g = torch.randn(3, 1, dtype=k.dtype) @ torch.randn(1, 8, dtype=k.dtype)
    assert torch.allclose(match_norm(ns_polar(g), g.norm()), g, atol=1e-10)
    for mode in ['orthogonal', 'correlated', 'conflict']:
        k, p, e = world(7, mode)
        a = interventions(k, p, e)
        for v in a.values():
            assert torch.isfinite(v).all() and v.norm() <= a['raw'].norm() + 1e-9
        assert (a['shield_line'] @ p).norm() < 1e-9
        assert (a['shield_dual_cap'] @ p).norm() < 1e-8
        assert (a['raw_line'] @ k - e).norm() <= (a['raw'] @ k - e).norm() + 1e-9
        for v in a.values():
            assert (a['trust_region'] @ k - e).norm() <= (v @ k - e).norm() + 1e-9
        assert (a['shield_trust_region'] @ p).norm() < 1e-9
        assert (a['shield_trust_region'] @ k - e).norm() <= (a['shield_dual_cap'] @ k - e).norm() + 1e-9
    # Gradient smoke: NS through batched writes.
    g = torch.randn(2, 6, 8, requires_grad=True)
    ns_polar(g, 5).square().sum().backward()
    assert torch.isfinite(g.grad).all()
    return 'PASS: algebraic, budget, protection, zero/rank-one, gradient checks'


def world(seed, mode):
    rng = torch.Generator().manual_seed(seed)
    def rand(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.float64)
    q = torch.linalg.qr(rand(16, 16)).Q
    k, p = q[:, :4], q[:, 4:8]
    if mode == 'correlated':
        k = k + 1.5 * k[:, :1]
    elif mode == 'conflict':
        k = k + 2 * p[:, :1]
    k = k / k.norm(dim=0, keepdim=True)
    e = rand(8, 4) * torch.tensor([.25, .5, 1., 2.], dtype=k.dtype)
    return k, p, e


def run(n=64):
    rows = []
    for mode in ['orthogonal', 'correlated', 'conflict']:
        for seed in range(1000, 1000 + n):
            k, p, e = world(seed, mode)
            arms = interventions(k, p, e)
            for arm, d in arms.items():
                rows.append(dict(root_id=f'{mode}:{seed}', seed=seed, mode=mode, arm=arm,
                    residual=float((d @ k - e).square().sum() / e.square().sum()),
                    collateral=float((d @ p).square().sum() / e.square().sum()),
                    dose=float(d.norm() / arms['raw'].norm())))
    means = {}
    for r in rows:
        key = r['mode'] + '/' + r['arm']
        acc = means.setdefault(key, dict(residual=0., collateral=0., dose=0.))
        for field in acc:
            acc[field] += r[field] / n
    return dict(stage='development_only', seed_range=[1000, 999+n], roots_per_stratum=n,
                shared_seeds_across_strata=True, confirmation_authorized=False,
                units='generated matrix world; reuse across strata', n_cases=len(rows),
                torch_version=torch.__version__, means=means, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('receipt.json'))
    parser.add_argument('--roots', type=int, default=64)
    parser.add_argument('--test-only', action='store_true')
    a = parser.parse_args()
    torch.set_num_threads(1)
    print(test())
    if not a.test_only:
        result = run(a.roots)
        a.out.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
        print(json.dumps(result['means'], indent=2, sort_keys=True))


if __name__ == '__main__':
    main()

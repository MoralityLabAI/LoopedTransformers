"""CPU development probe: tied recurrent network and local Langevin covariance."""
import argparse
import copy
import json
import math
from pathlib import Path

import torch
from torch import nn


class Recurrent(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = nn.GRUCell(1, 12)
        self.out = nn.Linear(12, 1)

    def forward(self, x):
        h = x.new_zeros(x.shape[0], 12)
        logits = []
        for t in range(x.shape[1]):
            h = self.cell(x[:, t : t + 1], h)
            logits.append(self.out(h).squeeze(-1))
        return torch.stack(logits, dim=1)


def batch(rng, n, depth, p):
    x = (torch.rand(n, depth, generator=rng) < p).float()
    return x, x.cumsum(1).remainder(2)


def loss(model, data):
    x, y = data
    return nn.functional.binary_cross_entropy_with_logits(model(x), y)


def score(model, data):
    x, y = data
    return ((model(x) >= 0) == y.bool()).float().mean(0)


def run(seed=42):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    r = torch.Generator().manual_seed(seed + 1)
    m = Recurrent()
    opt = torch.optim.Adam(m.parameters(), lr=0.015)
    probs = [.15, .4, .6, .85]
    for _ in range(240):
        opt.zero_grad()
        l = sum(loss(m, batch(r, 24, 8, p)) for p in probs) / 4
        l.backward()
        opt.step()
    initial = copy.deepcopy(m)
    train = [batch(r, 24, 8, p) for p in probs]
    dev = batch(r, 48, 16, .5)
    readout = batch(r, 64, 16, .5)
    depths = [1, 2, 4, 8, 16]
    idx = [d - 1 for d in depths]
    with torch.no_grad():
        base = score(m, readout)[idx].tolist()
    center = [p.detach().clone() for p in m.parameters()]
    beta, gamma, eta = 32.0, 64.0, 0.0005
    chains = []
    for c in range(4):
        m.load_state_dict(initial.state_dict())
        cr = torch.Generator().manual_seed(seed + 100 + c)
        rows = []
        for t in range(320):
            m.zero_grad(set_to_none=True)
            ls = torch.stack([loss(m, d) for d in train])
            local = sum((p - p0).square().sum() for p, p0 in zip(m.parameters(), center))
            energy = beta * ls.mean() + gamma * local / 2
            if t >= 120 and t % 4 == 0:
                with torch.no_grad():
                    # Smooth observable: log probability of the correct bit at each depth.
                    x, y = dev
                    logits = m(x)
                    obs = -nn.functional.binary_cross_entropy_with_logits(logits, y, reduction='none').mean(0)[idx]
                    rows.append(torch.cat((obs, ls)).detach())
            energy.backward()
            with torch.no_grad():
                for p in m.parameters():
                    p.add_(p.grad, alpha=-eta)
                    p.add_(torch.randn(p.shape, generator=cr), alpha=math.sqrt(2 * eta))
        chains.append(torch.stack(rows))
    samples = torch.stack(chains).double()
    flat = samples.flatten(0, 1)
    centered = flat - flat.mean(0)
    atlas = -beta * (centered[:, :5].T @ centered[:, 5:]) / len(flat)
    estimates = []
    for ch in samples:
        z = ch - ch.mean(0)
        estimates.append(-beta * z[:, :5].T @ z[:, 5:] / len(ch))
    # Conventional unsplit R-hat diagnostic, insufficient by itself for sampler qualification.
    n = samples.shape[1]
    w = samples.var(1, unbiased=True).mean(0)
    b = n * samples.mean(1).var(0, unbiased=True)
    rhat = (((n - 1) / n * w + b / n) / w.clamp_min(1e-30)).sqrt()
    g = atlas[3] - atlas[3].mean()
    dose = .08
    direction = g / g.norm().clamp_min(1e-12) * dose
    sham = torch.tensor([1., -1., 0., 0.], dtype=torch.double) * (dose / math.sqrt(2))
    # Paired actual SGD continuation. Different estimand from equilibrium susceptibility.
    # All arms consume all four shards, with fixed total loss weight and equal compute.
    results = {}
    for name, shift in [('static', torch.zeros(4)), ('selected', direction), ('opposite', -direction), ('fixed_sham', sham)]:
        model = copy.deepcopy(initial)
        optimizer = torch.optim.SGD(model.parameters(), lr=.02)
        weights = .25 + shift
        assert weights.min() >= 0 and abs(float(weights.sum()) - 1) < 1e-6
        for _ in range(20):
            optimizer.zero_grad()
            objective = sum(float(wi) * loss(model, d) for wi, d in zip(weights, train))
            objective.backward()
            optimizer.step()
        with torch.no_grad():
            results[name] = {'weights': weights.tolist(), 'accuracy': score(model, readout)[idx].tolist(), 'readout_loss': float(loss(model, readout))}
    assert torch.isfinite(atlas).all() and torch.isfinite(rhat).all()
    return {'evidence': 'PILOT_ONLY: one trained checkpoint, public synthetic roots, unqualified sampler', 'seed': seed, 'parameters': sum(p.numel() for p in m.parameters()), 'depths': depths, 'shards': probs, 'baseline_accuracy': base, 'posterior': {'beta': beta, 'gamma': gamma, 'eta': eta, 'chains': 4, 'draws_per_chain': int(n), 'burnin': 120, 'max_unsplit_rhat': float(rhat.max()), 'atlas': atlas.tolist(), 'chain_atlases': [a.tolist() for a in estimates]}, 'sgd_continuation': results, 'warning': 'Covariance estimates concern the local Gibbs distribution, not the SGD update; no LLC or causal confirmation. No ESS or step-size sensitivity yet.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    receipt = json.dumps(run(args.seed), indent=2, allow_nan=False) + '\n'
    if args.out:
        with args.out.open('x') as handle:
            handle.write(receipt)
    else:
        print(receipt, end='')

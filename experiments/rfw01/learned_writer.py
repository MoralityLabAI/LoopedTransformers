"""RFW-01 stage B0: tiny tied packet transformer, mutable per-episode matrix."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from preflight import capped, match_norm, ns_polar


class Writer(nn.Module):
    def __init__(self, arm, loops, d=32, m=16, symbols=8):
        super().__init__()
        self.arm, self.loops, self.m, self.symbols = arm, loops, m, symbols
        self.address = nn.Embedding(symbols, d)
        self.value = nn.Embedding(symbols, d)
        self.key = nn.Linear(d, m, bias=False)
        self.read = nn.Linear(m, d, bias=False)
        self.block = nn.TransformerEncoderLayer(d, 4, 2*d, dropout=0., batch_first=True, norm_first=True)
        self.target = nn.Linear(d, m)
        self.gate = nn.Linear(d, 1)
        self.decode = nn.Linear(m, symbols)

    def forward(self, addresses, values, trace=False):
        b, packets, _ = addresses.shape
        keys = F.normalize(self.key(self.address.weight), dim=-1)
        w = keys.new_zeros(b, self.m, self.m)
        snapshots = []
        for t in range(packets):
            a, v = addresses[:, t], values[:, t]
            k = keys[a].mT
            h = self.address(a) + self.value(v)
            for ell in range(self.loops):
                h = self.block(h + self.read((w @ k).mT))
                e = (self.target(h).mT - w @ k) * self.gate(h).sigmoid().mT
                g = e @ k.mT
                budget = g.norm(dim=(-2, -1), keepdim=True)
                if self.arm == 'polar':
                    delta = match_norm(ns_polar(g, 5), budget)
                elif self.arm == 'ridge':
                    gram = k.mT @ k + .1 * torch.eye(k.shape[-1], device=k.device, dtype=k.dtype)
                    delta = capped(torch.linalg.solve(gram, e.mT).mT @ k.mT, budget)
                elif self.arm == 'delta':
                    delta = g
                else:
                    raise ValueError(self.arm)
                w = w + delta
                if trace:
                    snapshots.append(dict(packet=t, loop=ell, W=w.detach(), delta=delta.detach(), keys=k.detach()))
        logits = self.decode((w @ keys.mT).mT)
        return (logits, snapshots) if trace else logits


def batch(seed, n, packets, symbols=8):
    rng = torch.Generator().manual_seed(seed)
    a = torch.rand(n, packets, symbols, generator=rng).argsort(dim=-1)[..., :2]
    v = torch.randint(symbols, a.shape, generator=rng)
    y = torch.full((n, symbols), -100, dtype=torch.long)
    for t in range(packets):
        y.scatter_(1, a[:, t], v[:, t])
    return a, v, y


def test():
    a, v, y = batch(88, 4, 3)
    for i in range(len(a)):
        truth = {int(k): int(x) for k, x in zip(a[i].flatten(), v[i].flatten())}
        assert all(int(y[i,k]) == truth.get(k, -100) for k in range(8))
    for arm in ('delta', 'polar', 'ridge'):
        torch.manual_seed(19)
        model = Writer(arm, 2)
        z, tr = model(a, v, trace=True)
        assert z.shape == (4, 8, 8) and len(tr) == 6
        assert torch.equal(z, model(a, v))  # no persistent cross-episode state
        assert torch.allclose(tr[-1]['W'], sum(x['delta'] for x in tr))
        F.cross_entropy(z.flatten(0,1), y.flatten()).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    return 'PASS: overwrite oracle, trace, reset and all-arm gradient checks'


@torch.no_grad()
def evaluate(model, seed, packets, device):
    a, v, y = (x.to(device) for x in batch(seed, 256, packets))
    z = model(a, v)
    mask = y != -100
    return dict(loss=float(F.cross_entropy(z.flatten(0,1), y.flatten())),
                accuracy=float((z.argmax(-1)[mask] == y[mask]).float().mean()),
                episodes=len(a), scored_bindings=int(mask.sum()))


def run(steps, seed, device):
    rows = []
    for arm, loops in [('delta', 1), ('delta', 2), ('polar', 2), ('ridge', 2)]:
        torch.manual_seed(seed)
        model = Writer(arm, loops).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=.003)
        before = evaluate(model, 70001, 4, device)
        for t in range(steps):
            a, v, y = (x.to(device) for x in batch(100000 + t, 32, 4))
            opt.zero_grad(set_to_none=True)
            z = model(a, v)
            loss = F.cross_entropy(z.flatten(0,1), y.flatten())
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
        row = dict(arm=arm, loops=loops, params=sum(p.numel() for p in model.parameters()),
                   before=before, dev=evaluate(model, 70001, 4, device),
                   length_dev=evaluate(model, 70002, 8, device))
        rows.append(row)
        print(json.dumps(row))
    return dict(stage='development_only', confirmation_authorized=False,
                torch_version=torch.__version__, device=str(device), steps=steps,
                fit_seed=seed, batch_size=32, rows=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--steps', type=int, default=128)
    p.add_argument('--seed', type=int, default=19)
    p.add_argument('--device', default='cpu')
    p.add_argument('--out', type=Path, default=Path('learned_receipt.json'))
    p.add_argument('--test-only', action='store_true')
    a = p.parse_args()
    torch.set_num_threads(1)
    print(test())
    if not a.test_only:
        result = run(a.steps, a.seed, torch.device(a.device))
        a.out.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')


if __name__ == '__main__':
    main()

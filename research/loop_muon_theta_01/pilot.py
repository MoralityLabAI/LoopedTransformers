"""LMT-01: synthetic depth-gradient spectral and latent-oracle pilot."""
import json
import math
import sys

import torch
from torch import nn
from torch.nn import functional as F


torch.set_num_threads(1)
DT = torch.float64
DEPTH = 3
DIM = 16
NODES = 6
ROOTS = tuple(range(1200, 1212))
DOSE = 0.01


def nuclear(x):
    return torch.linalg.svdvals(x).sum().item()


def polar(x):
    u, _, v = torch.linalg.svd(x, full_matrices=False)
    return u @ v


def unit(x):
    return x / x.norm().clamp_min(1e-14)


def ns(x):
    x = unit(x)
    for _ in range(5):
        a = x @ x.T
        x = 3.4445 * x + (-4.7750 * a + 2.0315 * (a @ a)) @ x
    return x


def spectral_unit(x):
    return x / torch.linalg.matrix_norm(x, ord=2).clamp_min(1e-14)


def game(gs, geometry, steps=512):
    """Best primal and dual bounds on max_D min_l <g_l,D>."""
    n = len(gs)
    a = gs.reshape(n, -1)
    if geometry == 'spectral':
        response, dualnorm = polar, nuclear
    elif geometry == 'euclidean':
        response, dualnorm = unit, lambda x: x.norm().item()
    else:
        raise ValueError(geometry)
    bound = max(dualnorm(g) for g in gs)
    if bound == 0:
        return torch.zeros_like(gs[0]), 0., 0.
    eta = math.sqrt(2 * math.log(n) / steps) / bound
    logp = torch.zeros(n, dtype=gs.dtype)
    total = torch.zeros_like(gs[0])
    best, lower, upper = total.clone(), 0., float('inf')
    for t in range(1, steps + 1):
        p = logp.softmax(0)
        g = (p @ a).reshape_as(gs[0])
        d = response(g)
        upper = min(upper, dualnorm(g))
        total += d
        avg = total / t
        score = (a @ avg.flatten()).min().item()
        if score > lower:
            best, lower = avg.clone(), score
        logp -= eta * (a @ d.flatten())
    return best, lower, upper


class Loop(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(2 * NODES, DIM)
        self.qkv = nn.Linear(DIM, 3 * DIM, bias=False)
        self.out = nn.Linear(DIM, DIM, bias=False)
        self.up = nn.Linear(DIM, 2 * DIM)
        self.down = nn.Linear(2 * DIM, DIM, bias=False)
        self.head = nn.Linear(DIM, NODES)
        self.norm1 = nn.LayerNorm(DIM)
        self.norm2 = nn.LayerNorm(DIM)

    def forward(self, x):
        h = self.embed(x)
        logits = []
        for _ in range(DEPTH):
            q, k, v = self.qkv(self.norm1(h)).chunk(3, -1)
            h = h + self.out((q @ k.transpose(-1, -2) / math.sqrt(DIM)).softmax(-1) @ v)
            h = h + self.down(F.gelu(self.up(self.norm2(h))))
            logits.append(self.head(h[:, -1]))
        return logits


def batch(g, size):
    # Each row is a separately sampled random successor graph and starting node.
    nxt = torch.randint(NODES, (size, NODES), generator=g)
    pos = torch.arange(NODES).expand(size, -1)
    start = torch.randint(NODES, (size,), generator=g)
    graph = torch.cat((F.one_hot(pos, NODES), F.one_hot(nxt, NODES)), -1)
    query = torch.cat((F.one_hot(start, NODES), torch.zeros(size, NODES, dtype=torch.long)), -1)
    x = torch.cat((graph, query[:, None]), 1).to(DT)
    y, labels = start, []
    for _ in range(DEPTH):
        y = nxt.gather(1, y[:, None]).squeeze(1)
        labels.append(y)
    return x, labels


def losses(model, b):
    x, labels = b
    return torch.stack([F.cross_entropy(z, y) for z, y in zip(model(x), labels)])


def one_root(seed):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 100000)
    model = Loop().to(DT)
    w = model.out.weight
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    history = []
    for _ in range(64):
        opt.zero_grad()
        ls = losses(model, batch(gen, 32))
        ls.mean().backward()
        history.append(unit(w.grad.detach().clone()).flatten())
        opt.step()
    # Historical train-gradient PCA is a linear decoder stand-in, not Theta.
    q = torch.linalg.svd(torch.stack(history), full_matrices=False).Vh[:16].T.contiguous()
    random_q = torch.linalg.qr(torch.randn(DIM * DIM, 16, generator=gen, dtype=DT)).Q
    update_batch, eval_batch = batch(gen, 128), batch(gen, 256)
    ls = losses(model, update_batch)
    raw = torch.stack([torch.autograd.grad(l, w, retain_graph=True)[0] for l in ls]).detach()
    scale = torch.tensor([max(nuclear(x), 1e-14) for x in raw], dtype=DT)
    gs = raw / scale[:, None, None]
    mean = gs.mean(0)
    robust, lo, hi = game(gs, 'spectral')
    fro, flo, fhi = game(gs, 'euclidean')
    arms = {'mean_polar': polar(mean), 'raw_mean_polar': polar(raw.mean(0)),
            'raw_mean_ns': spectral_unit(ns(raw.mean(0))),
            'spectral_robust': robust, 'fro_mean': unit(mean), 'fro_robust': fro}
    bounds = {'spectral': [lo, hi], 'fro': [flo, fhi]}
    for name, basis in [('history16', q), ('random16', random_q)]:
        latent = gs.flatten(1) @ basis
        dz, l, u = game(latent, 'euclidean')
        arms[name + '_mean'] = (basis @ unit(latent.mean(0))).reshape_as(w)
        arms[name + '_robust'] = (basis @ dz).reshape_as(w)
        bounds[name] = [l, u]
    with torch.no_grad():
        saved = w.detach().clone()
        base = losses(model, eval_batch)
        base_update = losses(model, update_batch)
        records = {}
        for name, d in arms.items():
            w.copy_(saved - DOSE * d)
            predicted = (gs.flatten(1) @ d.flatten())
            update = (base_update - losses(model, update_batch)) / (DOSE * scale)
            actual = (base - losses(model, eval_batch)) / (DOSE * scale)
            records[name] = {'linear': predicted.tolist(), 'update': update.tolist(),
                             'eval': actual.tolist(), 'op_norm': torch.linalg.matrix_norm(d, ord=2).item(),
                             'fro_norm': d.norm().item()}
        w.copy_(saved)
    return {'seed': seed, 'bounds': bounds, 'nuclear_scales': scale.tolist(), 'arms': records}


def self_test():
    g = torch.tensor([[[1., 0.], [0., 0.]], [[-.75, 0.], [0., .25]]], dtype=DT)
    d, lo, hi = game(g, 'spectral', 4096)
    assert (g.flatten(1) @ polar(g.mean(0)).flatten()).min() < -.49
    assert lo <= 1/7 + 1e-12 and hi >= 1/7 - 1e-12 and hi-lo < .03, (lo, hi)
    assert torch.linalg.matrix_norm(d, ord=2) <= 1 + 1e-12
    opposite = torch.stack((g[0], -g[0]))
    _, lo, hi = game(opposite, 'spectral')
    assert abs(lo) < 1e-12 and abs(hi) < 1e-12
    # Known Euclidean value and zero tangent.
    _, lo, hi = game(torch.eye(2, dtype=DT), 'euclidean')
    assert abs(lo - 1/math.sqrt(2)) < 1e-12 and abs(hi-lo) < 1e-12
    _, lo, hi = game(torch.zeros(2, 3, dtype=DT), 'euclidean')
    assert lo == hi == 0
    print('4 oracle tests passed', file=sys.stderr)


if __name__ == '__main__':
    self_test()
    if '--test-only' not in sys.argv:
        rows = [one_root(seed) for seed in ROOTS]
        print(json.dumps({'study': 'LMT-01', 'torch': torch.__version__, 'dose': DOSE,
                          'roots': rows}, indent=2, allow_nan=False))

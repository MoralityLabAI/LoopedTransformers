"""Public development pilot: tied graph pointer chasing with local MALA."""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils import parameters_to_vector as pack, vector_to_parameters as unpack

N = 10
DEPTHS = [1, 2, 4, 8, 16]


class Pointer(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(N, 12)
        self.query = nn.Linear(12, 12)
        self.cell = nn.GRUCell(12, 12)
        self.head = nn.Linear(12, N)

    def forward(self, graph, start, depth):
        h = self.emb(start)
        values = self.emb(graph)
        rows = []
        for _ in range(depth):
            attn = (self.query(h) @ self.emb.weight.T / math.sqrt(12)).softmax(-1)
            h = self.cell(torch.bmm(attn[:, None, :], values).squeeze(1), h)
            rows.append(self.head(h))
        return torch.stack(rows, 1)


def make(rng, n, kind, seen, depth):
    graphs, starts = [], []
    while len(graphs) < n:
        if kind == 0:
            g = torch.randint(N, (N,), generator=rng)
        elif kind == 1:
            g = torch.randperm(N, generator=rng)
        elif kind == 2:
            order = torch.randperm(N, generator=rng)
            g = torch.empty(N, dtype=torch.long)
            g[order] = order.roll(-1)
        else:
            pool = torch.randperm(N, generator=rng)[:4]
            g = pool[torch.randint(4, (N,), generator=rng)]
        key = tuple(g.tolist())
        if key in seen:
            continue
        seen.add(key)
        graphs.append(g)
        starts.append(torch.randint(N, (), generator=rng))
    graph, start = torch.stack(graphs), torch.stack(starts)
    h = start
    ys = []
    for _ in range(depth):
        h = graph.gather(1, h[:, None]).squeeze(1)
        ys.append(h)
    return graph, start, torch.stack(ys, 1)


def losses(model, data):
    g, s, y = data
    logits = model(g, s, y.shape[1])
    return nn.functional.cross_entropy(logits.transpose(1, 2), y, reduction='none')


def read(model, data):
    g, s, y = data
    logits = model(g, s, y.shape[1])
    ce = nn.functional.cross_entropy(logits.transpose(1, 2), y, reduction='none')
    idx = [d - 1 for d in DEPTHS]
    return -ce[:, idx].mean(0), (logits.argmax(-1) == y)[:, idx].float()


def diagnose(samples):
    # Split-chain R-hat and approximate initial-positive-sequence ESS.
    m, n, k = samples.shape
    h = n // 2
    x = torch.cat([samples[:, :h], samples[:, -h:]], 0)
    w = x.var(1, unbiased=True).mean(0)
    b = h * x.mean(1).var(0, unbiased=True)
    v = (h - 1) / h * w + b / h
    valid = (w > 1e-20) & (v > 1e-20)
    rhat = torch.where(valid, (v / w.clamp_min(1e-30)).sqrt(), torch.inf)
    z = x - x.mean(1, keepdim=True)
    rho = [torch.ones(k, dtype=x.dtype)]
    for lag in range(1, h):
        ac = (z[:, :-lag] * z[:, lag:]).sum(1).mean(0) / h
        rho.append(1 - (w - ac) / v.clamp_min(1e-30))
    tau = torch.ones(k, dtype=x.dtype)
    active = valid.clone()
    prev = torch.full_like(tau, torch.inf)
    for lag in range(1, h - 1, 2):
        pair = torch.minimum(rho[lag] + rho[lag + 1], prev)
        active = active & (pair > 0)
        tau += torch.where(active, 2 * pair, 0)
        prev = pair
    ess = torch.where(valid, (m * 2 * h / tau.clamp_min(1)).clamp(max=m * 2 * h), 0)
    return {'split_rhat': [float(v) if torch.isfinite(v) else None for v in rhat],
            'ess_ips': ess.tolist()}


def mala(model, initial, train, dev, seed, eta, steps=120):
    beta, gamma = 32., 24.
    center = pack(initial.parameters()).detach().clone()
    params = list(model.parameters())

    def value_grad(q):
        unpack(q.clone(), params)
        model.zero_grad(set_to_none=True)
        ls = losses(model, train).reshape(4, -1).mean(1)
        loc = (pack(params) - center).square().sum()
        energy = beta * ls.mean() + gamma * loc / 2
        energy.backward()
        return energy.detach().double(), pack([p.grad for p in params]).detach().clone(), ls.detach()

    chains, acceptance = [], []
    for c in range(4):
        rng = torch.Generator().manual_seed(seed + c)
        q = center + .015 * torch.randn(center.shape, generator=rng)
        e, grad, ls = value_grad(q)
        accepted, rows = 0, []
        for t in range(steps):
            prop = q - eta * grad + math.sqrt(2 * eta) * torch.randn(q.shape, generator=rng)
            ep, gp, lp = value_grad(prop)
            loga = e - ep + ((prop-q+eta*grad).double().square().sum() - (q-prop+eta*gp).double().square().sum())/(4*eta)
            if math.log(max(float(torch.rand((), generator=rng)), 1e-30)) < min(0., float(loga)):
                q, e, grad, ls = prop, ep, gp, lp
                accepted += 1
            if t >= steps//2:
                unpack(q.clone(), params)
                with torch.no_grad():
                    obs, _ = read(model, dev)
                rows.append(torch.cat([obs, ls]).double())
        chains.append(torch.stack(rows))
        acceptance.append(accepted / steps)
    samples = torch.stack(chains)
    flat = samples.flatten(0, 1)
    z = flat - flat.mean(0)
    atlas = -beta * z[:, :5].T @ z[:, 5:] / len(flat)
    return {'eta': eta, 'beta': beta, 'gamma': gamma, 'steps': steps,
            'acceptance': acceptance, 'atlas': atlas.tolist(), 'diagnostics': diagnose(samples),
            'trace': samples.tolist()}, atlas


def run(seed, train_steps=100, mala_steps=120):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed+1)
    seen = set()
    model = Pointer()
    opt = torch.optim.Adam(model.parameters(), lr=.012)
    dev = make(rng, 64, 0, seen, 16)
    readout = make(rng, 128, 0, seen, 16)
    shards = [make(rng, 24, j, seen, 4) for j in range(4)]
    train = tuple(torch.cat(ds) for ds in zip(*shards))
    for t in range(train_steps):
        d = make(rng, 32, t % 4, seen, 4)
        opt.zero_grad(set_to_none=True)
        losses(model, d).mean().backward()
        opt.step()
    initial = copy.deepcopy(model)
    with torch.no_grad():
        base_obs, base_acc = read(model, readout)
    posterior, a = mala(model, initial, train, dev, seed+100, .0008, mala_steps)
    smaller, b = mala(model, initial, train, dev, seed+200, .0004, mala_steps)
    g = a[3] - a[3].mean()
    g2 = b[3] - b[3].mean()
    direction = .10 * g / g.norm().clamp_min(1e-20)
    cosine = float((g@g2)/(g.norm()*g2.norm()).clamp_min(1e-20))
    sham_rng = torch.Generator().manual_seed(seed+300)
    sham = torch.randn(4, generator=sham_rng, dtype=torch.double)
    sham -= sham.mean()
    sham *= .10 / sham.norm()
    # Direct derivative of one SGD step at the initial checkpoint, evaluated on dev.
    grad_model = copy.deepcopy(initial)
    params = list(grad_model.parameters())
    obs, _ = read(grad_model, dev)
    target_grad = pack(torch.autograd.grad(obs[3], params)).detach().double()
    grad_scores = torch.stack([-target_grad @ pack(torch.autograd.grad(losses(grad_model, d).mean(), params)).detach().double() for d in shards])
    grad_centered = grad_scores - grad_scores.mean()
    grad_direction = .10 * grad_centered / grad_centered.norm().clamp_min(1e-20)
    results = {}
    for name, shift in [('static', torch.zeros(4, dtype=torch.double)), ('selected', direction), ('opposite', -direction), ('sham', sham), ('sgd_gradient', grad_direction)]:
        m = copy.deepcopy(initial)
        optimizer = torch.optim.SGD(m.parameters(), lr=.04)
        weights = .25 + shift
        assert abs(float(weights.sum())-1) < 1e-10 and weights.min() >= 0
        for _ in range(30):
            optimizer.zero_grad(set_to_none=True)
            (weights * losses(m, train).reshape(4, -1).mean(1)).sum().backward()
            optimizer.step()
        with torch.no_grad():
            obs, acc = read(m, readout)
        results[name] = {'weights': weights.tolist(), 'accuracy': acc.mean(0).tolist(),
                         'negative_logloss': obs.tolist(), 'root_correct': acc.int().tolist()}
    ds = [posterior['diagnostics'], smaller['diagnostics']]
    qualified = all(all(v is not None and v <= 1.05 for v in d['split_rhat']) and min(d['ess_ips']) >= 100 for d in ds) and cosine >= .9
    return {'seed': seed, 'train_steps': train_steps, 'sgd_one_step_scores': grad_scores.tolist(), 'parameters': sum(p.numel() for p in initial.parameters()), 'graph_count': len(seen),
            'depths': DEPTHS, 'shards': ['random_mapping','permutation','single_cycle','sink_pool'],
            'baseline': {'accuracy': base_acc.mean(0).tolist(), 'negative_logloss': base_obs.tolist(), 'root_correct':base_acc.int().tolist()},
            'posterior': [posterior, smaller], 'target_direction_cosine': cosine,
            'diagnostic_screen_pass': qualified, 'sgd_continuation':results,
            'unit': 'one trained checkpoint for mixture effects; one disjoint graph for within-checkpoint readout',
            'evidence': 'PILOT_ONLY; public synthetic development, no promotion or LLC estimate',
            'minimum_effect': .05, 'sealed_readout': False, 'sham_floor': 'not calibrated'}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seeds', nargs='+', type=int, default=[51])
    p.add_argument('--train-steps', type=int, default=100)
    p.add_argument('--mala-steps', type=int, default=120)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if not 1 <= args.train_steps <= 1000 or not 20 <= args.mala_steps <= 2000 or args.mala_steps % 4:
        p.error("train-steps 1..1000; mala-steps 20..2000 and divisible by 4")
    start = time.monotonic()
    rows = []
    for seed in args.seeds:
        row = run(seed, args.train_steps, args.mala_steps)
        rows.append(row)
        print(json.dumps({'seed':seed,'baseline':row['baseline']['accuracy'], 'accuracy': {k:v['accuracy'] for k,v in row['sgd_continuation'].items()},'cosine':row['target_direction_cosine'],'screen':row['diagnostic_screen_pass']},allow_nan=False),flush=True)
    with args.out.open('x') as f:
        json.dump({'runs': rows, 'elapsed_seconds': time.monotonic()-start}, f, allow_nan=False)

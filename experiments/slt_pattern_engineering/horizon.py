"""SLT-03 finite-horizon curriculum control, public development only."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch
from torch.func import functional_call

from pointer import N, Pointer, losses, make

ARMS = ('static', 'one_ce', 'horizon_ce', 'one_pair', 'horizon_pair', 'sham', 'verified_search')
CANDIDATES = ARMS[:-1] + ('opposite_pair',)


def walk(g, s, depth=8):
    path = [s]
    for _ in range(depth):
        path.append(g[path[-1]])
    return path


def pairs(rng, prng, n, seen):
    rows = []
    while len(rows) < n:
        g, s, _ = make(rng, 1, 0, seen, 8)
        g, s = g[0].tolist(), int(s[0])
        path = walk(g, s)
        changed, shams = [], []
        for u in range(N):
            for v in range(N):
                if v == g[u]:
                    continue
                edit = g.copy()
                edit[u] = v
                if tuple(edit) in seen:
                    continue
                target = walk(edit, s)[-1]
                if u in path[:-1] and target != path[-1]:
                    changed.append((edit, u, v, target))
                elif u not in path[:-1] and target == path[-1]:
                    shams.append((edit, u, v, target))
        if not changed or not shams:
            continue
        c, u, v, y = prng.choice(changed)
        h, a, b, z = prng.choice(shams)
        assert c != h and y != path[-1] and z == path[-1]
        seen.update((tuple(c), tuple(h)))
        rows.append(dict(graph=g, start=s, target=path[-1], changed=c, changed_target=y,
                         changed_edge=[u, v], sham=h, sham_edge=[a, b]))
    return rows


def tensorize(rows):
    return (torch.tensor([r[k] for k in ('graph', 'changed', 'sham') for r in rows]),
            torch.tensor([r['start'] for r in rows]).repeat(3),
            torch.tensor([r[k] for k in ('target', 'changed_target', 'target') for r in rows]))


def observe(model, p, data):
    g, s, y = data
    logits = functional_call(model, p, (g, s, 8))[:, -1]
    correct = logits.gather(1, y[:, None]).squeeze(1)
    rivals = logits.masked_fill(torch.nn.functional.one_hot(y, N).bool(), -torch.inf)
    margins = (correct - rivals.logsumexp(1)).reshape(3, -1)
    pair = -.25 * torch.logsumexp(-margins[:2] / .25, dim=0).mean()
    ce = -torch.nn.functional.softplus(-margins[0]).mean()
    pred = logits.argmax(1).reshape(3, -1)
    hits = pred == y.reshape(3, -1)
    return dict(ce=ce, pair=pair, accuracy=hits[0].double().mean(),
                paired=(hits[0] & hits[1]).double().mean(),
                sham_correct=(hits[0] & hits[2]).double().mean(),
                sham_stability=(pred[0] == pred[2]).double().mean(), pred=pred)


def update(model, p, shards, w, lr, diff):
    g, s, y = (torch.cat(xs) for xs in zip(*shards))
    logits = functional_call(model, p, (g, s, y.shape[1]))
    ls = torch.nn.functional.cross_entropy(logits.transpose(1, 2), y, reduction='none').reshape(4, -1).mean(1)
    grad = torch.autograd.grad(w @ ls, tuple(p.values()), create_graph=diff)
    q = {k: v - lr * d for (k, v), d in zip(p.items(), grad)}
    return q if diff else {k: v.detach().requires_grad_() for k, v in q.items()}


def rollout(model, p, batches, w, lr, diff):
    states = []
    for j, shards in enumerate(batches):
        p = update(model, p, shards, w if j == 0 else torch.full_like(w, .25), lr, diff)
        states.append(p)
    return states


def responses(model, p, batches, data, lr):
    w = torch.full((4,), .25, dtype=torch.double, requires_grad=True)
    states = rollout(model, p, batches, w, lr, True)
    result = {}
    for label, state in [('one', states[0]), ('horizon', states[-1])]:
        obs = observe(model, state, data)
        for key in ('ce', 'pair'):
            result[label+'_'+key] = torch.autograd.grad(obs[key], w, retain_graph=True)[0].detach()
    return result


def tangent(v, dose):
    z = v - v.mean()
    return dose*z/z.norm() if z.norm() > 1e-14 else torch.zeros_like(z)


def serial(obs):
    return {k: v.tolist() for k, v in obs.items() if k != 'pred'}


def run(seed, blocks=12, horizon=4):
    start, lr, dose = 55, .5, .2
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed+1)
    prng = random.Random(seed+400)
    seen = set()
    dev_rows = pairs(rng, prng, 48, seen)
    read_rows = pairs(rng, prng, 128, seen)
    dev, readout = tensorize(dev_rows), tensorize(read_rows)
    model = Pointer()
    opt = torch.optim.Adam(model.parameters(), lr=.012)
    for t in range(start):
        d = make(rng, 32, t % 4, seen, 4)
        opt.zero_grad(set_to_none=True)
        losses(model, d).mean().backward()
        opt.step()
    model = model.double()
    initial = {k: v.detach().clone().requires_grad_() for k, v in model.named_parameters()}
    params = {a: {k: v.detach().clone().requires_grad_() for k, v in initial.items()} for a in ARMS}
    batches = [[[make(rng, 8, j, seen, 4) for j in range(4)] for _ in range(horizon)] for _ in range(blocks)]
    srng = torch.Generator().manual_seed(seed+900)
    uniform = torch.full((4,), .25, dtype=torch.double)
    history = {a: [] for a in ARMS}
    fd_max = 0.
    for t, block in enumerate(batches):
        sham = tangent(torch.randn(4, dtype=torch.double, generator=srng), dose)
        for a, p in params.items():
            r = responses(model, p, block, dev, lr)
            shifts = {k: tangent(v, dose) for k, v in r.items()}
            shifts.update(static=torch.zeros_like(sham), sham=sham, opposite_pair=-shifts['horizon_pair'])
            if t == 0 and a == 'static':
                eps = 1e-6
                for j in range(3):
                    v = torch.eye(4, dtype=torch.double)[j] - torch.eye(4, dtype=torch.double)[3]
                    plus = rollout(model, p, block, uniform+eps*v, lr, False)
                    minus = rollout(model, p, block, uniform-eps*v, lr, False)
                    with torch.no_grad():
                        for label, i in [('one', 0), ('horizon', -1)]:
                            op, om = observe(model, plus[i], dev), observe(model, minus[i], dev)
                            for key in ('ce', 'pair'):
                                fd_max = max(fd_max, abs(float((op[key]-om[key])/(2*eps)-r[label+'_'+key]@v)))
            trials, scores = {}, {}
            for name in CANDIDATES:
                w = uniform+shifts[name]
                assert w.min() >= 0 and abs(float(w.sum())-1) < 1e-12
                trials[name] = rollout(model, p, block, w, lr, False)[-1]
                with torch.no_grad():
                    scores[name] = serial(observe(model, trials[name], dev))
            choice = max(CANDIDATES, key=lambda k: (scores[k]['paired'], scores[k]['pair'])) if a == 'verified_search' else a
            params[a] = trials[choice]
            history[a].append(dict(block=t, choice=choice, first_step_weights=(uniform+shifts[choice]).tolist(),
                                   responses={k: v.tolist() for k, v in r.items()}, candidate_dev=scores))
    assert fd_max < 1e-6, fd_max
    with torch.no_grad():
        base = serial(observe(model, initial, readout))
        out = {}
        for a, p in params.items():
            obs = observe(model, p, readout)
            out[a] = dict(serial(obs), pred=obs['pred'].tolist(), history=history[a])
    return dict(seed=seed, initial_updates=start, blocks=blocks, horizon=horizon, lr=lr, dose=dose,
                max_tangent_fd_error=fd_max, dev_pairs=dev_rows, readout_pairs=read_rows, baseline=base,
                arms=out, graph_count=len(seen), training_graphs_per_adopted_path=32*(start+blocks*horizon),
                candidate_rollouts_per_arm=blocks*len(CANDIDATES), unit='training seed; graph variants nested',
                evidence='PUBLIC_DEVELOPMENT_ONLY; no confirmation or promotion',
                scope='known fresh batches; first weight changed, remaining H-1 uniform; equal nominal candidate work')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seeds', type=int, nargs='+', default=[81, 82, 83, 84])
    p.add_argument('--blocks', type=int, default=12)
    p.add_argument('--horizon', type=int, default=4)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if not 1 <= a.blocks <= 20 or not 2 <= a.horizon <= 8 or not 1 <= len(set(a.seeds)) == len(a.seeds) <= 8:
        p.error('blocks 1..20, horizon 2..8, 1..8 distinct public seeds')
    if a.out.exists():
        p.error('output already exists')
    t = time.monotonic()
    rows = []
    for seed in a.seeds:
        r = run(seed, blocks=a.blocks, horizon=a.horizon)
        rows.append(r)
        print(json.dumps(dict(seed=seed, base=r['baseline']['paired'], fd=r['max_tangent_fd_error'],
                              arms={k: {x:v[x] for x in ('accuracy','paired','ce','pair')} for k,v in r['arms'].items()})), flush=True)
    with a.out.open('x') as f:
        json.dump(dict(runs=rows, elapsed_seconds=time.monotonic()-t,
                       source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), f, allow_nan=False)

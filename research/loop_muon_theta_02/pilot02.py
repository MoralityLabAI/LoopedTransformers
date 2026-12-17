"""LMT-02: fresh-root gradient noise and transferable tangent development pilot."""
import json
import argparse
import multiprocessing as mp
from functools import partial
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'loop_muon_theta_01'))
if (Path(__file__).resolve().parent / 'baseline').exists():
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'baseline'))
from pilot import DT, DIM, DOSE, Loop, batch, game, losses, nuclear, polar, unit

ROOTS = tuple(range(2200, 2224))
PRIOR = tuple(range(1200, 1212))
BUDGETS = (1, 4, 16)
K = 16
STEPS = 256
ALPHA = .2


def warm(seed):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 100000)
    model = Loop().to(DT)
    w = model.out.weight
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    history = []
    for _ in range(64):
        opt.zero_grad()
        losses(model, batch(gen, 32)).mean().backward()
        history.append(unit(w.grad.detach().clone()))
        opt.step()
    return model, torch.stack(history)


def frame(w):
    u, _, vh = torch.linalg.svd(w.detach(), full_matrices=False)
    sign = u[u.abs().argmax(dim=0), torch.arange(DIM)].sign()
    return u * sign, vh * sign[:, None]


def to_frame(x, u, vh):
    return u.T @ x @ vh.T


def from_frame(x, u, vh):
    return u @ x @ vh


def basis(x):
    return torch.linalg.svd(x.reshape(-1, DIM * DIM), full_matrices=False).Vh[:K].T.contiguous()


def priors():
    raw, aligned = [], []
    for seed in PRIOR:
        model, hist = warm(seed)
        u, vh = frame(model.out.weight)
        raw.append(hist)
        aligned.append(to_frame(hist, u, vh))
    return basis(torch.cat(raw)), basis(torch.cat(aligned))


def grad(model, b):
    ls = losses(model, b)
    return torch.stack([torch.autograd.grad(l, model.out.weight, retain_graph=True)[0]
                        for l in ls]).detach()


def normed(g):
    s = torch.tensor([max(nuclear(x), 1e-14) for x in g], dtype=DT)
    return g / s[:, None, None], s


def ema_weights(n):
    v = (1 - ALPHA) ** torch.arange(n - 1, -1, -1, dtype=DT)
    return v / v.sum()


def eval_arm(model, saved, b, base, reference, refscale, direction, estimated):
    with torch.no_grad():
        w = model.out.weight
        w.copy_(saved - DOSE * direction)
        after = losses(model, b)
        w.copy_(saved)
    dot = lambda a: (a.flatten(1) @ direction.flatten()).tolist()
    return {'estimated_linear': dot(estimated), 'eval_linear': dot(reference),
            'eval_actual': ((base - after) / (DOSE * refscale)).tolist(),
            'eval_loss_after': after.tolist(),
            'op': torch.linalg.matrix_norm(direction, ord=2).item(),
            'fro': direction.norm().item()}


def one_root(seed, prior):
    model, hist = warm(seed)
    saved = model.out.weight.detach().clone()
    gens = [torch.Generator().manual_seed(seed + offset) for offset in (200000, 300000, 400000, 500000)]
    estimates = [torch.stack([grad(model, batch(g, 128)) for _ in range(16)]) for g in gens[:2]]
    # This stream is evaluation only. Reference scales are common to all arms.
    b = batch(gens[2], 2048)
    refraw = grad(model, b)
    ref, scale = normed(refraw)
    with torch.no_grad():
        base = losses(model, b)
    record = {'seed': seed, 'eval_base': base.tolist(), 'eval_scale': scale.tolist(), 'spectral': {}, 'latent': {}}
    for stream, blocks in zip(('a', 'b'), estimates):
        group = {}
        entries = [(str(n * 128), blocks[:n].mean(0)) for n in BUDGETS]
        entries.append(('ema2048', (ema_weights(16)[:, None, None, None] * blocks).sum(0)))
        for name, raw in entries:
            gs, s = normed(raw)
            mean = polar(gs.mean(0))
            robust, lo, hi = game(gs, 'spectral', STEPS)
            arms = {'mean': mean, 'robust': robust, 'half': (mean + robust) / 2}
            group[name] = {'scale': s.tolist(), 'gap': hi - lo, 'lower': lo, 'upper': hi,
                           'raw_relative_error': [nuclear(x) / y.item() for x, y in zip(raw-refraw, scale)],
                           'normalized_error': [nuclear(x) for x in gs-ref],
                           'arms': {k: eval_arm(model, saved, b, base, ref, scale, d, gs) for k, d in arms.items()}}
        record['spectral'][stream] = group
    gs, _ = normed(estimates[0].mean(0))
    u, vh = frame(saved)
    aligned = from_frame(prior[1].T.reshape(K, DIM, DIM), u, vh).reshape(K, -1).T.contiguous()
    diagonal = from_frame(torch.diag_embed(torch.eye(DIM, dtype=DT)), u, vh).reshape(K, -1).T.contiguous()
    rand = torch.linalg.qr(torch.randn(DIM*DIM, K, generator=gens[3], dtype=DT)).Q
    bases = {'local': basis(hist), 'raw': prior[0], 'aligned': aligned, 'diagonal': diagonal, 'random': rand}
    d, lo, hi = game(gs, 'euclidean', STEPS)
    record['latent']['full'] = {'lower': lo, 'upper': hi, **eval_arm(model, saved, b, base, ref, scale, d, gs)}
    for name, q in bases.items():
        assert (q.T @ q - torch.eye(K, dtype=DT)).norm() < 1e-10
        z, lo, hi = game(gs.flatten(1) @ q, 'euclidean', STEPS)
        d = (q @ z).reshape_as(saved)
        record['latent'][name] = {'lower': lo, 'upper': hi, **eval_arm(model, saved, b, base, ref, scale, d, gs)}
    return record


def self_test():
    w = torch.arange(1., DIM*DIM+1, dtype=DT).reshape(DIM, DIM)
    u, vh = frame(w)
    assert (from_frame(to_frame(w, u, vh), u, vh) - w).norm() < 1e-10
    a = torch.randn(4, DIM, DIM, dtype=DT, generator=torch.Generator().manual_seed(1))
    assert (from_frame(to_frame(a, u, vh), u, vh) - a).norm() < 1e-10
    assert abs(ema_weights(16).sum().item() - 1) < 1e-12
    assert ema_weights(16)[-1] > ema_weights(16)[0]
    # Independent reference normalization must not alter candidate update construction.
    gs, s = normed(a[:3]); assert min(s) > 0
    assert max(abs(nuclear(g) - 1) for g in gs) < 1e-12
    d, _, _ = game(gs, 'spectral', STEPS)
    assert torch.linalg.matrix_norm(d, ord=2) <= 1 + 1e-12
    assert set(ROOTS).isdisjoint(PRIOR)
    print('LMT-02 checks passed', file=sys.stderr)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--test-only', action='store_true')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--fragments', type=Path, default=None)
    args = parser.parse_args()
    self_test()
    if not args.test_only:
        p = priors()
        run = partial(one_root, prior=p)
        rows = {}
        pending = ROOTS
        if args.fragments:
            args.fragments.mkdir(parents=True, exist_ok=True)
            # Fragments are write-once; never overwrite a completed root.
            for seed in ROOTS:
                f = args.fragments / f'{seed}.json'
                if f.exists():
                    row = json.loads(f.read_text())
                    assert row['seed'] == seed
                    rows[seed] = row
            pending = tuple(seed for seed in ROOTS if seed not in rows)
        def retain(row):
            seed = row['seed']
            assert seed not in rows
            if args.fragments:
                with (args.fragments / f'{seed}.json').open('x') as f:
                    json.dump(row, f, allow_nan=False)
            rows[seed] = row
            print(seed, file=sys.stderr, flush=True)
        if args.workers == 1:
            for row in map(run, pending):
                retain(row)
        else:
            with mp.get_context('spawn').Pool(args.workers) as pool:
                for row in pool.imap_unordered(run, pending):
                    retain(row)
        print(json.dumps({'study':'LMT-02','torch':torch.__version__, 'dose':DOSE,
                          'ema_ess':1/ema_weights(16).square().sum().item(),
                          'prior_roots':PRIOR, 'roots':[rows[seed] for seed in ROOTS]}, indent=2, allow_nan=False))

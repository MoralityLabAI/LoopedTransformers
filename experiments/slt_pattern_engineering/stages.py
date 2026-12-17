"""Dense checkpoints and edge counterfactuals for public pointer development."""
import argparse
import json
import time
from pathlib import Path

import torch

from pointer import DEPTHS, N, Pointer, losses, make, read


def walk(graph, start, depth):
    trail = [start]
    for _ in range(depth):
        trail.append(graph[trail[-1]])
    return trail


def counterfactuals(data, depth=8):
    graphs, starts, _ = data
    records = []
    for i, (g, s) in enumerate(zip(graphs.tolist(), starts.tolist())):
        old = walk(g, s, depth)
        active = set(old[:-1])
        off = sorted(set(range(N)) - active)
        if not off:
            continue
        candidate = None
        for u in sorted(active):
            for v in range(N):
                if v == g[u]:
                    continue
                changed = g.copy()
                changed[u] = v
                target = walk(changed, s, depth)[-1]
                if target != old[-1]:
                    candidate = (u, v, changed, target)
                    break
            if candidate:
                break
        if candidate is None:
            continue
        u, v, changed, target = candidate
        sham = g.copy()
        j = off[0]
        sham[j] = (sham[j] + 1) % N
        assert walk(sham, s, depth)[-1] == old[-1]
        assert sum(a != b for a, b in zip(g, changed)) == 1
        assert sum(a != b for a, b in zip(g, sham)) == 1
        records.append({'root': i, 'graph': g, 'start': s, 'original': old[-1],
                        'edge': [u, v], 'changed_graph': changed, 'changed': target,
                        'sham_graph': sham, 'sham_edge': [j, sham[j]]})
    return records


@torch.no_grad()
def endpoint(model, records, depth=8):
    starts = torch.tensor([r['start'] for r in records])
    preds = [model(torch.tensor([r[k] for r in records]), starts, depth)[:, -1].argmax(-1)
             for k in ['graph', 'changed_graph', 'sham_graph']]
    original = torch.tensor([r['original'] for r in records])
    changed = torch.tensor([r['changed'] for r in records])
    base = preds[0] == original
    target = preds[1] == changed
    sham = preds[2] == original
    return {'original': float(base.float().mean()), 'changed': float(target.float().mean()),
            'paired_correct': float((base & target).float().mean()),
            'sham_correct': float((base & sham).float().mean()),
            'sham_stability': float((preds[0] == preds[2]).float().mean()),
            'root_predictions': torch.stack(preds, 1).tolist()}


def run(seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed+1)
    seen = set()
    model = Pointer()
    opt = torch.optim.Adam(model.parameters(), lr=.012)
    dev = make(rng, 64, 0, seen, 16)
    readout = make(rng, 128, 0, seen, 16)
    _ = [make(rng, 24, j, seen, 4) for j in range(4)]
    records = counterfactuals(readout)
    # Reserve manipulated graphs too; they must not appear in subsequent training.
    for r in records:
        seen.update(tuple(r[k]) for k in ['changed_graph', 'sham_graph'])
    rows = []
    for step in range(101):
        if step % 5 == 0:
            with torch.no_grad():
                _, accuracy = read(model, readout)
                _, dev_accuracy = read(model, dev)
                rows.append({'step': step, 'accuracy': accuracy.mean(0).tolist(),
                             'dev_accuracy': dev_accuracy.mean(0).tolist(),
                             'root_correct': accuracy.int().tolist(), 'edge': endpoint(model, records)})
        if step == 100:
            break
        batch = make(rng, 32, step % 4, seen, 4)
        opt.zero_grad(set_to_none=True)
        losses(model, batch).mean().backward()
        opt.step()
    return {'seed':seed, 'depths':DEPTHS, 'unit':'trained checkpoint seed; graph root within seed',
            'records': records, 'checkpoints':rows, 'evidence':'PUBLIC_DEVELOPMENT_ONLY',
            'selection':'all stages inspected; no sealed readout or prospective causal claim'}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seeds', type=int, nargs='+', default=[61, 62, 63])
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    start = time.monotonic()
    runs = [run(seed) for seed in args.seeds]
    with args.out.open('x') as f:
        json.dump({'runs':runs,'elapsed_seconds':time.monotonic()-start},f,allow_nan=False)

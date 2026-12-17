"""Audit SLT-03 receipts and compute descriptive tangent-space diagnostics."""
import argparse
import json
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path

import numpy as np


def walk(g, s):
    for _ in range(8):
        s = g[s]
    return s


def convex_reversal():
    # Initial losses ||theta-a||^2/2 and ||theta+a||^2/2; eta=1, theta0=0.
    # Mixture weights (1/2+z,1/2-z), a=(1,-9/10); next loss 9*x^2/20.
    a = (Q(1), Q(-9, 10))
    immediate = 2 * sum(a)
    future = 2 * (a[0] / 10 + a[1])
    assert immediate == Q(1, 5) and future == Q(-8, 5)
    return {'immediate_derivative': str(immediate), 'future_derivative': str(future)}


def analyze(receipt):
    runs = receipt['runs']
    summary = {'training_units': len(runs), 'readout_pairs': sum(len(r['readout_pairs']) for r in runs),
               'max_fd_error': max(r['max_tangent_fd_error'] for r in runs), 'arms': {}}
    for r in runs:
        seen = set()
        for row in r['dev_pairs'] + r['readout_pairs']:
            g, c, h, s = (row[k] for k in ('graph', 'changed', 'sham', 'start'))
            assert walk(g, s) == walk(h, s) == row['target']
            assert walk(c, s) == row['changed_target'] != row['target']
            for edit in (c, h):
                assert sum(x != y for x, y in zip(g, edit)) == 1
            for graph in (g, c, h):
                assert tuple(graph) not in seen
                seen.add(tuple(graph))
        for a in r['arms'].values():
            pred = np.asarray(a['pred'])
            labels = np.asarray([[row[k] for row in r['readout_pairs']] for k in ('target','changed_target','target')])
            hits = pred == labels
            assert a['accuracy'] == float(hits[0].mean())
            assert a['paired'] == float((hits[0] & hits[1]).mean())
            assert a['sham_correct'] == float((hits[0] & hits[2]).mean())
            assert a['sham_stability'] == float((pred[0] == pred[2]).mean())
    for a in runs[0]['arms']:
        summary['arms'][a] = {k: float(np.mean([r['arms'][a][k] for r in runs]))
                              for k in ('accuracy', 'paired', 'ce', 'pair', 'sham_correct', 'sham_stability')}
        summary['arms'][a]['paired_delta_by_seed'] = [r['arms'][a]['paired']-r['arms']['static']['paired'] for r in runs]
    hist = [h for r in runs for h in r['arms']['static']['history']]
    geometry = []
    for h in hist:
        m = np.array([h['responses'][k] for k in ('one_ce','one_pair','horizon_ce','horizon_pair')])
        m -= m.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(m, axis=1)
        if np.any(norms < 1e-14):
            continue
        m /= norms[:, None]
        _, s, v = np.linalg.svd(m[:2], full_matrices=False)
        basis = v[s > 1e-6]
        missing = np.linalg.norm(m[3] - basis.T @ basis @ m[3])
        singular = np.linalg.svd(m, compute_uv=False)
        geometry.append(dict(missing=float(missing), rank=int(sum(singular > 1e-6)),
                             sigma3=float(singular[2]), cosine_ce=float(m[0]@m[2]), cosine_pair=float(m[1]@m[3])))
    summary['geometry'] = dict(n_checkpoints=len(geometry), rank_counts=dict(Counter(g['rank'] for g in geometry)),
                               mean_missing=float(np.mean([g['missing'] for g in geometry])),
                               max_missing=max(g['missing'] for g in geometry),
                               median_sigma3=float(np.median([g['sigma3'] for g in geometry])),
                               negative_cosine_ce=sum(g['cosine_ce'] < 0 for g in geometry),
                               negative_cosine_pair=sum(g['cosine_pair'] < 0 for g in geometry))
    summary['development_comparison'] = {key: dict(horizon_beats_one=sum(h['candidate_dev']['horizon_'+key][key] > h['candidate_dev']['one_'+key][key] for h in hist), n=len(hist)) for key in ('ce','pair')}
    summary['evidence'] = 'PUBLIC_DEVELOPMENT_ONLY; checkpoints nested in training seeds; normalized row geometry not a noise-qualified rank'
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('receipts', type=Path, nargs='+')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    result = {'convex_reversal': convex_reversal(), 'runs': {p.name: analyze(json.loads(p.read_text())) for p in a.receipts}}
    with a.out.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)

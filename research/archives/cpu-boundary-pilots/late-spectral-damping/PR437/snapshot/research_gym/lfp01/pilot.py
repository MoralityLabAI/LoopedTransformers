"""LFP-01: development-only, affine recurrent mode intervention (NumPy, CPU)."""
import argparse
import json
from pathlib import Path
import numpy as np

DEPTHS = (1, 2, 3, 4, 6, 8, 16, 32)
EIG = np.array([-1.24, .72, .61, .55, .48, .39, .30, .20])


def fixture(nonnormal):
    rng = np.random.default_rng(90210)
    q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    v = np.eye(8)
    if nonnormal:
        v[0, 1], v[1, 2] = 2.5, 1.8
    v = q @ v
    return v @ np.diag(EIG) @ np.linalg.inv(v), v


def roots(v, seed, n):
    rng = np.random.default_rng(seed)
    target = rng.normal(size=(n, 8))
    label = rng.choice([-1, 1], n)
    target[:, 0] = label * rng.uniform(.30, .65, n)
    err = rng.normal(size=(n, 8))
    err[:, 0] = -label * rng.uniform(.7, 1.4, n)
    return target @ v.T, (target + err) @ v.T, label


def rollout(w, q, h, mode=None, ridge=None, depth=32):
    states = [h.copy()]
    for r in range(depth):
        f = q + (h - q) @ w.T
        if ridge is not None:
            f = f + h @ ridge.T
        if mode is not None and r >= 3:
            f = f + (f - h) @ mode.T
        h = f
        states.append(h.copy())
    return np.stack(states)


def fit(w, v):
    q, h, _ = roots(v, 21001, 128)
    s = rollout(w, q, h, depth=4)
    a = np.concatenate([s[1]-s[0], s[2]-s[1], s[3]-s[2]])
    b = np.concatenate([s[2]-s[1], s[3]-s[2], s[4]-s[3]])
    est = np.linalg.lstsq(a, b, rcond=1e-10)[0].T
    eig, basis = np.linalg.eig(est)
    i = np.argmin(eig.real)
    if abs(eig[i].imag) > 1e-8 or eig[i].real >= -1:
        raise ValueError('no real unstable negative mode')
    p = np.outer(basis[:, i], np.linalg.inv(basis)[i]).real
    lam = eig[i].real
    alpha = (1 - .2) / (1 - lam)
    mode = (alpha - 1) * p
    rng = np.random.default_rng(21002)
    u, _ = np.linalg.qr(rng.normal(size=w.shape))
    sham = u @ mode @ u.T
    residual = s[4] - s[3]
    dose = np.linalg.norm(residual @ mode.T)
    sham_dose = np.linalg.norm(residual @ sham.T)
    if sham_dose < 1e-12:
        raise ValueError('degenerate sham')
    x = s[3]
    keep = np.concatenate(s[:3])
    g = x.T @ x / len(x)
    ridge = np.linalg.solve(g + 4 * keep.T @ keep / len(keep) + max(.06*np.trace(g)/len(g), 1e-4)*np.eye(len(g)), x.T @ (s[3]-s[4]) / len(x)).T
    ridge *= min(1., .25 * np.linalg.norm(w) / max(np.linalg.norm(ridge), 1e-12))
    return est, lam, {'base': (None, None), 'soft_ridge': (None, ridge), 'late_scalar': ((alpha-1)*np.eye(len(w)), None), 'late_spectral': (mode, None), 'late_sham_norm': (sham, None), 'late_sham_dose': (sham*dose/sham_dose, None)}, p, residual


def campaign(nonnormal=False):
    w, v = fixture(nonnormal)
    est, lam, arms, p, residual = fit(w, v)
    q, h, labels = roots(v, 31001, 256)
    readout = np.linalg.inv(v)[0]
    base = rollout(w, q, h)
    result = {'fixture': 'nonnormal' if nonnormal else 'normal', 'calibration_roots': 128, 'development_roots': 256, 'fit_relative_error': float(np.linalg.norm(est-w)/np.linalg.norm(w)), 'estimated_eigenvalue': float(lam), 'projector_idempotence_error': float(np.linalg.norm(p@p-p)), 'arms': {}}
    for name, (mode, ridge) in arms.items():
        s = rollout(w, q, h, mode, ridge)
        effective = w + ridge if ridge is not None else w if mode is None else w + mode @ (w - np.eye(len(w)))
        early = np.linalg.norm(s[1:4]-base[1:4])/np.linalg.norm(base[1:4])
        out = {'late_rho': float(max(abs(np.linalg.eigvals(effective)))), 'early_relative_drift': float(early), 'mode_frobenius': float(np.linalg.norm(mode)) if mode is not None else None, 'calibration_displacement_rms': float(np.linalg.norm(residual @ mode.T)/np.sqrt(len(residual))) if mode is not None else None, 'depths': {}}
        for r in DEPTHS:
            correct = (s[r] @ readout)*labels > 0
            error = np.linalg.norm(s[r]-q, axis=1)
            out['depths'][str(r)] = {'correct': int(correct.sum()), 'mean_state_error': float(error.mean()), 'max_state_error': float(error.max()), 'paired_correct': ''.join(map(str, correct.astype(int)))}
        result['arms'][name] = out
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = {'evidence_class': 'synthetic_development_only', 'sealed_readout': False, 'root_ids': [f'dev-31001-{i:03d}' for i in range(256)], 'same_latent_roots_across_fixtures': True, 'calibration_seed': 21001, 'development_seed': 31001, 'sham_seed': 21002, 'fixtures': [campaign(False), campaign(True)]}
    args.out.write_text(json.dumps(result, indent=2)+'\n')
    for f in result['fixtures']:
        print(f['fixture'], 'estimated eigenvalue', f['estimated_eigenvalue'])
        for name, arm in f['arms'].items():
            print(name, 'rho', round(arm['late_rho'], 4), 'early drift', round(arm['early_relative_drift'], 4), 'correct', [arm['depths'][str(d)]['correct'] for d in (3,4,8,32)], 'R8 error', round(arm['depths']['8']['mean_state_error'],4))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""OLR-09 checks for workstream D (BPD foundations). numpy only.

The objective below mirrors bpd_frontier.fit_learned_bpd_site (blob e10bb8f02246, lines
113-130) term by term. Sections 1-4 need no repository file. Section 6 executes two pure
numpy functions (`_auroc`, `_fit_ridge_eval`) extracted from the pinned bpd_frontier.py.

Usage:  python3 -I d_bpd_checks.py <checkout>/research/lean_cgrt_hrm400/olr08b/bpd_frontier.py
"""
from __future__ import annotations

import ast
import math
import random
import sys

import numpy as np

L1, SW = 0.01, 0.005  # l1_sparse, switch_weight defaults in the pinned source
D_IN = D_OUT = 40
C = 8


def mse(a, b):
    return float(np.mean((a - b) ** 2))


def pieces(v, u, w, xs):
    """Return (faith, beh, loss_min, loss_sw) exactly as in the pinned objective."""
    w_hat = (v @ u).T
    faith = mse(w_hat, w)
    beh = 0.0
    pm = []
    for x in xs:
        y_t = x @ w.T
        acts = x @ v
        beh += mse(acts @ u, y_t)
        pm.append(np.abs(acts).mean(axis=0))
    beh /= len(xs)
    st = np.stack(pm)
    return faith, beh, float(st.max(axis=0).mean()), float(np.abs(st[1:] - st[:-1]).mean())


def total(v, u, w, xs):
    f, b, m, s = pieces(v, u, w, xs)
    return f + b + L1 * m + SW * s


def corrected_penalty(v, u, xs):
    """Scale-invariant penalty on component CONTRIBUTIONS: |x v_c| * ||u_c||."""
    un = np.linalg.norm(u, axis=1)
    pm = np.stack([np.abs(x @ v).mean(axis=0) * un for x in xs])
    return float(pm.max(axis=0).mean()), float(np.abs(pm[1:] - pm[:-1]).mean())


def svd_init(w, c=C):
    us, s, vh = np.linalg.svd(w, full_matrices=False)
    rs = np.sqrt(s[:c])
    return vh[:c].T * rs[None, :], rs[:, None] * us[:, :c].T


def grads(v, u, w, xs):
    """Analytic (sub)gradient of the pinned objective."""
    m = v @ u
    gm = 2.0 / (D_OUT * D_IN) * (m - w.T)
    for x in xs:
        gm += (1.0 / len(xs)) * 2.0 / (x.shape[0] * D_OUT) * (x.T @ (x @ m - x @ w.T))
    gv, gu = gm @ u.T, v.T @ gm
    acts = [x @ v for x in xs]
    means = np.stack([np.abs(a).mean(axis=0) for a in acts])  # [T, C]
    gmean = [x.T @ np.sign(a) / x.shape[0] for x, a in zip(xs, acts)]  # each [d_in, C]
    tstar = means.argmax(axis=0)
    for c in range(v.shape[1]):
        gv[:, c] += L1 / v.shape[1] * gmean[tstar[c]][:, c]
    if len(xs) > 1:
        sgn = np.sign(means[1:] - means[:-1])
        k = SW / ((len(xs) - 1) * v.shape[1])
        for t in range(len(xs) - 1):
            gv += k * sgn[t][None, :] * (gmean[t + 1] - gmean[t])
    return gv, gu


def adam(v, u, w, xs, steps, lr=0.02):
    mv = np.zeros_like(v); vv = np.zeros_like(v); mu = np.zeros_like(u); vu = np.zeros_like(u)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, steps + 1):
        gv, gu = grads(v, u, w, xs)
        for p, g, m_, v_ in ((v, gv, mv, vv), (u, gu, mu, vu)):
            m_ *= b1; m_ += (1 - b1) * g
            v_ *= b2; v_ += (1 - b2) * g * g
            p -= lr * (m_ / (1 - b1 ** t)) / (np.sqrt(v_ / (1 - b2 ** t)) + eps)
    return v, u


def haar(d, rng):
    q, r = np.linalg.qr(rng.normal(size=(d, d)))
    return q * np.sign(np.diag(r))[None, :]


def load_pinned_probe(path):
    """Extract the two pure-numpy probe functions from the pinned source without importing torch."""
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("_auroc", "_fit_ridge_eval")]
    assert len(keep) == 2, "pinned probe functions not found"
    ns = {"np": np, "math": math, "random": random, "Any": object}
    exec(compile(ast.Module(body=keep, type_ignores=[]), path, "exec"), ns)  # noqa: S102 - two reviewed functions
    return ns["_fit_ridge_eval"]


def main() -> None:
    rng = np.random.default_rng(20261127)
    w = rng.uniform(-1, 1, size=(D_OUT, D_IN)) / math.sqrt(D_IN)  # nn.Linear default scale
    # three passes of 128 rows with an anisotropic, pass-dependent distribution
    basis = haar(D_IN, rng)
    spec = np.exp(-np.arange(D_IN) / 6.0)
    xs = [(rng.normal(size=(128, D_IN)) * spec[None, :] * (1.0 + 0.3 * t)) @ basis.T * 3.0 for t in range(3)]
    v0, u0 = svd_init(w)

    print("== 1. Theorem D.1: reciprocal scaling leaves reconstruction fixed and shrinks both penalties")
    f0, b0, m0, s0 = pieces(v0, u0, w, xs)
    print(f"   balanced SVD init : faith={f0:.6e} beh={b0:.6e} loss_min={m0:.6f} loss_sw={s0:.6f} total={f0+b0+L1*m0+SW*s0:.6f}")
    d = np.exp(rng.normal(size=C))
    f1, b1, m1, s1 = pieces(v0 * d[None, :], u0 / d[:, None], w, xs)
    print(f"   random diagonal D : |d faith|={abs(f1-f0):.2e} |d beh|={abs(b1-b0):.2e}   (invariant to rounding)")
    assert abs(f1 - f0) < 1e-12 and abs(b1 - b0) < 1e-9
    g = rng.normal(size=(C, C)) + 3 * np.eye(C)
    f2, b2, _, _ = pieces(v0 @ g, np.linalg.solve(g, u0), w, xs)
    print(f"   random invertible G: |d faith|={abs(f2-f0):.2e} |d beh|={abs(b2-b0):.2e}   (the reconstruction is GL(C)-invariant)")
    assert abs(f2 - f0) < 1e-10 and abs(b2 - b0) < 1e-8
    for t in (1.0, 1e-1, 1e-3, 1e-6):
        f, b, m, s = pieces(v0 * t, u0 / t, w, xs)
        print(f"   t={t:7.0e}: loss_min={m:.3e} loss_sw={s:.3e}  penalty/t={(L1*m+SW*s)/t:.6f}  total-(faith+beh)={L1*m+SW*s:.3e}")
        assert abs((L1 * m + SW * s) / t - (L1 * m0 + SW * s0)) < 1e-9
    eps = 1e-6
    dl = (total(v0 * math.exp(-eps), u0 * math.exp(eps), w, xs) - total(v0 * math.exp(eps), u0 * math.exp(-eps), w, xs)) / (2 * eps)
    print(f"   d total / d tau along V e^-tau, U e^tau = {dl:.8f} ; -(L1*loss_min + SW*loss_sw) = {-(L1*m0+SW*s0):.8f}")
    assert abs(dl + (L1 * m0 + SW * s0)) < 1e-6
    print("   => the infimum of the penalty on every orbit is 0 and is not attained unless X V = 0.")

    print("\n== 2. Consequence: the fitted scale is set by the optimiser's step count, not by the objective")
    print(f"   {'Adam steps':>10s} {'|V|_F':>8s} {'|U|_F':>8s} {'|V|/|U|':>8s} {'penalty':>10s} {'faith+beh':>11s} {'recon cos':>9s}")
    for steps in (0, 60, 600, 3000):
        v, u = adam(v0.copy(), u0.copy(), w, xs, steps)
        f, b, m, s = pieces(v, u, w, xs)
        cos = float(np.sum((v @ u).T * w) / (np.linalg.norm(v @ u) * np.linalg.norm(w)))
        print(f"   {steps:10d} {np.linalg.norm(v):8.4f} {np.linalg.norm(u):8.4f} {np.linalg.norm(v)/np.linalg.norm(u):8.4f} {L1*m+SW*s:10.6f} {f+b:11.6e} {cos:9.5f}")
    print("   (60 steps, lr 0.02 is the pinned setting. The ratio |V|/|U| keeps falling with more steps.)")

    print("\n== 3. Theorem D.2: a penalty on contributions |x v_c| * ||u_c|| is invariant under scaling and signed permutation, not under rotation")
    cm0, cs0 = corrected_penalty(v0, u0, xs)
    cm1, cs1 = corrected_penalty(v0 * d[None, :], u0 / d[:, None], xs)
    perm = rng.permutation(C); sg = rng.choice([-1.0, 1.0], size=C)
    cm2, cs2 = corrected_penalty(v0[:, perm] * sg[None, :], u0[perm, :] * sg[:, None], xs)
    r = haar(C, rng)
    cm3, cs3 = corrected_penalty(v0 @ r, r.T @ u0, xs)
    print(f"   base            : min={cm0:.6f} sw={cs0:.6f}")
    print(f"   diagonal rescale: min={cm1:.6f} sw={cs1:.6f}   (equal)")
    print(f"   signed permute  : min={cm2:.6f} sw={cs2:.6f}   (equal)")
    print(f"   rotate in span  : min={cm3:.6f} sw={cs3:.6f}   (different: the penalty now sees the basis)")
    assert abs(cm1 - cm0) < 1e-9 and abs(cm2 - cm0) < 1e-9 and abs(cm3 - cm0) > 1e-4

    print("\n== 4. Proposition D.3: a Haar rotation of V is RMS-matched only for isotropic inputs")
    def rms(h, vv):
        return float(np.sqrt(np.mean((h @ vv) ** 2)))
    for label, h in (
        ("isotropic inputs", rng.normal(size=(4000, D_IN))),
        ("anisotropic, V aligned with high-variance directions", None),
        ("anisotropic, V aligned with low-variance directions", None),
    ):
        vv = v0
        if h is None:
            sp = np.exp(-np.arange(D_IN) / 12.0)
            order = np.arange(D_IN) if "high" in label else np.arange(D_IN)[::-1]
            # orthonormal frame whose first C vectors span col(V); put the variance spectrum on it
            uu, _ = np.linalg.qr(np.c_[v0, rng.normal(size=(D_IN, D_IN - C))])
            h = (rng.normal(size=(4000, D_IN)) * sp[order][None, :]) @ uu.T
        base = rms(h, vv)
        ratios = np.array([rms(h, haar(D_IN, rng) @ vv) / base for _ in range(400)])
        pred = math.sqrt(np.trace(h.T @ h / len(h)) * np.sum(vv ** 2) / D_IN) / math.sqrt(np.trace(vv.T @ (h.T @ h / len(h)) @ vv))
        print(f"   {label:55s} null/BPD RMS ratio: median={np.median(ratios):.3f} 5%={np.quantile(ratios,.05):.3f} 95%={np.quantile(ratios,.95):.3f}  formula={pred:.3f}")
    print("   formula: sqrt( tr(Sigma) |V|_F^2 / d  /  tr(V^T Sigma V) ). It equals 1 for every V only when Sigma is a multiple of I.")

    print("\n== 5. Proposition D.4: features 0-7 are a linear map of the pass-mean state")
    hs = [rng.normal(size=(50, D_IN)) for _ in range(3)]
    lhs = np.mean([h @ v0 for h in hs], axis=0)
    rhs = np.mean(hs, axis=0) @ v0
    print(f"   max | mean_t(h_t V) - (mean_t h_t) V | = {np.max(np.abs(lhs-rhs)):.2e}")

    if len(sys.argv) > 1:
        print("\n== 6. Proposition D.4: the pinned ridge probe cannot tell a component basis from a rotation of it")
        fit = load_pinned_probe(sys.argv[1])
        n = 3000
        sp = np.exp(-np.arange(D_IN) / 8.0)
        h = rng.normal(size=(n, D_IN)) * sp[None, :]
        z = h @ v0                                  # the 8 'component' features
        y = (z[:, 0] * 0.9 + 0.3 * z[:, 3] ** 2 + 0.6 * rng.normal(size=n) > 0.4).astype(np.int64)
        files = [f"f{i % 12}.lean" for i in range(n)]
        tr, te = slice(0, n // 2), slice(n // 2, n)
        def auc(feat, lam):
            return fit(feat[tr].astype(np.float64), y[tr], feat[te].astype(np.float64), y[te], files[n // 2:], lam=lam)["auroc"]
        rot = haar(C, rng)
        dsc = np.exp(rng.normal(size=C))
        rows = [
            ("component basis  h V", z),
            ("diagonal rescale h V D", z * dsc[None, :]),
            ("same-span rotation h V R", z @ rot),
        ]
        for name, feat in rows:
            print(f"   {name:28s} AUROC lam=1: {auc(feat,1.0):.4f}   lam=1e-9: {auc(feat,1e-9):.4f}")
        nulls = [auc(h @ (haar(D_IN, rng) @ v0), 1.0) for _ in range(100)]
        print(f"   input-space Haar null  h Q V  AUROC lam=1 over 100 draws: mean={np.mean(nulls):.4f} 5%={np.quantile(nulls,.05):.4f} 95%={np.quantile(nulls,.95):.4f}")
        print("   A single draw from this null (the pinned design uses one, seed 101) lands anywhere in that band.")
        # a basis-sensitive statistic: best single-component AUROC
        def best_single(feat):
            return max(auc(feat[:, [c]], 1.0) for c in range(C))
        print(f"   best single-component AUROC: component basis={best_single(z):.4f}   same-span rotation={best_single(z @ rot):.4f}   (basis-sensitive)")

    print("\n== 7. Proposition D.5: with Gaussian activations the corrected penalty still has a full O(C) family of minimisers")
    a_ = rng.normal(size=(C, C)); sig = a_ @ a_.T / C + 0.2 * np.eye(C)          # latent covariance
    ev, evec = np.linalg.eigh(sig)
    sig_q = evec @ np.diag(ev ** -0.25) @ evec.T                                    # Sigma^{-1/4}
    def phi(gm):
        """sum_c sqrt(g_c^T Sigma g_c) * ||row_c(G^{-1})||  (E|s g| = sqrt(2/pi) * sqrt(g^T Sigma g) for Gaussian s)."""
        gi = np.linalg.inv(gm)
        return float(np.sum(np.sqrt(np.einsum("ic,ij,jc->c", gm, sig, gm)) * np.linalg.norm(gi, axis=1)))
    floor = float(np.sum(np.sqrt(ev)))
    vals = [phi(sig_q @ haar(C, rng)) for _ in range(5)]
    print(f"   tr(Sigma^(1/2)) = {floor:.6f}")
    print("   Phi(Sigma^(-1/4) R) for five Haar R: " + " ".join(f"{x:.6f}" for x in vals))
    rand_vals = [phi(rng.normal(size=(C, C)) + 2 * np.eye(C)) for _ in range(2000)]
    print(f"   Phi over 2000 random invertible G: min={min(rand_vals):.6f}  (never below the floor)")
    print(f"   Phi(eigenbasis of Sigma) = {phi(evec):.6f} ; Phi(identity) = {phi(np.eye(C)):.6f}")
    assert all(abs(x - floor) < 1e-8 for x in vals) and min(rand_vals) >= floor - 1e-9

    print("\n== 8. Theorem D.6: pass profiles identify components iff they are pairwise non-proportional")
    def monomial_defect(hm):
        """0 when every column of H has a single non-zero entry (H is a scaled permutation)."""
        a = np.abs(hm) / np.abs(hm).max(axis=0, keepdims=True)
        return float(np.sort(a, axis=0)[-2].max())
    gstar = rng.normal(size=(C, C)) + 2 * np.eye(C)
    gi = np.linalg.inv(gstar)
    def recover(profiles):
        covs = [gi.T @ np.diag(pr) @ gi for pr in profiles]          # Sigma^(t) = G*^-T Lambda_t G*^-1
        w_, vecs = np.linalg.eig(np.linalg.solve(covs[1] + covs[2], covs[0]))  # generalised eigenvectors
        return gi @ np.real(vecs)                                     # H = G*^-1 G
    prof = np.exp(rng.normal(size=(3, C)))                            # generic: pairwise non-proportional columns
    print(f"   generic profiles          : monomial defect of G*^-1 G = {monomial_defect(recover(prof)):.2e}  (identified up to scale and order)")
    prof2 = prof.copy(); prof2[:, 1] = 1.7 * prof2[:, 0]              # two components with proportional pass profiles
    print(f"   two proportional profiles : monomial defect of G*^-1 G = {monomial_defect(recover(prof2)):.2e}  (a 2-d rotation is free)")
    flat = prof.copy(); flat[:, 0] = 1.0; flat[:, 1] = 2.5            # two 'sustaining' components: flat profiles
    print(f"   two flat (sustaining) ones: monomial defect of G*^-1 G = {monomial_defect(recover(flat)):.2e}  (sustaining components are confounded)")
    assert monomial_defect(recover(prof)) < 1e-6 and monomial_defect(recover(prof2)) > 1e-3

    print("\nALL ASSERTIONS PASSED")


if __name__ == "__main__":
    main()

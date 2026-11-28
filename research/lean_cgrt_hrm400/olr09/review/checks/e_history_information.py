#!/usr/bin/env python3
"""OLR-09 check for workstream E: does verifier history carry information about the next
step outcome beyond what a memoryless scorer already has?

Proposition E.2 bounds the change history can make to a calibrated success probability by
sqrt(I(O; H | x) / 2). The cross-validated log-loss gap between a local model and a
local-plus-history model estimates I(O; H | x) from below (in nats per verifier step).

Outcome O    : the step is accepted by Lean (`ok`), on the spent 214-root calibration cohort.
Local x      : tactic template, depth, within-kind rank bucket. Nothing about earlier steps.
History H    : receipts earlier in the same episode only (strictly causal):
               failure streak, running ok rate, running ok rate of the same template,
               outcome of the same tactic at the parent state when already observed.
Folds are grouped by source file, so no file contributes to both fit and score.

Usage:  python3 -I e_history_information.py <olr08b-full_AUDIT.zip> [stage ...]
"""
from __future__ import annotations

import json
import sys
import zipfile

import numpy as np
from scipy.optimize import minimize

FREE = ("close", "norm", "struct")


def load(z, stage):
    rows = []
    for n in sorted(z.namelist()):
        if not (n.startswith(stage + "/") and n.endswith(".json")):
            continue
        r = json.loads(z.read(n))
        for q in r["queues"]:
            ev = q["events"]
            n_all = ok_all = 0
            by_tpl: dict[str, list[int]] = {}
            seen: dict[tuple, int] = {}   # (state path ids, tactic) -> ok, for events already executed
            for i, e in enumerate(ev):
                tpl = e["tactic"] if e["kind"] in FREE else e["kind"]
                t_n, t_ok = by_tpl.get(tpl, [0, 0])
                parent_state = tuple(e["parent_events"][:-1])
                par = seen.get((parent_state, e["tactic"])) if e["parent_events"] else None
                rows.append({
                    "file": r["file"], "y": int(bool(e["ok"])), "tpl": tpl, "depth": min(e["depth"], 2),
                    "rank": min(e.get("rank", 0) // 4, 5),
                    "h": [
                        min(e.get("fail_streak_before", 0), 20) / 20.0,
                        (ok_all + 0.5) / (n_all + 1.0),
                        (t_ok + 0.5) / (t_n + 1.0),
                        min(t_n, 20) / 20.0,
                        1.0 if par == 1 else 0.0,
                        1.0 if par == 0 else 0.0,
                    ],
                })
                n_all += 1; ok_all += int(bool(e["ok"]))
                by_tpl[tpl] = [t_n + 1, t_ok + int(bool(e["ok"]))]
                seen[(tuple(e["parent_events"]), e["tactic"])] = int(bool(e["ok"]))
    return rows


def design(rows, tpls, with_history):
    cols = []
    idx = {t: i for i, t in enumerate(tpls)}
    x = np.zeros((len(rows), len(tpls) * 3 + 6 + (6 if with_history else 0)))
    for i, r in enumerate(rows):
        x[i, idx[r["tpl"]] * 3 + r["depth"]] = 1.0          # template x depth interaction
        x[i, len(tpls) * 3 + r["rank"]] = 1.0
        if with_history:
            x[i, -6:] = r["h"]
    return x


def fit_logit(x, y, lam=1.0):
    def f(w):
        z = x @ w[:-1] + w[-1]
        ll = np.logaddexp(0.0, z) - y * z
        p = 1.0 / (1.0 + np.exp(-z))
        g = np.r_[x.T @ (p - y) + lam * w[:-1], np.sum(p - y)]
        return float(ll.sum() + 0.5 * lam * np.sum(w[:-1] ** 2)), g
    return minimize(f, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B", options={"maxiter": 300}).x


def logloss(x, y, w):
    z = x @ w[:-1] + w[-1]
    return np.logaddexp(0.0, z) - y * z


def analyse(z, stage):
    rows = load(z, stage)
    y = np.array([r["y"] for r in rows], dtype=float)
    files = sorted({r["file"] for r in rows})
    fold = {f: i % 5 for i, f in enumerate(files)}
    fid = np.array([fold[r["file"]] for r in rows])
    tpls = sorted({r["tpl"] for r in rows})
    xl, xh = design(rows, tpls, False), design(rows, tpls, True)
    loss_b, loss_l, loss_h = np.zeros(len(rows)), np.zeros(len(rows)), np.zeros(len(rows))
    for k in range(5):
        tr, te = fid != k, fid == k
        p0 = np.clip(y[tr].mean(), 1e-6, 1 - 1e-6)
        loss_b[te] = -(y[te] * np.log(p0) + (1 - y[te]) * np.log(1 - p0))
        loss_l[te] = logloss(xl[te], y[te], fit_logit(xl[tr], y[tr]))
        loss_h[te] = logloss(xh[te], y[te], fit_logit(xh[tr], y[tr]))
    # file-cluster bootstrap for the gap
    by_file = {f: np.array([i for i, r in enumerate(rows) if r["file"] == f]) for f in files}
    rng = np.random.default_rng(20261127)
    gaps = []
    for _ in range(1000):
        idx = np.concatenate([by_file[f] for f in rng.choice(files, size=len(files))])
        gaps.append(float((loss_l[idx] - loss_h[idx]).mean()))
    gap = float((loss_l - loss_h).mean())
    lo, hi = np.quantile(gaps, [0.025, 0.975])
    print(f"   {stage:12s} events={len(rows):6d} files={len(files):2d} ok rate={y.mean():.3f}")
    print(f"      log-loss (nats/step): base rate {loss_b.mean():.4f} | local {loss_l.mean():.4f} | local+history {loss_h.mean():.4f}")
    print(f"      information in local features   : {loss_b.mean()-loss_l.mean():.4f} nats/step")
    print(f"      information added by history     : {gap:.4f} nats/step  (95% file-cluster CI {lo:.4f} to {hi:.4f})")
    print(f"      Pinsker bound on mean |change in success probability| : {np.sqrt(max(gap,0)/2):.3f}")


def main() -> None:
    stages = sys.argv[2:] or ["cal_s2", "cal_s3"]
    print("== Information carried by in-episode verifier history about the next step's acceptance")
    with zipfile.ZipFile(sys.argv[1]) as z:
        for st in stages:
            analyse(z, st)
    print("   Reading: the history term is what any frontier memory, recurrent or explicit, could exploit for applicability.")
    print("   It is an estimate from one linear model on spent data, a lower bound on the true conditional information.")


if __name__ == "__main__":
    main()

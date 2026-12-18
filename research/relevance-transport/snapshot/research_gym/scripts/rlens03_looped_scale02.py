"""SCALE-02 & SCALE-03 on trained LoopedChase / UntiedChase (low-coherence regime kappa ~ 0.01-0.22).

Directly tests whether context conditioning (K = 1, 2, 4, 8, 16 by start-node structure,
label-free activation k-means, or random partition) repairs population cancellation in
pointer-chase graph models, and compares variance explained by context partitioning K
against backward rule choice (J vs R vs partial a50).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from research_gym.scripts.rlens02_transport import rules
from research_gym.scripts.rlens3050 import dump
from research_gym.scripts.rlens3050_eval_ext import make_roots_ext
from research_gym.scripts.rlens3050_models import load_chase_checkpoint, trace_any
from research_gym.scripts.rlens03_dense_scale import _kmeans_assign, _orthonormal_basis_from_rows, fit_ridge_probe


def run_looped_scale02(ckpt_path: Path, out_dir: Path, device: str, fit_n: int, dev_n: int, root_base: int) -> dict:
    t0 = time.perf_counter()
    model, cfg = load_chase_checkpoint(ckpt_path, device)
    loops = cfg["loops"]
    n_nodes = cfg["n_nodes"]
    d = cfg["d"]

    import hashlib
    from research_gym.scripts.loopscope_toy import make_batch

    def _sample_unique(seed0: int, count: int, seen_set: set):
        metas, xs, hs = [], [], []
        s = seed0
        while len(metas) < count:
            depth_arg = None if cfg.get("fixed_depth", True) else torch.full((1,), loops, dtype=torch.long)
            x, h = make_batch(n_nodes, 1, s, loops, depth=depth_arg)
            rid = hashlib.sha256(f"{x[0].tolist()}|{h[0].tolist()}".encode()).hexdigest()
            if rid not in seen_set:
                seen_set.add(rid)
                metas.append({"seed": s, "root_id": rid})
                xs.append(x[0]); hs.append(h[0])
            s += 1
        return metas, torch.stack(xs), torch.stack(hs)

    seen = set()
    fit_meta, x_fit, h_fit = _sample_unique(root_base, fit_n, seen)
    dev_meta, x_dev, h_dev = _sample_unique(root_base + 1_000_000, dev_n, seen)
    assert len(seen) == fit_n + dev_n

    # Collect per-root fit cursor states H_fit [N_fit, d] and per-root class gradients G_fit[arm] [N_fit, n_nodes, d] at loop 1
    H_fit = np.zeros((fit_n, d), dtype=np.float32)
    G_fit = {arm: np.zeros((fit_n, n_nodes, d), dtype=np.float32) for arm in ("J", "R", "a50")}
    arm_params = {"J": (1.0, 1.0), "R": (0.0, 0.0), "a50": (0.5, 0.0)}

    for arm, (al, be) in arm_params.items():
        for fi in range(fit_n):
            x = x_fit[fi:fi + 1].to(device)
            with rules(model, al, be):
                y, states, _ = trace_any(model, x, loops, grad=True)
            for c in range(n_nodes):
                g, = torch.autograd.grad(y[0, c], states[0], retain_graph=(c + 1 < n_nodes))
                G_fit[arm][fi, c] = g[0, -1].detach().float().cpu().numpy()
            if arm == "J":
                H_fit[fi] = states[0][0, -1].detach().float().cpu().numpy()
            del y, states

    dose = 0.1 * float(np.median(np.linalg.norm(H_fit, axis=1)))
    # Start node for each fit/dev root is the last edge/query start token: token index 2*n_nodes
    fit_start = x_fit[:, 2 * n_nodes].numpy().astype(np.int64)
    dev_start = x_dev[:, 2 * n_nodes].numpy().astype(np.int64)
    fit_ans = h_fit[:, -1].numpy().astype(np.int64)
    dev_ans = h_dev[:, -1].numpy().astype(np.int64)
    fit_hop1 = h_fit[:, 0].numpy().astype(np.int64)
    dev_hop1 = h_dev[:, 0].numpy().astype(np.int64)

    # Supervised equal-parameter ridge probe on fit
    W_ridge, b_ridge = fit_ridge_probe(H_fit, fit_ans, n_nodes, lam=10.0)
    head_w = model.head.weight.detach().float().cpu().numpy()  # [n_nodes, d]

    # Fit conditional banks for K in {1, 2, 4, 8, 16} (bounded by n_nodes)
    Ks = [K for K in (1, 2, 4, 8, 16) if K <= fit_n // 2]
    banks = {}
    for K in Ks:
        cents = _kmeans_assign(H_fit, K, seed=root_base + K * 53)
        Hu = H_fit / np.maximum(np.linalg.norm(H_fit, axis=1, keepdims=True), 1e-12)
        lbl_act = np.argmax(Hu @ cents.T, axis=1)
        lbl_struct = fit_start % K  # start-node structural partition (label-free, prompt-derived!)
        lbl_hop1 = fit_hop1 % K  # oracle-intermediate partition (upper diagnostic!)
        lbl_rand = np.random.default_rng(root_base + K * 97).integers(0, K, size=fit_n)
        bk = {"act_centroids": cents}
        for rn, lbl in (("act", lbl_act), ("struct_start", lbl_struct), ("oracle_hop1", lbl_hop1), ("rand", lbl_rand)):
            bk[rn] = {}
            for arm in ("J", "R", "a50"):
                c_maps = np.zeros((K, n_nodes, d), dtype=np.float32)
                cohs = []
                for j in range(K):
                    m = lbl == j
                    if m.any():
                        sub = G_fit[arm][m]
                        mj = sub.mean(axis=0)
                        c_maps[j] = mj
                        cohs.append(float((mj ** 2).sum(axis=-1).mean() / max(float((sub ** 2).sum(axis=-1).mean()), 1e-30)))
                    else:
                        c_maps[j] = G_fit[arm].mean(axis=0)
                bk[rn][arm] = {"maps": c_maps, "within_coherence": float(np.mean(cohs)) if cohs else 0.0}
        banks[K] = bk

    # Pre-fit SCALE-03 orthonormal subspaces at loop 1
    s3_ranks = [r for r in (2, 4, 8, 16, 32, 64) if r < d]
    Q_unemb = _orthonormal_basis_from_rows(head_w, min(n_nodes, d))
    Q_act = _orthonormal_basis_from_rows(H_fit, max(s3_ranks))
    Q_grad = _orthonormal_basis_from_rows(G_fit["J"].reshape(-1, d), max(s3_ranks))
    Q_rand, _ = np.linalg.qr(np.random.default_rng(root_base + 777).normal(size=(d, max(s3_ranks))))
    Q_rand = Q_rand.astype(np.float32)

    # Evaluate on fresh dev roots
    s2_res = {K: {rn: {arm: {"dmg": [], "top1": []} for arm in ("J", "R", "a50")} for rn in ("act", "struct_start", "oracle_hop1", "rand")} for K in Ks}
    s3_res = {"unemb": [], **{f"{f}_r{r}": [] for f in ("act", "grad", "rand") for r in s3_ranks}}
    ctx_vjp_dmg, ridge_dmg, sham_dmg = [], [], []
    clean_ok_list = []

    for di in range(dev_n):
        x = x_dev[di:di + 1].to(device)
        ans = int(dev_ans[di])
        gen = torch.Generator().manual_seed(dev_meta[di]["seed"] + 444444)
        foil = (ans + int(torch.randint(1, n_nodes, (), generator=gen))) % n_nodes
        m_fn = lambda y: float(y[0, ans] - y[0, foil])

        with torch.no_grad():
            clean_y, states, _ = trace_any(model, x, loops)
        clean_m = m_fn(clean_y)
        clean_ok_list.append(int(clean_y.argmax(-1).item() == ans))
        h1 = states[0][0, -1].float().cpu().numpy()
        h1_u = h1 / max(float(np.linalg.norm(h1)), 1e-12)

        # Context-specific VJP
        yc, stc, _ = trace_any(model, x, loops, grad=True)
        gv, = torch.autograd.grad(yc[0, ans] - yc[0, foil], stc[0])
        gv_np = gv[0, -1].detach().float().cpu().numpy()
        gn = max(float(np.linalg.norm(gv_np)), 1e-12)
        del yc, stc, gv

        # SCALE-03 norm retention
        s3_res["unemb"].append(float(np.linalg.norm(Q_unemb.T @ gv_np)) / gn)
        for r in s3_ranks:
            s3_res[f"act_r{r}"].append(float(np.linalg.norm(Q_act[:, :r].T @ gv_np)) / gn)
            s3_res[f"grad_r{r}"].append(float(np.linalg.norm(Q_grad[:, :r].T @ gv_np)) / gn)
            s3_res[f"rand_r{r}"].append(float(np.linalg.norm(Q_rand[:, :r].T @ gv_np)) / gn)

        def _dmg_vec(v_np: np.ndarray) -> float:
            vn = float(np.linalg.norm(v_np))
            if vn < 1e-12:
                return 0.0
            vt = torch.from_numpy(-dose * v_np / vn).to(device=device, dtype=torch.float32)
            with torch.no_grad():
                yp, _, _ = trace_any(model, x, loops, shift=(0, vt))
            return clean_m - m_fn(yp)

        ctx_vjp_dmg.append(_dmg_vec(gv_np))
        ridge_dmg.append(_dmg_vec(W_ridge[ans] - W_ridge[foil]))
        sham_dmg.append(_dmg_vec(np.random.default_rng(dev_meta[di]["seed"] + 91).normal(size=d).astype(np.float32)))

        for K, bk in banks.items():
            c_act = int(np.argmax(h1_u @ bk["act_centroids"].T))
            c_st = int(dev_start[di] % K)
            c_h1 = int(dev_hop1[di] % K)
            c_rn = int((dev_meta[di]["seed"] * 13 + K) % K)
            for rn, cid in (("act", c_act), ("struct_start", c_st), ("oracle_hop1", c_h1), ("rand", c_rn)):
                for arm in ("J", "R", "a50"):
                    M = bk[rn][arm]["maps"][cid]
                    s2_res[K][rn][arm]["top1"].append(int(np.argmax(M @ h1) == ans))
                    s2_res[K][rn][arm]["dmg"].append(_dmg_vec(M[ans] - M[foil]))

    # Compute ANOVA-style variance decomposition of mean damage across (K in {1,4,16} x arm in {J,R,a50})
    s2_agg = {}
    grid_vals = []
    for K in Ks:
        s2_agg[str(K)] = {}
        for rn in ("act", "struct_start", "oracle_hop1", "rand"):
            s2_agg[str(K)][rn] = {
                arm: {
                    "mean_damage": float(np.mean(s2_res[K][rn][arm]["dmg"])),
                    "answer_top1": float(np.mean(s2_res[K][rn][arm]["top1"])),
                    "within_coherence": banks[K][rn][arm]["within_coherence"],
                }
                for arm in ("J", "R", "a50")
            }
            if rn == "act":
                grid_vals.append([s2_agg[str(K)][rn][arm]["mean_damage"] for arm in ("J", "R", "a50")])
    gv_arr = np.array(grid_vals)  # [len(Ks), 3]
    grand = gv_arr.mean()
    ss_total = float(((gv_arr - grand) ** 2).sum())
    ss_K = float((((gv_arr.mean(axis=1, keepdims=True) - grand) ** 2) * gv_arr.shape[1]).sum())
    ss_arm = float((((gv_arr.mean(axis=0, keepdims=True) - grand) ** 2) * gv_arr.shape[0]).sum())

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "checkpoint": str(ckpt_path), "arch": cfg.get("arch", "LoopedChase"),
        "n_nodes": n_nodes, "d": d, "loops": loops, "n_fit": fit_n, "n_dev": dev_n,
        "clean_accuracy": float(np.mean(clean_ok_list)),
        "references": {
            "ctx_vjp_mean_damage": float(np.mean(ctx_vjp_dmg)),
            "ridge_mean_damage": float(np.mean(ridge_dmg)),
            "sham_mean_damage": float(np.mean(sham_dmg)),
        },
        "variance_explained_act_routing": {
            "ss_total": ss_total, "ss_K_partition": ss_K, "ss_backward_rule": ss_arm,
            "frac_K_partition": ss_K / max(ss_total, 1e-30),
            "frac_backward_rule": ss_arm / max(ss_total, 1e-30),
        },
        "scale02_conditional_lenses": s2_agg,
        "scale03_loop1_subspaces": {k: float(np.mean(v)) for k, v in s3_res.items()},
        "wall_seconds": round(time.perf_counter() - t0, 3),
    }
    dump(out_dir / "looped_scale02_summary.json", summary)
    print(f"[{ckpt_path.stem}] acc={summary['clean_accuracy']:.3f} ctx_vjp={summary['references']['ctx_vjp_mean_damage']:.4f} "
          f"K1_J={s2_agg['1']['act']['J']['mean_damage']:.4f} K16_act_J={s2_agg[str(Ks[-1])]['act']['J']['mean_damage']:.4f} "
          f"K16_hop1_J={s2_agg[str(Ks[-1])]['oracle_hop1']['J']['mean_damage']:.4f} "
          f"frac_K={summary['variance_explained_act_routing']['frac_K_partition']:.3f} frac_rule={summary['variance_explained_act_routing']['frac_backward_rule']:.3f}")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--fit", type=int, default=128)
    p.add_argument("--dev", type=int, default=64)
    p.add_argument("--root-base", type=int, default=202612330000)
    a = p.parse_args()
    run_looped_scale02(a.checkpoint, a.out, a.device, a.fit, a.dev, a.root_base)


if __name__ == "__main__":
    main()

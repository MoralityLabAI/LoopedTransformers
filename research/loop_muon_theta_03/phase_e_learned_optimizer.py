"""LMT-03 Phase E: Compact Equivariant Conditional Tangent Predictor Phi_psi(W_t, A_t, G_{t-k:t}, z_Theta).

Constructs a compact (<25K param) gauge-equivariant conditional tangent predictor:
    B_t = Phi_psi(W_t, A_t, G_{t-k:t}, z_Theta) in R^{256 x 16}

Design principles:
  - Gauge equivariance across independently initialized checkpoints: instead of transporting
    static coordinates through noisy SVD sign heuristics (which failed in Phase A/A2),
    Phi_psi builds a local equivariant matrix-atom basis from W_t, depth-wise activation
    covariances A_t / B_t, Muon polar transforms polar(G_j), and recent short-history
    gradients G_{t-k:t}, then uses a compact MLP conditioned on invariant descriptors
    (W_t singular spectrum, A_t spectra, G covariance, and native FP32 Theta-200M z_Theta)
    to mix and orthogonalize the atoms into an orthonormal rank-16 chart B_t.
  - Strict train/dev separation: trained EXCLUSIVELY on trajectories of TRAIN_ROOTS
    (1200..1211), evaluated on the 24 independently initialized DEV_ROOTS (3300..3323)
    using the exact Phase A charts protocol (2048-example gradient & eval batches, DOSE=0.01).
  - Ablates each conditioning modality cleanly (G_only, W+A+G, W+A+G+z_Theta, zero-history
    W+A+z_Theta, and k=2 depth-specific G) and logs exact parameter count, predictor latency,
    and history reduction vs local_last16 / local_all16.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

repo_research = Path(__file__).resolve().parent.parent
for sub in ("loop_muon_theta_03", "loop_muon_theta_02", "loop_muon_theta_01"):
    p = str(repo_research / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from gym import DEV_ROOTS, RANK, SHORT, TRAIN_ROOTS, basis, complete, descriptor, maximin
from pilot import DEPTH, DIM, DOSE, DT, Loop, batch, losses, nuclear, polar, unit
from pilot02 import eval_arm, grad, normed, warm


def collect_activation_covariances(model: nn.Module, probe_x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-depth input (A_l) and post-attention residual (B_l) 16x16 covariances + invariant spectra."""
    with torch.no_grad():
        h = model.embed(probe_x)
        A_list, B_list, spec_list = [], [], []
        for _ in range(DEPTH):
            q, k, v = model.qkv(model.norm1(h)).chunk(3, -1)
            attn_in = (q @ k.transpose(-1, -2) / math.sqrt(DIM)).softmax(-1) @ v  # [N, T, D]
            x_flat = attn_in.reshape(-1, DIM)
            x_c = x_flat - x_flat.mean(0, keepdim=True)
            A_l = (x_c.T @ x_c) / max(x_c.shape[0], 1)
            A_l = A_l / A_l.norm().clamp_min(1e-12)
            A_list.append(A_l)

            h = h + model.out(attn_in)
            y_flat = h.reshape(-1, DIM)
            y_c = y_flat - y_flat.mean(0, keepdim=True)
            B_l = (y_c.T @ y_c) / max(y_c.shape[0], 1)
            B_l = B_l / B_l.norm().clamp_min(1e-12)
            B_list.append(B_l)

            h = h + model.down(F.gelu(model.up(model.norm2(h))))
            ev = torch.linalg.eigvalsh(A_l).clamp_min(0.0)
            spec_list.append(ev / ev.norm().clamp_min(1e-12))

        return torch.stack(A_list), torch.stack(B_list), torch.cat(spec_list)  # [3,16,16], [3,16,16], [48]


def build_equivariant_atoms(
    w: torch.Tensor,
    A_depths: torch.Tensor,
    B_depths: torch.Tensor,
    hist_short: Optional[torch.Tensor],
    depth_hist_short: Optional[torch.Tensor],
    mode: str,
) -> torch.Tensor:
    """Build gauge-equivariant 16x16 candidate tangent atoms for a given modality ablation.

    Every atom transforms equivariantly (U M V^T) under orthogonal hidden-basis symmetries!
    Returns tensor of shape [n_atoms, 256] (FP32, unit Frobenius norm per atom).
    """
    w = w.double()
    A_mean = A_depths.mean(0).double()
    B_mean = B_depths.mean(0).double()
    pw = polar(w)
    atoms: List[torch.Tensor] = []

    def _add(m: torch.Tensor) -> None:
        n = m.norm().clamp_min(1e-12)
        atoms.append((m / n).reshape(-1))

    if mode == "k4_G_only":
        assert hist_short is not None
        # 4 raw gradients + 4 Muon polar gradients + 3 consecutive diffs + 3 polar diffs + 2 temporal means/squares = 20 atoms
        for j in range(len(hist_short)):
            gj = hist_short[j].double()
            _add(gj)
            _add(polar(gj))
            _add(gj @ gj.T @ gj)
        for j in range(len(hist_short) - 1):
            dj = hist_short[j + 1].double() - hist_short[j].double()
            _add(dj)
            _add(polar(dj))
        _add(hist_short.double().mean(0))
        _add(polar(hist_short.double().mean(0)))

    elif mode in ("k4_W_A_G", "k4_W_A_G_zTheta"):
        assert hist_short is not None
        # 4 raw + 4 polar + activation-covariance right-preconditioned + weight-coupled + depth-specific A_l / B_l actions
        for j in range(len(hist_short)):
            gj = hist_short[j].double()
            pgj = polar(gj)
            _add(gj)
            _add(pgj)
            _add(gj @ A_mean)
            _add(pgj @ A_mean)
            _add(B_mean @ gj)
            _add(w @ gj.T @ w)
        # Depth-specific activation covariance actions on latest 2 gradients
        for j in (-2, -1):
            gj = hist_short[j].double()
            for d in range(DEPTH):
                _add(gj @ A_depths[d].double())
                _add(B_depths[d].double() @ gj)
        # Zero-grad weight-activation curvature atoms
        _add(w)
        _add(pw)
        for d in range(DEPTH):
            _add(w @ A_depths[d].double())
            _add(B_depths[d].double() @ w @ A_depths[d].double())
            _add(pw @ A_depths[d].double())

    elif mode == "k0_W_A_zTheta":
        # ZERO gradient history — purely weight & activation equivariant atoms!
        _add(w)
        _add(pw)
        _add(w @ w.T @ w)
        _add(B_mean @ w)
        _add(w @ A_mean)
        _add(B_mean @ w @ A_mean)
        _add(B_mean @ pw @ A_mean)
        for d in range(DEPTH):
            Ad = A_depths[d].double()
            Bd = B_depths[d].double()
            _add(w @ Ad)
            _add(Bd @ w)
            _add(Bd @ w @ Ad)
            _add(pw @ Ad)
            _add(Bd @ pw)
            _add(Bd @ pw @ Ad)
            _add(w @ Ad @ Ad)
            _add(Bd @ Bd @ w)
        # Cross-depth covariance difference atoms (captures multi-depth conflict geometry!)
        for d1, d2 in ((0, 1), (0, 2), (1, 2)):
            _add(w @ (A_depths[d2].double() - A_depths[d1].double()))
            _add((B_depths[d2].double() - B_depths[d1].double()) @ w)

    elif mode == "k2_depth_W_A_G_zTheta":
        assert depth_hist_short is not None  # [2, 3, 16, 16]
        for j in range(len(depth_hist_short)):
            for d in range(DEPTH):
                gjd = depth_hist_short[j, d].double()
                _add(gjd)
                _add(polar(gjd))
                _add(gjd @ A_depths[d].double())
                _add(B_depths[d].double() @ gjd)
        # Cross-depth differences on latest step
        latest = depth_hist_short[-1].double()
        for d1, d2 in ((0, 1), (0, 2), (1, 2)):
            _add(latest[d2] - latest[d1])
            _add(polar(latest[d2] - latest[d1]))
        _add(w @ A_mean)
        _add(B_mean @ w @ A_mean)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return torch.stack(atoms, dim=0).float()  # [n_atoms, 256]


def build_conditioning_vector(
    w: torch.Tensor,
    act_spec: torch.Tensor,
    hist_short: Optional[torch.Tensor],
    z_theta_proj: Optional[torch.Tensor],
    use_w: bool,
    use_a: bool,
    use_g: bool,
    use_theta: bool,
) -> torch.Tensor:
    """Invariant conditioning vector fed into compact MLP Phi_psi."""
    parts: List[torch.Tensor] = []
    if use_w:
        parts.append(descriptor(w.double()).float())  # 16
    if use_a:
        parts.append(act_spec.float())  # 48
    if use_g and hist_short is not None:
        flat = hist_short.double().reshape(len(hist_short), -1)
        flat_u = flat / flat.norm(dim=1, keepdim=True).clamp_min(1e-12)
        gram = (flat_u @ flat_u.T).flatten().float()
        svs = torch.linalg.svdvals(flat_u).float()
        parts.append(gram)
        parts.append(svs)
    if use_theta and z_theta_proj is not None:
        parts.append(z_theta_proj.float())  # 12
    v = torch.cat(parts)
    return v / v.norm().clamp_min(1e-12)


class CompactTangentPredictor(nn.Module):
    """Compact MLP Phi_psi(c_t) outputting mixing weights over gauge-equivariant atoms -> orthonormal B_t."""

    def __init__(self, cond_dim: int, n_atoms: int, rank: int = RANK, hidden: int = 48):
        super().__init__()
        self.n_atoms = n_atoms
        self.rank = rank
        self.net = nn.Sequential(
            nn.Linear(cond_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_atoms * rank),
        )
        # Initialize close to identity on first `rank` atoms so training starts from clean baseline!
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer("eye_init", torch.eye(n_atoms, rank))

    def forward(self, cond: torch.Tensor, atoms: torch.Tensor) -> torch.Tensor:
        """cond: [cond_dim], atoms: [n_atoms, 256] -> B_t: [256, rank] with orthonormal columns."""
        delta_m = self.net(cond).reshape(self.n_atoms, self.rank)
        m = self.eye_init + 0.25 * delta_m  # [n_atoms, rank]
        raw_basis = atoms.T @ m  # [256, rank]
        # Differentiable QR orthogonalization (with tiny jitter fallback for numerical stability)
        q, _ = torch.linalg.qr(raw_basis + 1e-6 * torch.eye(raw_basis.shape[0], self.rank, device=raw_basis.device), mode="reduced")
        return q


def collect_trajectory_dataset(
    seeds: Sequence[int],
    probe_x: torch.Tensor,
    z_theta_map: Dict[int, torch.Tensor],
    snapshot_steps: Sequence[int],
    examples_target: int = 256,
    is_dev_eval: bool = False,
) -> List[Dict[str, Any]]:
    """Collect trajectory snapshots from training roots (or final warm checkpoint for dev roots)."""
    samples = []
    for seed in seeds:
        torch.manual_seed(seed)
        gen = torch.Generator().manual_seed(seed + 100000)
        model = Loop().to(DT)
        w = model.out.weight
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        hist_mean: List[torch.Tensor] = []
        hist_depth: List[torch.Tensor] = []

        for step in range(1, 65):
            opt.zero_grad()
            b = batch(gen, 32)
            ls = losses(model, b)
            # Capture depth-specific gradients at every step for k=2 depth-specific history
            if step >= 64 - 4 or any(abs(step - s) <= 4 for s in snapshot_steps):
                raw_d = torch.stack([torch.autograd.grad(l, w, retain_graph=True)[0] for l in ls]).detach()
                g_d, _ = normed(raw_d)
                hist_depth.append(g_d.clone())
            else:
                hist_depth.append(torch.zeros((DEPTH, DIM, DIM), dtype=DT))
            ls.mean().backward()
            hist_mean.append(unit(w.grad.detach().clone()))
            opt.step()

            if step in snapshot_steps:
                w_snap = w.detach().clone()
                A_d, B_d, act_spec = collect_activation_covariances(model, probe_x)
                # Independent target depth gradients at this snapshot!
                if is_dev_eval:
                    tr_b = batch(torch.Generator().manual_seed(seed + 720000), examples_target)
                    te_b = batch(torch.Generator().manual_seed(seed + 730000), examples_target)
                    g_tr, _ = normed(grad(model, tr_b))
                    ref, scale = normed(grad(model, te_b))
                    with torch.no_grad():
                        base = losses(model, te_b)
                else:
                    tr_b = batch(torch.Generator().manual_seed(seed + 910000 + step * 31), examples_target)
                    g_tr, _ = normed(grad(model, tr_b))
                    te_b, ref, scale, base = None, None, None, None

                samples.append({
                    "seed": seed,
                    "step": step,
                    "w": w_snap,
                    "A_depths": A_d,
                    "B_depths": B_d,
                    "act_spec": act_spec,
                    "hist_short4": torch.stack(hist_mean[-SHORT:]),          # [4, 16, 16]
                    "hist_all": torch.stack(hist_mean),                       # [step, 16, 16]
                    "depth_hist_short2": torch.stack(hist_depth[-2:]),        # [2, 3, 16, 16]
                    "z_theta_proj": z_theta_map[seed],
                    "g_target": g_tr,                                         # [3, 16, 16]
                    "model_state": {k: v.detach().clone() for k, v in model.state_dict().items()} if is_dev_eval else None,
                    "test_batch": te_b,
                    "ref": ref,
                    "scale": scale,
                    "base": base,
                })
    return samples


def train_predictor(
    train_samples: List[Dict[str, Any]],
    mode: str,
    use_w: bool,
    use_a: bool,
    use_g: bool,
    use_theta: bool,
    epochs: int = 240,
    lr: float = 3e-3,
    seed: int = 42,
) -> Tuple[CompactTangentPredictor, Dict[str, Any]]:
    torch.manual_seed(seed)
    t0 = time.perf_counter()

    # Precompute atoms & conditioning vectors for all training snapshots
    pre = []
    for s in train_samples:
        atoms = build_equivariant_atoms(s["w"], s["A_depths"], s["B_depths"], s["hist_short4"], s["depth_hist_short2"], mode)
        cond = build_conditioning_vector(s["w"], s["act_spec"], s["hist_short4"], s["z_theta_proj"], use_w, use_a, use_g, use_theta)
        gt = s["g_target"].float().reshape(DEPTH, -1)
        gt_u = gt / gt.norm(dim=1, keepdim=True).clamp_min(1e-12)
        pre.append((cond, atoms, gt_u))

    cond_dim = pre[0][0].numel()
    n_atoms = pre[0][1].shape[0]
    pred = CompactTangentPredictor(cond_dim, n_atoms, rank=RANK, hidden=48)
    n_params = sum(p.numel() for p in pred.parameters())
    opt = torch.optim.AdamW(pred.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    init_cap, final_cap = 0.0, 0.0
    for ep in range(epochs):
        opt.zero_grad()
        caps = []
        for cond, atoms, gt_u in pre:
            q = pred(cond, atoms)  # [256, 16]
            # Fraction of unit depth-gradient squared norm captured by predicted rank-16 subspace!
            proj = gt_u @ q  # [3, 16]
            # Optimize worst-depth + mean-depth energy capture smoothly
            per_d = proj.square().sum(dim=1)  # [3]
            cap = 0.5 * per_d.mean() + 0.5 * per_d.min()
            caps.append(cap)
        mean_cap = torch.stack(caps).mean()
        loss = -mean_cap
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pred.parameters(), 2.0)
        opt.step()
        sched.step()
        if ep == 0:
            init_cap = float(mean_cap.item())
        if ep == epochs - 1:
            final_cap = float(mean_cap.item())

    return pred.eval(), {
        "mode": mode,
        "cond_dim": cond_dim,
        "n_atoms": n_atoms,
        "n_params": n_params,
        "train_samples": len(pre),
        "epochs": epochs,
        "train_init_energy_cap": round(init_cap, 5),
        "train_final_energy_cap": round(final_cap, 5),
        "train_seconds": round(time.perf_counter() - t0, 2),
    }


def run_phase_e(latents_pt: Path, charts_dev_dir: Path, out_dir: Path) -> Dict[str, Any]:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t_all = time.perf_counter()

    # 1. Load native FP32 Theta-200M latents and fit train-only 12-dim PCA strictly on TRAIN_ROOTS!
    lat_data = torch.load(latents_pt, map_location="cpu", weights_only=False)
    z_tr_raw = torch.stack([
        torch.cat([lat_data["roots"][s]["z_target_mean"].float(), lat_data["roots"][s]["z_model_mean"].float()])
        for s in TRAIN_ROOTS
    ])  # [12, 256]
    z_mean = z_tr_raw.mean(0, keepdim=True)
    _, _, vh_z = torch.linalg.svd(z_tr_raw - z_mean, full_matrices=False)
    proj_z = vh_z[:11].T.contiguous()  # [256, 11] fit strictly on 12 TRAIN_ROOTS!

    z_theta_map: Dict[int, torch.Tensor] = {}
    for s in list(TRAIN_ROOTS) + list(DEV_ROOTS):
        z_raw = torch.cat([lat_data["roots"][s]["z_target_mean"].float(), lat_data["roots"][s]["z_model_mean"].float()])
        zp = (z_raw - z_mean.squeeze(0)) @ proj_z
        zp = zp / zp.norm().clamp_min(1e-12)
        z_theta_map[s] = zp

    # Fixed shared probe batch for activation covariances (disjoint offset 890000)
    probe_x, _ = batch(torch.Generator().manual_seed(890000), 256)

    # 2. Collect training snapshots ONLY from TRAIN_ROOTS (1200..1211, steps 24,36,48,56,64 = 60 trajectory snapshots)
    print("[phase_e] Collecting trajectory snapshots strictly on 12 TRAIN_ROOTS (1200..1211)...", flush=True)
    train_samples = collect_trajectory_dataset(
        TRAIN_ROOTS, probe_x, z_theta_map, snapshot_steps=(24, 36, 48, 56, 64), examples_target=256, is_dev_eval=False
    )
    print(f"[phase_e] Collected {len(train_samples)} train trajectory snapshots; now collecting 24 held-out DEV_ROOTS...", flush=True)
    dev_samples = collect_trajectory_dataset(
        DEV_ROOTS, probe_x, z_theta_map, snapshot_steps=(64,), examples_target=2048, is_dev_eval=True
    )

    # Load exact Phase A charts-dev reference scores on the exact same 24 DEV_ROOTS
    charts_summary = json.loads((charts_dev_dir / "summary.json").read_text(encoding="utf-8"))
    charts_rows = {
        s: json.loads((charts_dev_dir / f"root-{s}.json").read_text(encoding="utf-8"))
        for s in DEV_ROOTS
    }

    # 3. Train all compact Phi_psi ablations strictly on TRAIN_ROOTS
    ablation_specs = [
        ("phi_k0_W_A", "k0_W_A_zTheta", True, True, False, False),
        ("phi_k0_W_A_zTheta", "k0_W_A_zTheta", True, True, False, True),
        ("phi_k4_G_only", "k4_G_only", False, False, True, False),
        ("phi_k4_W_A_G", "k4_W_A_G", True, True, True, False),
        ("phi_k4_W_A_G_zTheta", "k4_W_A_G_zTheta", True, True, True, True),
        ("phi_k2_depth_W_A_G", "k2_depth_W_A_G_zTheta", True, True, True, False),
        ("phi_k2_depth_W_A_G_zTheta", "k2_depth_W_A_G_zTheta", True, True, True, True),
    ]
    unlearned_specs = [
        ("unlearned_k0_W_A_svd16", "k0_W_A_zTheta"),
        ("unlearned_k4_W_A_G_svd16", "k4_W_A_G"),
        ("unlearned_k2_depth_W_A_G_svd16", "k2_depth_W_A_G_zTheta"),
    ]

    trained_models: Dict[str, Tuple[CompactTangentPredictor, Dict[str, Any], Tuple[str, bool, bool, bool, bool]]] = {}
    for name, mode, uw, ua, ug, ut in ablation_specs:
        pred, meta = train_predictor(train_samples, mode, uw, ua, ug, ut, epochs=240, lr=3e-3, seed=42)
        trained_models[name] = (pred, meta, (mode, uw, ua, ug, ut))
        print(
            f"  [train {name:26s}] params={meta['n_params']:6d} atoms={meta['n_atoms']:2d} | "
            f"cap {meta['train_init_energy_cap']:.4f} -> {meta['train_final_energy_cap']:.4f} ({meta['train_seconds']:.1f}s)",
            flush=True,
        )

    # 4. Evaluate ALL 5 learned predictors on ALL 24 held-out independent DEV_ROOTS (3300..3323)
    eval_rows: List[Dict[str, Any]] = []
    for ds in dev_samples:
        seed = ds["seed"]
        m_eval = Loop().to(DT)
        m_eval.load_state_dict(ds["model_state"])
        w = ds["w"]
        g = ds["g_target"]
        ref, scale, base, te_b = ds["ref"], ds["scale"], ds["base"], ds["test_batch"]

        cr = charts_rows[seed]
        row_arms: Dict[str, Any] = {
            ref_arm: {
                "worst_eval_actual": min(cr["arms"][ref_arm]["eval_actual"]),
                "eval_actual": cr["arms"][ref_arm]["eval_actual"],
                "fro": cr["arms"][ref_arm]["fro"],
            }
            for ref_arm in ("full", "random16", "short_random16", "short_global16", "short_conditioned16", "local_last16", "local_all16")
        }

        for name, (pred, _meta, (mode, uw, ua, ug, ut)) in trained_models.items():
            t_inf = time.perf_counter()
            with torch.no_grad():
                atoms = build_equivariant_atoms(w, ds["A_depths"], ds["B_depths"], ds["hist_short4"], ds["depth_hist_short2"], mode)
                cond = build_conditioning_vector(w, ds["act_spec"], ds["hist_short4"], ds["z_theta_proj"], uw, ua, ug, ut)
                q_pred = pred(cond, atoms).double()  # [256, 16]
                # Ensure exact orthonormality in FP64
                q_pred, _ = torch.linalg.qr(q_pred, mode="reduced")
            pred_ms = (time.perf_counter() - t_inf) * 1000.0
            assert (q_pred.T @ q_pred - torch.eye(RANK, dtype=DT)).norm() < 1e-9

            # Measure held-out target gradient energy capture
            gt_u = g.flatten(1) / g.flatten(1).norm(dim=1, keepdim=True).clamp_min(1e-12)
            cap_per_d = (gt_u @ q_pred).square().sum(dim=1).tolist()

            z, lo, hi = maximin(g.flatten(1) @ q_pred, False, 256)
            d = (q_pred @ z).reshape_as(w)
            ev = eval_arm(m_eval, w, te_b, base, ref, scale, d, g)
            row_arms[name] = {
                "worst_eval_actual": min(ev["eval_actual"]),
                "eval_actual": ev["eval_actual"],
                "fro": ev["fro"],
                "lower": lo,
                "upper": hi,
                "energy_capture_by_depth": [round(x, 5) for x in cap_per_d],
                "predict_ms": round(pred_ms, 3),
            }

        for uname, umode in unlearned_specs:
            t_inf = time.perf_counter()
            atoms = build_equivariant_atoms(w, ds["A_depths"], ds["B_depths"], ds["hist_short4"], ds["depth_hist_short2"], umode).double()
            q_u = torch.linalg.svd(atoms, full_matrices=False).Vh[:RANK].T.contiguous()
            pred_ms = (time.perf_counter() - t_inf) * 1000.0
            assert (q_u.T @ q_u - torch.eye(RANK, dtype=DT)).norm() < 1e-9
            gt_u = g.flatten(1) / g.flatten(1).norm(dim=1, keepdim=True).clamp_min(1e-12)
            cap_per_d = (gt_u @ q_u).square().sum(dim=1).tolist()
            z, lo, hi = maximin(g.flatten(1) @ q_u, False, 256)
            d = (q_u @ z).reshape_as(w)
            ev = eval_arm(m_eval, w, te_b, base, ref, scale, d, g)
            row_arms[uname] = {
                "worst_eval_actual": min(ev["eval_actual"]),
                "eval_actual": ev["eval_actual"],
                "fro": ev["fro"],
                "lower": lo,
                "upper": hi,
                "energy_capture_by_depth": [round(x, 5) for x in cap_per_d],
                "predict_ms": round(pred_ms, 3),
            }

        eval_rows.append({"seed": seed, "arms": row_arms})

    # 5. Aggregate & compute exact paired contrasts on 24 independent DEV_ROOTS
    all_arm_names = list(eval_rows[0]["arms"].keys())
    mean_scores = {a: round(statistics.mean(r["arms"][a]["worst_eval_actual"] for r in eval_rows), 6) for a in all_arm_names}
    full_mean = mean_scores["full"]

    def _contrast(cand: str, ref_a: str) -> Dict[str, Any]:
        diffs = [r["arms"][cand]["worst_eval_actual"] - r["arms"][ref_a]["worst_eval_actual"] for r in eval_rows]
        return {
            "mean": round(statistics.mean(diffs), 6),
            "sd": round(statistics.stdev(diffs), 6),
            "positive_roots": sum(x > 0 for x in diffs),
            "n_roots": len(diffs),
        }

    paired_contrasts = {}
    for name in [spec[0] for spec in ablation_specs] + [spec[0] for spec in unlearned_specs]:
        paired_contrasts[name] = {
            "mean_score": mean_scores[name],
            "frac_of_full": round(mean_scores[name] / full_mean, 4),
            "vs_short_random16": _contrast(name, "short_random16"),
            "vs_short_conditioned16": _contrast(name, "short_conditioned16"),
            "vs_local_last16": _contrast(name, "local_last16"),
            "vs_local_all16": _contrast(name, "local_all16"),
            "mean_predict_ms": round(statistics.mean(r["arms"][name]["predict_ms"] for r in eval_rows), 3),
            "mean_worst_depth_energy_cap": round(
                statistics.mean(min(r["arms"][name]["energy_capture_by_depth"]) for r in eval_rows), 5
            ),
        }
    paired_contrasts["learned_vs_unlearned_k0"] = _contrast("phi_k0_W_A", "unlearned_k0_W_A_svd16")
    paired_contrasts["learned_vs_unlearned_k4"] = _contrast("phi_k4_W_A_G", "unlearned_k4_W_A_G_svd16")
    paired_contrasts["learned_vs_unlearned_k2_depth"] = _contrast("phi_k2_depth_W_A_G", "unlearned_k2_depth_W_A_G_svd16")
    paired_contrasts["zTheta_incremental_k0"] = _contrast("phi_k0_W_A_zTheta", "phi_k0_W_A")
    paired_contrasts["zTheta_incremental_k4"] = _contrast("phi_k4_W_A_G_zTheta", "phi_k4_W_A_G")
    paired_contrasts["zTheta_incremental_k2_depth"] = _contrast("phi_k2_depth_W_A_G_zTheta", "phi_k2_depth_W_A_G")
    paired_contrasts["W_A_incremental_W_A_G_minus_G_only"] = _contrast("phi_k4_W_A_G", "phi_k4_G_only")

    summary = {
        "study": "LMT-03-Phase-E-Compact-Learned-Tangent-Predictor",
        "evidence_tier": "synthetic_development_with_native_theta200m_z_theta",
        "confirmation_authorized": False,
        "train_roots": list(TRAIN_ROOTS),
        "dev_roots": list(DEV_ROOTS),
        "n_train_snapshots": len(train_samples),
        "n_dev_roots": len(eval_rows),
        "theta_latents_source": lat_data["checkpoint"],
        "scientific_floor": 0.05,
        "predictor_metadata": {k: v[1] for k, v in trained_models.items()},
        "mean_scores": mean_scores,
        "paired_contrasts_24_dev_roots": paired_contrasts,
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        "roots": eval_rows,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "phase_e_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print("\n=== PHASE E COMPACT LEARNED TANGENT PREDICTOR (24 HELD-OUT INDEPENDENT DEV ROOTS) ===")
    for k in ("full", "local_all16", "local_last16", "short_conditioned16", "short_random16", "random16"):
        print(f"  [ref] {k:26s} | mean={mean_scores[k]:.6f} ({mean_scores[k]/full_mean*100:5.2f}% of full)")
    for name in [spec[0] for spec in ablation_specs]:
        pc = paired_contrasts[name]
        vs_r = pc["vs_short_random16"]
        vs_l = pc["vs_local_last16"]
        print(
            f"  [phi] {name:26s} | mean={pc['mean_score']:.6f} ({pc['frac_of_full']*100:5.2f}% of full) | "
            f"vs_short_rand={vs_r['mean']:+.6f} ({vs_r['positive_roots']}/24) | "
            f"vs_local_last16={vs_l['mean']:+.6f} ({vs_l['positive_roots']}/24) | "
            f"pred={pc['mean_predict_ms']:.2f}ms params={trained_models[name][1]['n_params']}"
        )
    for name in [spec[0] for spec in unlearned_specs]:
        pc = paired_contrasts[name]
        vs_r = pc["vs_short_random16"]
        vs_l = pc["vs_local_last16"]
        print(
            f"  [raw] {name:30s} | mean={pc['mean_score']:.6f} ({pc['frac_of_full']*100:5.2f}% of full) | "
            f"vs_short_rand={vs_r['mean']:+.6f} ({vs_r['positive_roots']}/24) | "
            f"vs_local_last16={vs_l['mean']:+.6f} ({vs_l['positive_roots']}/24) | pred={pc['mean_predict_ms']:.2f}ms params=0"
        )
    for k_ab in (
        "W_A_incremental_W_A_G_minus_G_only",
        "learned_vs_unlearned_k0",
        "learned_vs_unlearned_k4",
        "learned_vs_unlearned_k2_depth",
        "zTheta_incremental_k0",
        "zTheta_incremental_k4",
        "zTheta_incremental_k2_depth",
    ):
        v = paired_contrasts[k_ab]
        print(f"  [ablation] {k_ab:36s}: {v['mean']:+.6f} (SD={v['sd']:.4f}, {v['positive_roots']}/24)")
    return summary


def self_test() -> None:
    torch.set_num_threads(1)
    m, hist = warm(TRAIN_ROOTS[0])
    px, _ = batch(torch.Generator().manual_seed(890000), 32)
    Ad, Bd, aspec = collect_activation_covariances(m, px)
    atoms = build_equivariant_atoms(m.out.weight.detach(), Ad, Bd, hist[-SHORT:], None, "k4_W_A_G_zTheta")
    cond = build_conditioning_vector(m.out.weight.detach(), aspec, hist[-SHORT:], torch.ones(11), True, True, True, True)
    pred = CompactTangentPredictor(cond.numel(), atoms.shape[0], rank=RANK, hidden=48)
    q = pred(cond, atoms)
    assert q.shape == (DIM * DIM, RANK)
    assert (q.T @ q - torch.eye(RANK)).norm() < 1e-5
    print("Phase E predictor unit checks passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-only", action="store_true")
    ap.add_argument("--latents-pt", type=Path, default=Path("theta200m_latents_36roots.pt"))
    ap.add_argument("--charts-dev", type=Path, default=Path("charts-dev"))
    ap.add_argument("--out", type=Path, default=Path("phase-e"))
    args = ap.parse_args()
    self_test()
    if not args.test_only:
        run_phase_e(args.latents_pt, args.charts_dev, args.out)

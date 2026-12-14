"""LMT-03 Phase D: Native Theta-200M Anchored Latent Optimization & Pullback-Metric Muon.

Implements anchored latent optimization:
    W_new = W + f_Theta(z - alpha * d_z) - f_Theta(z)
using the exact LMT-01 cached decoder-tangent solver (`H = J^T J + lambda I`, `q_l = J^T g_l`,
reduced depth-space Gram minimax game) on the verified local FP32 Theta-200M checkpoint
(upstream pinned at `c9470aa79ac184383f16e84f5997c61d884c8668`).

Compares all required arms at EXACT matched physical Frobenius weight displacement (0.01):
  1. full_fro_maximin               (Full 256-d Frobenius maximin)
  2. history_pca16                  (All-64 local historical gradient PCA, rank 16)
  3. matched_random16               (Matched random 16-d QR subspace)
  4. theta_latent_euclidean_mean    (Theta latent Euclidean mean, anchored)
  5. theta_latent_euclidean_maximin (Theta latent Euclidean maximin, anchored)
  6. theta_pullback_mean            (Theta pullback-metric mean H^-1 mean(q_l), anchored)
  7. theta_pullback_maximin         (Theta pullback-metric maximin via cached_tangent, anchored)
  8. theta_conditioned_short4       (Theta-latent kNN-3 prior + 4 latest local grads, rank 16)
  9. theta_tangent_short4           (Theta pullback tangents [J x_l] + 4 latest local + Theta kNN prior, rank 16)

Records decoder costs (JVP/VJP/CG/decode counts & wall time), peak RAM/VRAM, reconstruction
relative error, raw vs matched physical displacement, finite-step curvature residual,
unanchored-vs-anchored loss comparison, and per-depth realized loss improvements.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import psutil
import torch

EXPECTED_UPSTREAM = "c9470aa79ac184383f16e84f5997c61d884c8668"
TARGET = "out.weight"


def _setup_paths(theta_src: Optional[Path] = None) -> None:
    repo_research = Path(__file__).resolve().parent.parent
    for sub in ("loop_muon_theta_03", "loop_muon_theta_02", "loop_muon_theta_01"):
        p = str(repo_research / sub)
        if p not in sys.path:
            sys.path.insert(0, p)
    if theta_src is not None:
        ps = str(theta_src / "src")
        if ps not in sys.path:
            sys.path.insert(0, ps)


def load_verified_theta_pipeline(
    theta_src: Path,
    checkpoint: Path,
    manifest: Path,
    lape: Path,
    lape_sha256: str,
    device: str,
):
    head = subprocess.run(
        ["git", "-C", str(theta_src), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", str(theta_src), "status", "--porcelain"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    if head != EXPECTED_UPSTREAM or dirty:
        raise RuntimeError(f"Pinned upstream Theta mismatch: head={head} dirty={dirty!r}")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    _setup_paths(theta_src)

    import theta_preflight
    from safetensors.torch import load_file
    from theta.configuration import ThetaConfig

    ThetaConfig.has_no_defaults_at_init = True
    from theta import WeightSpacePipeline

    theta_preflight.verify_directory(checkpoint, json.loads(manifest.read_text(encoding="utf-8")))
    if theta_preflight.digest(lape) != lape_sha256:
        raise ValueError("LAPE SHA-256 mismatch")

    lape_dict = load_file(str(lape), device="cpu")
    pipe = WeightSpacePipeline.from_pretrained(
        str(checkpoint), local_files_only=True, use_safetensors=True, use_amp=False
    ).to(device)
    pipe.model.eval().requires_grad_(False)
    if next(pipe.model.parameters()).dtype != torch.float32:
        raise ValueError("Phase D requires FP32 native Theta parameters")
    return pipe, lape_dict, head


def match_anchored_physical_dose(
    decode_fn: Callable[[torch.Tensor], torch.Tensor],
    z0: torch.Tensor,
    f0: torch.Tensor,
    dz: torch.Tensor,
    jd: torch.Tensor,
    target_dose: float = 0.01,
    tol: float = 1e-4,
    max_iters: int = 8,
) -> Dict[str, Any]:
    """Scale latent step alpha so anchored physical edit ||f(z0 - alpha*dz) - f(z0)||_F == target_dose."""
    jd_norm = float(jd.norm().item())
    if jd_norm <= 1e-12 or float(dz.norm().item()) <= 1e-12:
        return {
            "alpha": 0.0,
            "delta_w": torch.zeros_like(f0),
            "raw_physical_fro": 0.0,
            "matched_physical_fro": 0.0,
            "finite_step_curvature_residual": 0.0,
            "decode_calls": 0,
            "unanchored_w": f0.clone(),
        }

    # Initial linearized step estimate: ||-alpha0 * jd||_F == target_dose
    alpha0 = target_dose / jd_norm
    decode_calls = 0

    def _eval(a: float) -> Tuple[torch.Tensor, torch.Tensor, float]:
        nonlocal decode_calls
        decode_calls += 1
        with torch.no_grad():
            fa = decode_fn(z0 - a * dz)
            dw = fa - f0
            return fa, dw, float(dw.norm().item())

    fa0, dw0, fro0 = _eval(alpha0)
    # Linearized prediction of Delta W = f(z0 - alpha0 * dz) - f(z0) is (-alpha0 * jd)
    lin_pred = -alpha0 * jd
    curv_res = float((dw0 - lin_pred).norm().item() / max(float(lin_pred.norm().item()), 1e-12))

    if abs(fro0 - target_dose) <= tol:
        return {
            "alpha": alpha0,
            "delta_w": dw0,
            "raw_physical_fro": fro0,
            "matched_physical_fro": fro0,
            "finite_step_curvature_residual": curv_res,
            "decode_calls": decode_calls,
            "unanchored_w": fa0,
        }

    # Bracket & refine via secant/bisection
    lo_a, lo_f = 0.0, 0.0
    hi_a, hi_f = alpha0, fro0
    if fro0 < target_dose:
        lo_a, lo_f = alpha0, fro0
        cur_a = alpha0 * (target_dose / max(fro0, 1e-9)) * 1.15
        for _ in range(3):
            fa_c, dw_c, f_c = _eval(cur_a)
            if f_c >= target_dose:
                hi_a, hi_f = cur_a, f_c
                best_fa, best_dw, best_a, best_f = fa_c, dw_c, cur_a, f_c
                break
            lo_a, lo_f = cur_a, f_c
            best_fa, best_dw, best_a, best_f = fa_c, dw_c, cur_a, f_c
            cur_a *= 2.0
        else:
            return {
                "alpha": best_a,
                "delta_w": best_dw,
                "raw_physical_fro": fro0,
                "matched_physical_fro": best_f,
                "finite_step_curvature_residual": curv_res,
                "decode_calls": decode_calls,
                "unanchored_w": best_fa,
            }
    else:
        best_fa, best_dw, best_a, best_f = fa0, dw0, alpha0, fro0

    for _ in range(max_iters - decode_calls):
        if abs(best_f - target_dose) <= tol:
            break
        # Secant interpolation clipped to [0.15, 0.85] of bracket for guaranteed convergence
        frac = (target_dose - lo_f) / max(hi_f - lo_f, 1e-12)
        frac = min(0.85, max(0.15, frac))
        mid_a = lo_a + frac * (hi_a - lo_a)
        fa_m, dw_m, f_m = _eval(mid_a)
        if abs(f_m - target_dose) < abs(best_f - target_dose):
            best_fa, best_dw, best_a, best_f = fa_m, dw_m, mid_a, f_m
        if f_m < target_dose:
            lo_a, lo_f = mid_a, f_m
        else:
            hi_a, hi_f = mid_a, f_m

    return {
        "alpha": best_a,
        "delta_w": best_dw,
        "raw_physical_fro": fro0,
        "matched_physical_fro": best_f,
        "finite_step_curvature_residual": curv_res,
        "decode_calls": decode_calls,
        "unanchored_w": best_fa,
    }


def cached_pullback_solves(
    decode_fn: Callable[[torch.Tensor], torch.Tensor],
    z0: torch.Tensor,
    gs: torch.Tensor,
    ridge: float = 1e-3,
    cg_steps: int = 10,
    game_steps: int = 512,
) -> Dict[str, Any]:
    """Exact LMT-01 cached decoder-tangent solver returning BOTH pullback-mean and pullback-maximin
    plus Euclidean latent controls, reusing the exact same VJP & CG solves."""
    _setup_paths()
    from tangent import cg

    t0 = time.perf_counter()
    value, vjp_fn = torch.func.vjp(decode_fn, z0)
    jvp_calls = 0
    vjp_calls = 0

    def jvp(v: torch.Tensor) -> torch.Tensor:
        nonlocal jvp_calls
        jvp_calls += 1
        return torch.func.jvp(decode_fn, (z0,), (v,))[1].detach()

    def vjp(u: torch.Tensor) -> torch.Tensor:
        nonlocal vjp_calls
        vjp_calls += 1
        return vjp_fn(u)[0].detach()

    metric_calls = 0

    def metric(v: torch.Tensor) -> torch.Tensor:
        nonlocal metric_calls
        metric_calls += 1
        return vjp(jvp(v)) + ridge * v

    # 1. Exact depth latent gradients q_l = J^T g_l (3 VJP calls)
    q = torch.stack([vjp(g).flatten() for g in gs])  # [3, 2048]
    # 2. Exact CG solves H x_l = q_l (one per depth)
    x = torch.stack([cg(metric, u.reshape_as(z0), steps=cg_steps).flatten() for u in q])
    hx = torch.stack([metric(u.reshape_as(z0)).flatten() for u in x])

    r = q - hx
    cg_rel_res = [float(r[i].norm().item() / max(float(q[i].norm().item()), 1e-12)) for i in range(len(gs))]

    # 3. Exact LMT-01 reduced 3x3 depth-space Gram minimax game
    c = q @ x.T
    s = (x @ hx.T + hx @ x.T) / 2.0
    b = c + c.T - s + (r @ r.T) / ridge
    scale = float(gs.flatten(1).norm(dim=1).max().item())

    eta = math.sqrt(2.0 * math.log(len(gs)) / game_steps) / max(scale, 1e-12)
    logp = torch.zeros(len(gs), dtype=z0.dtype, device=z0.device)
    total = torch.zeros_like(logp)
    best_p, lower, upper = total.clone(), 0.0, float("inf")
    for t in range(1, game_steps + 1):
        p = logp.softmax(0)
        energy = float((p @ s @ p).item())
        upper = min(upper, math.sqrt(max(0.0, float((p @ b @ p).item()))))
        coeff = p / math.sqrt(energy) if energy > 0 else torch.zeros_like(p)
        total += coeff
        avg = total / t
        lo = float((c @ avg).min().item())
        if lo > lower:
            best_p, lower = avg.clone(), lo
        logp -= eta * (c @ coeff)

    dz_pb_max = (best_p @ x).reshape_as(z0)
    jd_pb_max = jvp(dz_pb_max)
    norm_pb_max = math.sqrt(float(jd_pb_max.square().sum().item() + ridge * dz_pb_max.square().sum().item()))
    if norm_pb_max > 1.0:
        dz_pb_max, jd_pb_max = dz_pb_max / norm_pb_max, jd_pb_max / norm_pb_max
    lower_rechecked = float((gs.flatten(1) @ jd_pb_max.flatten()).min().item())

    # 4. Pullback-metric mean direction: H^-1 mean(q_l) == mean(x_l) (linearity of H^-1, zero extra CG!)
    dz_pb_mean = x.mean(0).reshape_as(z0)
    jd_pb_mean = jvp(dz_pb_mean)

    # 5. Depth tangent weight vectors J x_l (3 JVPs — useful for theta_tangent_short4 hybrid chart!)
    jx_list = [jvp(x[i].reshape_as(z0)) for i in range(len(gs))]

    # 6. Latent Euclidean mean & Euclidean maximin (in raw z-space, NO pullback metric H!)
    dz_euc_mean = q.mean(0).reshape_as(z0)
    dz_euc_mean = dz_euc_mean / dz_euc_mean.norm().clamp_min(1e-12)
    jd_euc_mean = jvp(dz_euc_mean)

    from gym import maximin
    dz_euc_max_flat, euc_lo, euc_hi = maximin(q.double(), False, 256)
    dz_euc_max = dz_euc_max_flat.to(dtype=z0.dtype, device=z0.device).reshape_as(z0)
    jd_euc_max = jvp(dz_euc_max)

    return {
        "f0": value.detach(),
        "q": q.detach(),
        "x": x.detach(),
        "jx_list": [t.detach() for t in jx_list],
        "dz_pullback_maximin": dz_pb_max.detach(),
        "jd_pullback_maximin": jd_pb_max.detach(),
        "pullback_lower": lower_rechecked,
        "pullback_upper": upper,
        "dz_pullback_mean": dz_pb_mean.detach(),
        "jd_pullback_mean": jd_pb_mean.detach(),
        "dz_euclidean_mean": dz_euc_mean.detach(),
        "jd_euclidean_mean": jd_euc_mean.detach(),
        "dz_euclidean_maximin": dz_euc_max.detach(),
        "jd_euclidean_maximin": jd_euc_max.detach(),
        "cg_rel_residuals": cg_rel_res,
        "jvp_calls": jvp_calls,
        "vjp_calls": vjp_calls,
        "metric_calls": metric_calls,
        "solver_seconds": round(time.perf_counter() - t0, 3),
    }


def extract_all_36_latents(
    theta_src: Path,
    checkpoint: Path,
    manifest: Path,
    lape: Path,
    lape_sha256: str,
    device: str,
    out_pt: Path,
    num_threads: int = 12,
) -> Dict[str, Any]:
    """Encode all 12 TRAIN_ROOTS + 24 DEV_ROOTS in exact native FP32 Theta-200M (reused by Phase D & Phase E)."""
    if out_pt.is_file():
        print(f"[latents] Loaded cached 36-root FP32 Theta-200M latents from {out_pt}", flush=True)
        return torch.load(out_pt, map_location="cpu", weights_only=False)

    _setup_paths(theta_src)
    from gym import DEV_ROOTS, TRAIN_ROOTS
    from pilot02 import warm
    import theta_preflight

    pipe, lape_dict, head = load_verified_theta_pipeline(theta_src, checkpoint, manifest, lape, lape_sha256, device)
    if device == "cpu":
        torch.set_num_threads(num_threads)

    all_seeds = list(TRAIN_ROOTS) + list(DEV_ROOTS)
    latents_out: Dict[int, Dict[str, Any]] = {}
    t_all = time.perf_counter()
    for idx, seed in enumerate(all_seeds):
        torch.set_num_threads(1)
        model, _ = warm(seed)
        model = model.float().eval()
        if device == "cpu":
            torch.set_num_threads(num_threads)
        t0 = time.perf_counter()
        encoded = pipe.encode(model, lape=lape_dict, batch_size=1)
        enc_s = time.perf_counter() - t0
        windows = pipe.prepare_state(encoded.state_dict, lape_dict)
        window = windows[0]
        full = encoded.latents[0].detach().cpu()  # [2048, 128]
        rows, indices = theta_preflight.select_target(encoded.state_dict, window, TARGET, full)
        z_target = full.index_select(0, rows).clone()  # [16, 128]
        # Valid non-padding token summary across the full checkpoint
        valid_rows = window.mask.any(-1)
        z_model_mean = full[valid_rows].mean(0).clone()  # [128]
        z_target_mean = z_target.mean(0).clone()  # [128]
        latents_out[seed] = {
            "z_target": z_target.half(),       # [16, 128] fp16 for compact cache; Phase D re-encodes FP32 exact!
            "z_target_mean": z_target_mean.float(),
            "z_model_mean": z_model_mean.float(),
            "n_valid_tokens": int(valid_rows.sum().item()),
            "n_target_tokens": int(len(rows)),
            "encode_s": round(enc_s, 3),
        }
        if (idx + 1) % 6 == 0 or idx == 0:
            print(f"  [theta200m encode {idx+1:2d}/{len(all_seeds)}] seed={seed} | {enc_s:.2f}s | target_tok={len(rows)} valid_tok={int(valid_rows.sum().item())}", flush=True)

    payload = {
        "upstream_commit": head,
        "checkpoint": "weightspacelabs/theta-200M@0c0c5ffcf657ee1239c92edbdcfc9d912e87f8b5",
        "lape_sha256": lape_sha256,
        "device": device,
        "dtype": "float32",
        "total_encode_s": round(time.perf_counter() - t_all, 2),
        "roots": latents_out,
    }
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_pt)
    print(f"[latents] Saved 36-root FP32 Theta-200M latents in {payload['total_encode_s']}s -> {out_pt}", flush=True)
    return payload


def run_phase_d(
    theta_src: Path,
    checkpoint: Path,
    manifest: Path,
    lape: Path,
    lape_sha256: str,
    latents_pt: Path,
    out_dir: Path,
    device: str = "cpu",
    n_roots: int = 8,
    ridge: float = 1e-3,
    cg_steps: int = 10,
    examples: int = 2048,
    num_threads: int = 12,
) -> Dict[str, Any]:
    _setup_paths(theta_src)
    from gym import DEV_ROOTS, RANK, SHORT, TRAIN_ROOTS, basis, complete, maximin
    from pilot import DIM, DOSE, DT, batch, losses
    from pilot02 import eval_arm, frame, from_frame, grad, normed, to_frame, warm
    import theta_preflight
    from torch.nn.attention import SDPBackend, sdpa_kernel

    out_dir.mkdir(parents=True, exist_ok=True)
    lat_data = extract_all_36_latents(
        theta_src, checkpoint, manifest, lape, lape_sha256, device, latents_pt, num_threads=num_threads
    )

    # Build Theta-latent prior bank from TRAIN_ROOTS (1200..1211) ONLY
    torch.set_num_threads(1)
    prior_bank = []
    for s in TRAIN_ROOTS:
        m_tr, h_tr = warm(s)
        u_tr, vh_tr = frame(m_tr.out.weight.detach())
        z_vec = lat_data["roots"][s]["z_target"].float().flatten()
        z_vec = z_vec / z_vec.norm().clamp_min(1e-12)
        prior_bank.append((s, z_vec, to_frame(h_tr, u_tr, vh_tr)))

    pipe, lape_dict, head = load_verified_theta_pipeline(theta_src, checkpoint, manifest, lape, lape_sha256, device)
    proc = psutil.Process(os.getpid())
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    target_seeds = list(DEV_ROOTS[:n_roots])
    root_records: List[Dict[str, Any]] = []
    t_all = time.perf_counter()

    for seed in target_seeds:
        rfile = out_dir / f"phase_d_root-{seed}.json"
        if rfile.is_file():
            rec = json.loads(rfile.read_text(encoding="utf-8"))
            root_records.append(rec)
            print(f"[phase_d] Loaded cached root-{seed}", flush=True)
            continue

        t_root = time.perf_counter()
        torch.set_num_threads(1)
        model_f64, hist = warm(seed)
        w64 = model_f64.out.weight.detach().clone()
        u, vh = frame(w64)

        train_b = batch(torch.Generator().manual_seed(seed + 720000), examples)
        test_b = batch(torch.Generator().manual_seed(seed + 730000), examples)
        g64, _ = normed(grad(model_f64, train_b))
        ref64, scale64 = normed(grad(model_f64, test_b))
        with torch.no_grad():
            base64 = losses(model_f64, test_b)

        # Evaluate exact FP64 linear/baseline arms first
        short = basis(hist[-SHORT:], SHORT)
        gen_r = torch.Generator().manual_seed(seed + 710000)
        rand16 = torch.linalg.qr(torch.randn(DIM * DIM, RANK, dtype=DT, generator=gen_r)).Q
        hist_pca16 = basis(hist)

        def _eval_dw(dw64: torch.Tensor) -> Dict[str, Any]:
            """Evaluate an arbitrary physical update W_new = W + dw64 on the exact FP64 test batch."""
            with torch.no_grad():
                w_param = model_f64.out.weight
                w_param.copy_(w64 + dw64)
                after = losses(model_f64, test_b)
                w_param.copy_(w64)
            # Negative dw64 is the descent direction D = -dw / DOSE
            d_eff = -dw64 / DOSE
            dot = lambda a: (a.flatten(1) @ d_eff.flatten()).tolist()
            gains = ((base64 - after) / (DOSE * scale64)).tolist()
            return {
                "estimated_linear": dot(g64),
                "eval_linear": dot(ref64),
                "eval_actual": gains,
                "worst_eval_actual": min(gains),
                "eval_loss_after": after.tolist(),
                "physical_fro": float(dw64.norm().item()),
                "physical_op": float(torch.linalg.matrix_norm(dw64, ord=2).item()),
            }

        arms: Dict[str, Any] = {}
        # 1. Full Frobenius maximin
        d_full, lo_f, hi_f = maximin(g64, False, 256)
        arms["full_fro_maximin"] = {**_eval_dw(-DOSE * d_full), "lower": lo_f, "upper": hi_f}
        # 2. Historical-gradient PCA16
        z_h, lo_h, hi_h = maximin(g64.flatten(1) @ hist_pca16, False, 256)
        arms["history_pca16"] = {**_eval_dw(-DOSE * (hist_pca16 @ z_h).reshape_as(w64)), "lower": lo_h, "upper": hi_h}
        # 3. Matched random16
        z_r, lo_r, hi_r = maximin(g64.flatten(1) @ rand16, False, 256)
        arms["matched_random16"] = {**_eval_dw(-DOSE * (rand16 @ z_r).reshape_as(w64)), "lower": lo_r, "upper": hi_r}

        # Now run NATIVE FP32 Theta-200M encode + cached decoder-tangent solver!
        if device == "cpu":
            torch.set_num_threads(num_threads)
        model_f32 = copy.deepcopy(model_f64).float().eval()
        t_enc0 = time.perf_counter()
        encoded = pipe.encode(model_f32, lape=lape_dict, batch_size=1)
        encode_s = time.perf_counter() - t_enc0

        windows = pipe.prepare_state(encoded.state_dict, lape_dict)
        window = windows[0]
        full_lat = encoded.latents[0].detach().clone().to(device)
        pos = window.pos.detach().clone().unsqueeze(0)
        signals = {k: v.detach().clone().unsqueeze(0) for k, v in window.signals.items()}
        rows, indices = theta_preflight.select_target(encoded.state_dict, window, TARGET, full_lat)

        def decode_tokens(x: torch.Tensor) -> torch.Tensor:
            return pipe.model.decode(x.unsqueeze(0), pos, signals=signals, batch_size=1)[0]

        z0, decode_fn = theta_preflight.target_chart(full_lat, rows, indices, w64.shape, decode_tokens)
        g32 = g64.to(device=device, dtype=torch.float32)

        with sdpa_kernel(SDPBackend.MATH):
            pb = cached_pullback_solves(decode_fn, z0, g32, ridge=ridge, cg_steps=cg_steps, game_steps=512)
            f0 = pb["f0"]
            recon_rel_err = float((f0.cpu().double() - w64).norm().item() / max(float(w64.norm().item()), 1e-12))

            # Evaluate unanchored zero-edit loss (W = f0) to document baseline distortion without anchoring!
            unanch_zero = _eval_dw(f0.cpu().double() - w64)

            # Match physical Frobenius displacement == 0.01 for all 4 Theta anchored latent arms!
            theta_arms_spec = [
                ("theta_latent_euclidean_mean", pb["dz_euclidean_mean"], pb["jd_euclidean_mean"]),
                ("theta_latent_euclidean_maximin", pb["dz_euclidean_maximin"], pb["jd_euclidean_maximin"]),
                ("theta_pullback_mean", pb["dz_pullback_mean"], pb["jd_pullback_mean"]),
                ("theta_pullback_maximin", pb["dz_pullback_maximin"], pb["jd_pullback_maximin"]),
            ]
            total_line_search_decodes = 0
            for aname, dz_a, jd_a in theta_arms_spec:
                t_ls = time.perf_counter()
                matched = match_anchored_physical_dose(decode_fn, z0, f0, dz_a, jd_a, target_dose=DOSE, tol=1e-4, max_iters=8)
                ls_s = time.perf_counter() - t_ls
                total_line_search_decodes += matched["decode_calls"]
                dw64_a = matched["delta_w"].detach().cpu().double()
                ev = _eval_dw(dw64_a)
                # Also record unanchored edit loss W = f(z0 - alpha d) for direct contrast
                unanch_ev = _eval_dw(matched["unanchored_w"].detach().cpu().double() - w64)
                arms[aname] = {
                    **ev,
                    "alpha_matched": matched["alpha"],
                    "raw_tangent_step_physical_fro": matched["raw_physical_fro"],
                    "finite_step_curvature_residual": matched["finite_step_curvature_residual"],
                    "line_search_decode_calls": matched["decode_calls"],
                    "line_search_seconds": round(ls_s, 3),
                    "unanchored_worst_eval_actual": unanch_ev["worst_eval_actual"],
                    "unanchored_eval_loss_after": unanch_ev["eval_loss_after"],
                }
                if aname == "theta_pullback_maximin":
                    arms[aname]["pullback_lower_bound"] = pb["pullback_lower"]
                    arms[aname]["pullback_upper_bound"] = pb["pullback_upper"]

        # 8. Theta-conditioned chart with short-history adaptation (z_Theta kNN-3 retrieval + short4!)
        torch.set_num_threads(1)
        z_tgt_vec = z0.detach().cpu().float().flatten()
        z_tgt_vec = z_tgt_vec / z_tgt_vec.norm().clamp_min(1e-12)
        order_z = sorted(
            range(len(prior_bank)),
            key=lambda i: ((z_tgt_vec - prior_bank[i][1]).norm().item(), i),
        )
        def transport(q: torch.Tensor) -> torch.Tensor:
            return from_frame(q.T.reshape(-1, DIM, DIM), u, vh).reshape(-1, DIM * DIM).T.contiguous()

        theta_z_knn3_q = transport(basis(torch.cat([prior_bank[i][2] for i in order_z[:3]])))
        chart_theta_short = complete(short, theta_z_knn3_q)
        z_ts, lo_ts, hi_ts = maximin(g64.flatten(1) @ chart_theta_short, False, 256)
        arms["theta_conditioned_short4"] = {
            **_eval_dw(-DOSE * (chart_theta_short @ z_ts).reshape_as(w64)),
            "lower": lo_ts,
            "upper": hi_ts,
            "theta_knn3_neighbors": [prior_bank[i][0] for i in order_z[:3]],
        }

        # 9. Theta pullback-tangent + short-history hybrid chart ([short4, J x_1..3] completed with theta_z_knn3!)
        jx_cols = torch.stack([t.detach().cpu().double().flatten() for t in pb["jx_list"]], dim=1)  # [256, 3]
        jx_cols = jx_cols / jx_cols.norm(dim=0, keepdim=True).clamp_min(1e-12)
        chart_tangent_short = complete(torch.cat([short, jx_cols], dim=1), theta_z_knn3_q)
        z_tt, lo_tt, hi_tt = maximin(g64.flatten(1) @ chart_tangent_short, False, 256)
        arms["theta_tangent_short4"] = {
            **_eval_dw(-DOSE * (chart_tangent_short @ z_tt).reshape_as(w64)),
            "lower": lo_tt,
            "upper": hi_tt,
        }

        peak_vram_mib = (torch.cuda.max_memory_allocated() / (1024**2)) if device == "cuda" else 0.0
        rec = {
            "seed": seed,
            "device": device,
            "eval_base": base64.tolist(),
            "eval_scale": scale64.tolist(),
            "reconstruction_relative_error": round(recon_rel_err, 6),
            "unanchored_zero_edit_loss": unanch_zero["eval_loss_after"],
            "unanchored_zero_edit_worst_gain": round(unanch_zero["worst_eval_actual"], 6),
            "theta_costs": {
                "encode_seconds": round(encode_s, 3),
                "tangent_solver_seconds": pb["solver_seconds"],
                "jvp_calls": pb["jvp_calls"],
                "vjp_calls": pb["vjp_calls"],
                "metric_calls": pb["metric_calls"],
                "line_search_decode_calls": total_line_search_decodes,
                "cg_rel_residuals": [round(x, 6) for x in pb["cg_rel_residuals"]],
                "root_total_seconds": round(time.perf_counter() - t_root, 2),
                "rss_mib": round(proc.memory_info().rss / (1024**2), 2),
                "peak_cuda_vram_mib": round(peak_vram_mib, 2),
            },
            "arms": arms,
        }
        rfile.write_text(json.dumps(rec, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        root_records.append(rec)
        print(
            f"[phase_d root-{seed}] {rec['theta_costs']['root_total_seconds']:.1f}s | recon={recon_rel_err:.3f} | "
            f"full={arms['full_fro_maximin']['worst_eval_actual']:.4f} "
            f"hist={arms['history_pca16']['worst_eval_actual']:.4f} "
            f"rand={arms['matched_random16']['worst_eval_actual']:.4f} | "
            f"euc_m={arms['theta_latent_euclidean_mean']['worst_eval_actual']:.4f} "
            f"pb_m={arms['theta_pullback_mean']['worst_eval_actual']:.4f} "
            f"pb_max={arms['theta_pullback_maximin']['worst_eval_actual']:.4f} "
            f"th_s4={arms['theta_conditioned_short4']['worst_eval_actual']:.4f} "
            f"th_tan={arms['theta_tangent_short4']['worst_eval_actual']:.4f}",
            flush=True,
        )

    arm_names = list(root_records[0]["arms"].keys())
    mean_scores = {a: round(statistics.mean(r["arms"][a]["worst_eval_actual"] for r in root_records), 6) for a in arm_names}
    sd_scores = {
        a: (round(statistics.stdev(r["arms"][a]["worst_eval_actual"] for r in root_records), 6) if len(root_records) > 1 else None)
        for a in arm_names
    }
    mean_curv = {
        a: round(statistics.mean(r["arms"][a]["finite_step_curvature_residual"] for r in root_records), 6)
        for a in ("theta_latent_euclidean_mean", "theta_latent_euclidean_maximin", "theta_pullback_mean", "theta_pullback_maximin")
    }
    mean_fro = {
        a: round(statistics.mean(r["arms"][a]["physical_fro"] for r in root_records), 6)
        for a in arm_names
    }

    def _pair(cand: str, ref: str) -> Dict[str, Any]:
        diffs = [r["arms"][cand]["worst_eval_actual"] - r["arms"][ref]["worst_eval_actual"] for r in root_records]
        return {
            "mean": round(statistics.mean(diffs), 6),
            "sd": round(statistics.stdev(diffs), 6) if len(diffs) > 1 else None,
            "positive_roots": sum(x > 0 for x in diffs),
            "n_roots": len(diffs),
        }

    summary = {
        "study": "LMT-03-Phase-D-Native-Theta-Guided-Muon",
        "evidence_tier": "native_theta200m_fp32_development_pilot",
        "confirmation_authorized": False,
        "upstream_commit": head,
        "checkpoint": "weightspacelabs/theta-200M@0c0c5ffcf657ee1239c92edbdcfc9d912e87f8b5",
        "lape_sha256": lape_sha256,
        "device": device,
        "dtype": "float32",
        "ridge": ridge,
        "cg_steps": cg_steps,
        "target_dose": DOSE,
        "n_roots": len(root_records),
        "roots": [r["seed"] for r in root_records],
        "mean_scores": mean_scores,
        "sd_scores": sd_scores,
        "mean_physical_fro": mean_fro,
        "mean_finite_step_curvature_residual": mean_curv,
        "mean_reconstruction_relative_error": round(statistics.mean(r["reconstruction_relative_error"] for r in root_records), 6),
        "mean_unanchored_zero_edit_worst_gain": round(statistics.mean(r["unanchored_zero_edit_worst_gain"] for r in root_records), 6),
        "paired_contrasts": {
            "pb_maximin_vs_pb_mean": _pair("theta_pullback_maximin", "theta_pullback_mean"),
            "pb_maximin_vs_euc_maximin": _pair("theta_pullback_maximin", "theta_latent_euclidean_maximin"),
            "pb_maximin_vs_euc_mean": _pair("theta_pullback_maximin", "theta_latent_euclidean_mean"),
            "pb_maximin_vs_random16": _pair("theta_pullback_maximin", "matched_random16"),
            "pb_maximin_vs_history_pca16": _pair("theta_pullback_maximin", "history_pca16"),
            "pb_maximin_vs_full_fro": _pair("theta_pullback_maximin", "full_fro_maximin"),
            "theta_short4_vs_random16": _pair("theta_conditioned_short4", "matched_random16"),
            "theta_tangent_short4_vs_history_pca16": _pair("theta_tangent_short4", "history_pca16"),
            "theta_tangent_short4_vs_theta_short4": _pair("theta_tangent_short4", "theta_conditioned_short4"),
        },
        "mean_root_costs": {
            "encode_seconds": round(statistics.mean(r["theta_costs"]["encode_seconds"] for r in root_records), 3),
            "tangent_solver_seconds": round(statistics.mean(r["theta_costs"]["tangent_solver_seconds"] for r in root_records), 3),
            "root_total_seconds": round(statistics.mean(r["theta_costs"]["root_total_seconds"] for r in root_records), 2),
            "jvp_calls": round(statistics.mean(r["theta_costs"]["jvp_calls"] for r in root_records), 1),
            "vjp_calls": round(statistics.mean(r["theta_costs"]["vjp_calls"] for r in root_records), 1),
            "metric_calls": round(statistics.mean(r["theta_costs"]["metric_calls"] for r in root_records), 1),
            "line_search_decode_calls": round(statistics.mean(r["theta_costs"]["line_search_decode_calls"] for r in root_records), 1),
            "max_rss_mib": round(max(r["theta_costs"]["rss_mib"] for r in root_records), 2),
            "max_cuda_vram_mib": round(max(r["theta_costs"]["peak_cuda_vram_mib"] for r in root_records), 2),
        },
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    (out_dir / "phase_d_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("\n=== PHASE D NATIVE THETA-200M SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return summary


def self_test() -> None:
    """Synthetic self-test of anchored physical-dose matching and cached pullback solver."""
    _setup_paths()
    z0 = torch.tensor([0.3, -0.2, 0.5, 0.1], dtype=torch.float64)
    A = torch.tensor([[1.0, 2.0, 0.0, 0.5], [0.0, 1.0, 1.0, -0.3], [1.0, 0.0, -1.0, 0.4]], dtype=torch.float64)
    decode_fn = lambda z: torch.sin(A @ z)
    gs = torch.tensor([[1.0, -0.2, 0.3], [0.2, 1.0, -0.3], [-0.1, 0.4, 0.9]], dtype=torch.float64)
    pb = cached_pullback_solves(decode_fn, z0, gs, ridge=0.05, cg_steps=12, game_steps=256)
    assert pb["pullback_lower"] <= pb["pullback_upper"] + 1e-8
    assert max(pb["cg_rel_residuals"]) < 1e-6
    m = match_anchored_physical_dose(decode_fn, z0, pb["f0"], pb["dz_pullback_maximin"], pb["jd_pullback_maximin"], target_dose=0.01, tol=1e-5)
    assert abs(m["matched_physical_fro"] - 0.01) <= 1e-5, m["matched_physical_fro"]
    print("Phase D synthetic anchored solver & dose-matching checks passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-only", action="store_true")
    ap.add_argument("--encode-only", action="store_true")
    ap.add_argument("--theta-src", type=Path)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--lape", type=Path)
    ap.add_argument("--lape-sha256")
    ap.add_argument("--latents-pt", type=Path, default=Path("theta200m_latents_36roots.pt"))
    ap.add_argument("--out", type=Path, default=Path("phase-d"))
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--n-roots", type=int, default=8)
    ap.add_argument("--ridge", type=float, default=1e-3)
    ap.add_argument("--cg-steps", type=int, default=10)
    ap.add_argument("--num-threads", type=int, default=12)
    args = ap.parse_args()
    self_test()
    if args.test_only:
        sys.exit(0)
    if args.encode_only:
        extract_all_36_latents(
            args.theta_src, args.checkpoint, args.manifest, args.lape, args.lape_sha256,
            args.device, args.latents_pt, num_threads=args.num_threads,
        )
        sys.exit(0)
    run_phase_d(
        args.theta_src, args.checkpoint, args.manifest, args.lape, args.lape_sha256,
        args.latents_pt, args.out, device=args.device, n_roots=args.n_roots,
        ridge=args.ridge, cg_steps=args.cg_steps, num_threads=args.num_threads,
    )

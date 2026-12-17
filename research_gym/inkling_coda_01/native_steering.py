"""Phase 2: Native-continuation factored steering, Jacobian echo-nullspace projection,
Run-On adapters, and `mlp_in` post-bank-mix comparison on `mini_inkling`.

Evidence class: `trained_mini_inkling_topology_control` (strictly distinct from
pretrained `thinkingmachines/Inkling-2-Mini`).

Directly addresses Phase 1's two central findings:
  1. Intermediate-supervised `coda_compatible_translator` rotated states off the native
     manifold (`5.2%` transfer vs `94.8%` for `raw_donor_delta` at matched dose `14.0`).
  2. Unfactored `raw_donor_delta` achieved `94.8%` transfer at natural scale (`dose=14.0`)
     but inflicted `-57.8 pp` collateral damage on unrelated `QUERY_ECHO_START`.

Fits all subspaces and adapters STRICTLY on disjoint `fit` roots (`mod10` + `echo`),
sweeps natural-fraction SWL01 postcast doses `{0.25, 0.50, 0.75, 1.00}` on `dev`
across both `v41_act_in` and `v42_coda_in_mix` (`mlp_in`), locks ONE candidate/site/dose,
and evaluates on the fresh 96-root `calibration_mod10_96` split (`>= 59` qualified roots)
for full EvalMath 95/95 nonparametric sham calibration and FSI-01 testing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from dose_calibration import calibrated, check_dose_tolerance, delivered_l2
from gym import ALPHABET, ARMS, digest, require, summarize, validate_oracle
from mini_inkling import MiniInklingModel, TOK_QUERY_ECHO_START, TOK_QUERY_FINAL, encode_root_case
from readout_suite import DIGIT_IDS, load_mini_inkling


def _forward_from_site(
    model: MiniInklingModel,
    input_ids: torch.Tensor,
    site: str,
    edit_fn=None,
) -> dict:
    """Run exact 48-visit forward with differentiable/inference hook at `v41_act_in` or `v42_coda_in_mix`.

    - `v41_act_in`: pre-layer residual state entering visit 41 (layer 17, pass 2).
    - `v42_coda_in_mix`: post-`BankMixer` depth-attention mixed state (`mlp_in` analogue)
      entering coda layer 18 (visit 42) right before attention RMSNorm.
    """
    if site == "v41_act_in":
        return model.forward_with_trace(input_ids, capture_visits=(41,), edit_visit=41, edit_fn=edit_fn)

    require(site == "v42_coda_in_mix", f"unsupported site: {site}")
    B, T = input_ids.shape
    device = input_ids.device
    pos = torch.arange(T, device=device).unsqueeze(0)
    state = model.embed(input_ids) + model.pos_embed(pos)
    mask = model._causal_mask(T, device)
    bank = state.new_empty((B, T, 0, model.config.hidden_size))
    prev_pass_msg = None

    c = model.config
    schedule = (
        [(i, 0) for i in range(c.loop_layer_index_start)]
        + [(i, p) for p in range(c.loop_num_passes) for i in range(c.loop_layer_index_start, c.loop_layer_index_end)]
        + [(i, 0) for i in range(c.loop_layer_index_end, c.num_hidden_layers)]
    )
    prewrite_mix = None
    postwrite_mix = None
    captured = {}

    for visit, (layer_idx, pass_idx) in enumerate(schedule):
        layer = model.layers[layer_idx]
        msg = prev_pass_msg if (layer.is_core and pass_idx > 0) else None
        if visit == 42:
            # Exact post-BankMixer input (`mlp_in` analogue at coda entry layer 18)
            mixed, _ = layer.input_mix(bank, state)
            prewrite_mix = mixed.detach().clone()
            captured[42] = mixed.detach().clone()
            if edit_fn is not None:
                mixed = edit_fn(mixed, bank)
                postwrite_mix = mixed.detach().clone()
            # Residual skip uses edited mixed delta added to state so edit propagates identically
            # into BOTH attention/MLP and coda residual stream!
            delta = mixed - prewrite_mix.to(dtype=mixed.dtype)
            h = layer.attn_norm(mixed)
            q = layer.q_proj(h).view(B, T, layer.num_heads, layer.head_dim).transpose(1, 2)
            k = layer.k_proj(h).view(B, T, layer.num_heads, layer.head_dim).transpose(1, 2)
            v = layer.v_proj(h).view(B, T, layer.num_heads, layer.head_dim).transpose(1, 2)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            out = out.transpose(1, 2).contiguous().view(B, T, layer.hidden_size)
            resid = (state + delta) + layer.o_proj(out)
            m = layer.mlp_norm(resid)
            a, b = layer.mlp_up(m).chunk(2, dim=-1)
            updated = resid + layer.mlp_down(F.silu(a) * b)
        else:
            updated = layer(state, bank, messages=msg, causal_mask=mask)
        if layer.is_block_boundary:
            bank = torch.cat((bank, state.unsqueeze(-2)), dim=-2)
            if layer_idx == c.loop_layer_index_end - 1:
                prev_pass_msg = updated
        state = updated

    head_in, final_weights = model.final_input(bank, state)
    raw_logits = model.lm_head(model.norm(head_in))
    cap = c.final_logit_softcapping
    logits = torch.tanh(raw_logits / cap) * cap if cap else raw_logits
    return {
        "logits": logits,
        "raw_logits": raw_logits,
        "captured_states": captured,
        "prewrite_state": prewrite_mix,
        "postwrite_state": postwrite_mix,
    }


def _site_visit(site: str) -> int:
    return 41 if site == "v41_act_in" else 42


def _capture_site_jacobian(
    model: MiniInklingModel,
    seq: list[int],
    site: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact analytic 10 x D Jacobian d(logits[0..9]) / d(h_last) at `site` (FP32)."""
    x = torch.tensor([seq], dtype=torch.long, device=device)
    model_dtype = next(model.parameters()).dtype
    h_ref = {}

    with torch.no_grad():
        tr0 = _forward_from_site(model, x, site)
        base_h = tr0["captured_states"][_site_visit(site)][0, -1].float().detach().clone()

    # Use float32 delta leaf so autograd computes exact Jacobian even when weights are BF16
    delta = torch.zeros_like(base_h, dtype=torch.float32, requires_grad=True)

    def _inject(st, bk):
        out = st.clone()
        out[0, -1] = (st[0, -1].float() + delta).to(model_dtype)
        return out

    tr = _forward_from_site(model, x, site, edit_fn=_inject)
    logits10 = tr["logits"][0, -1, :10].float()
    jac_rows = []
    for c_idx in range(10):
        g = torch.autograd.grad(logits10[c_idx], delta, retain_graph=(c_idx < 9))[0]
        jac_rows.append(g.detach().cpu())
    return base_h.cpu(), torch.stack(jac_rows, dim=0)  # [D], [10, D]


def _orthonormal_top_r(mat: torch.Tensor, rank: int) -> torch.Tensor:
    """Return [D, eff_r] orthonormal right singular basis of mat [M, D]."""
    _, _, vh = torch.linalg.svd(mat.double(), full_matrices=False)
    eff_r = min(rank, vh.shape[0], vh.shape[1])
    return vh[:eff_r].T.float().contiguous()


def _principal_angles_deg(U: torch.Tensor, V: torch.Tensor) -> dict:
    """Exact principal angles (degrees) & subspace overlap between orthonormal bases U, V."""
    s = torch.linalg.svdvals(U.double().T @ V.double()).clamp(0.0, 1.0)
    ang = torch.rad2deg(torch.acos(s)).tolist()
    return {
        "rank_u": int(U.shape[1]),
        "rank_v": int(V.shape[1]),
        "min_angle_deg": round(float(min(ang)), 2),
        "median_angle_deg": round(float(np.median(ang)), 2),
        "mean_angle_deg": round(float(np.mean(ang)), 2),
        "max_angle_deg": round(float(max(ang)), 2),
        "mean_cos_sq_overlap": round(float((s ** 2).mean().item()), 4),
    }


def _fit_runon_native_adapter(
    model: MiniInklingModel,
    fit_roots: list[dict],
    site: str,
    rank: int = 16,
    echo_kl_weight: float = 0.0,
    steps: int = 160,
    seed: int = 20261217,
) -> dict:
    """Fit RMS-normalized rank-r Run-On adapter through frozen downstream layers + native coda.

    Minimizes native final-digit cross-entropy on `fit` mod10 roots (+ optional KL preservation
    penalty on `fit` QUERY_ECHO_START prompts when `echo_kl_weight > 0`).
    """
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    D = model.config.hidden_size
    torch.manual_seed(seed)

    # Pre-capture clean sequences and echo clean log-probs on fit mod10 roots
    fin_items = []
    echo_items = []
    with torch.no_grad():
        for r in fit_roots:
            if r["family"] != "mod10":
                continue
            for role in ("recipient", "donor"):
                c = r["cases"][role]
                xf = torch.tensor([encode_root_case("mod10", r["structure"], c["start"], TOK_QUERY_FINAL)], device=dev)
                fin_items.append((xf, int(c["final"])))
                if echo_kl_weight > 0.0:
                    xe = torch.tensor([encode_root_case("mod10", r["structure"], c["start"], TOK_QUERY_ECHO_START)], device=dev)
                    tr_e = _forward_from_site(model, xe, site)
                    echo_items.append((xe, tr_e["logits"][0, -1, :10].float().log_softmax(-1).detach()))

    # Batch all fit mod10 cases (constant seq len = 10 -> 1 single fast batched forward per step!)
    xf_all = torch.cat([t[0] for t in fin_items], dim=0)
    yf_all = torch.tensor([t[1] for t in fin_items], dtype=torch.long, device=dev)
    if echo_kl_weight > 0.0:
        xe_all = torch.cat([t[0] for t in echo_items], dim=0)
        pe_all = torch.stack([t[1] for t in echo_items], dim=0).exp()  # clean probs [N, 10]

    L = torch.nn.Parameter(torch.randn(D, rank, device=dev) * 0.02)
    R = torch.nn.Parameter(torch.zeros(rank, D, device=dev))
    opt = torch.optim.Adam([L, R], lr=0.02, weight_decay=1e-4)

    def _adapter_edit(st, bk):
        h = st[:, -1, :].float()
        rms = h.square().mean(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
        u = h / rms
        edited = rms * (u + (u @ L) @ R)
        out = st.clone()
        out[:, -1, :] = edited.to(dtype)
        return out

    # Also train to map recipient -> donor final digit when given donor displacement delta!
    # Build paired (recip_seq, donor_h, recip_h, donor_final) from fit mod10 roots
    pair_x, pair_dh, pair_rh, pair_dfin = [], [], [], []
    with torch.no_grad():
        tr_all = _forward_from_site(model, xf_all, site)
        h_all = tr_all["captured_states"][_site_visit(site)][:, -1, :].float().detach()
    for i in range(0, len(fin_items), 2):
        # i = recipient, i+1 = donor
        pair_x.append(xf_all[i : i + 1])
        pair_rh.append(h_all[i])
        pair_dh.append(h_all[i + 1])
        pair_dfin.append(yf_all[i + 1])
    px_t = torch.cat(pair_x, dim=0)
    prh_t = torch.stack(pair_rh, dim=0)
    pdh_t = torch.stack(pair_dh, dim=0)
    pdf_t = torch.stack(pair_dfin, dim=0)
    raw_delta_t = pdh_t - prh_t

    for _ in range(steps):
        opt.zero_grad()
        # Steer recipient state with rank-r RMS-normalized adapter applied to donor-recipient delta
        rms_d = pdh_t.square().mean(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
        rms_r = prh_t.square().mean(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
        # Low-rank projection of donor delta: d_steer = (raw_delta @ L) @ R
        # Apply directly at natural scale on recipient to optimize native donor transfer!
        d_steer = (raw_delta_t @ L) @ R

        def _steer_rec(st, bk):
            out = st.clone()
            out[:, -1, :] = (st[:, -1, :].float() + d_steer).to(dtype)
            return out

        logits_s = _forward_from_site(model, px_t, site, edit_fn=_steer_rec)["logits"][:, -1, :10].float()
        loss = F.cross_entropy(logits_s, pdf_t)

        if echo_kl_weight > 0.0:
            # Apply the EXACT SAME steering deltas to unrelated recipient echo prompts and penalize KL!
            xe_rec = xe_all[0::2]
            pe_rec = pe_all[0::2]
            logits_e = _forward_from_site(model, xe_rec, site, edit_fn=_steer_rec)["logits"][:, -1, :10].float()
            kl = F.kl_div(logits_e.log_softmax(-1), pe_rec, reduction="batchmean")
            loss = loss + echo_kl_weight * kl

        loss.backward()
        opt.step()

    return {
        "L": L.detach().cpu(),
        "R": R.detach().cpu(),
        "rank": rank,
        "echo_kl_weight": echo_kl_weight,
        "final_loss": round(float(loss.item()), 5),
    }


def fit_native_steering_artifacts(
    model: MiniInklingModel,
    fit_oracle: dict,
    sites: tuple[str, ...] = ("v41_act_in", "v42_coda_in_mix"),
    rank: int = 16,
    seed: int = 20261217,
    runon_steps: int = 180,
) -> tuple[dict, dict]:
    """Fit all native-continuation factored steering subspaces strictly on disjoint `fit` roots."""
    dev = next(model.parameters()).device
    D = model.config.hidden_size
    fit_mod10 = [r for r in fit_oracle["roots"] if r["family"] == "mod10"]
    require(len(fit_mod10) >= 16, "need fit mod10 roots")

    artifacts = {}
    geometry_summary = {}

    for site in sites:
        t0 = time.monotonic()
        jac_fin_list = []
        jac_echo_list = []
        deltas = []
        h_norms = []
        for r in fit_mod10:
            rc, dc = r["cases"]["recipient"], r["cases"]["donor"]
            sf_r = encode_root_case("mod10", r["structure"], rc["start"], TOK_QUERY_FINAL)
            sf_d = encode_root_case("mod10", r["structure"], dc["start"], TOK_QUERY_FINAL)
            se_r = encode_root_case("mod10", r["structure"], rc["start"], TOK_QUERY_ECHO_START)
            se_d = encode_root_case("mod10", r["structure"], dc["start"], TOK_QUERY_ECHO_START)

            hr, jr = _capture_site_jacobian(model, sf_r, site, dev)
            hd, jd = _capture_site_jacobian(model, sf_d, site, dev)
            _, jer = _capture_site_jacobian(model, se_r, site, dev)
            _, jed = _capture_site_jacobian(model, se_d, site, dev)

            jac_fin_list.extend([jr, jd])
            jac_echo_list.extend([jer, jed])
            deltas.append(hd - hr)
            h_norms.extend([float(hr.norm()), float(hd.norm())])

        J_fin = torch.cat(jac_fin_list, dim=0)    # [10*2*N, D]
        J_echo = torch.cat(jac_echo_list, dim=0)  # [10*2*N, D]
        D_mat = torch.stack(deltas, dim=0)        # [N, D]
        delta_norms = sorted(float(d.norm()) for d in deltas)
        median_delta_norm = float(np.median(delta_norms))

        # Singular spectra & subspace bases
        sv_fin = torch.linalg.svdvals(J_fin.double())
        sv_echo = torch.linalg.svdvals(J_echo.double())
        e_fin = (sv_fin ** 2) / (sv_fin ** 2).sum()
        e_echo = (sv_echo ** 2) / (sv_echo ** 2).sum()

        U_fin_r = _orthonormal_top_r(J_fin, rank)
        U_echo_r = _orthonormal_top_r(J_echo, rank)
        U_pca_r = _orthonormal_top_r(D_mat, rank)

        # Choose echo nullspace rank k_echo capturing >= 95% of J_echo Frobenius energy (clamped 8..32)
        cum_echo = torch.cumsum(e_echo, dim=0)
        k_echo_95 = int((cum_echo < 0.95).sum().item()) + 1
        k_echo_95 = max(8, min(32, k_echo_95))
        U_echo_null = _orthonormal_top_r(J_echo, k_echo_95)
        P_echo_null = torch.eye(D, dtype=torch.float32) - (U_echo_null @ U_echo_null.T)

        # BPD/CATLOOP quotient-factored native Jacobian basis: SVD of J_fin @ P_echo_null
        J_fin_proj = J_fin @ P_echo_null
        U_bpd_quotient_r = _orthonormal_top_r(J_fin_proj, rank)
        # Re-orthogonalize against U_echo_null for numerical precision (< 1e-6 leak)
        U_bpd_quotient_r = U_bpd_quotient_r - U_echo_null @ (U_echo_null.T @ U_bpd_quotient_r)
        U_bpd_quotient_r, _ = torch.linalg.qr(U_bpd_quotient_r)
        U_bpd_quotient_r = U_bpd_quotient_r[:, :rank].contiguous()

        # Matched-rank Haar random orthonormal subspace control
        g = torch.Generator().manual_seed(seed + (101 if site == "v41_act_in" else 202))
        U_rand_r, _ = torch.linalg.qr(torch.randn(D, rank, generator=g))
        U_rand_r = U_rand_r[:, :rank].contiguous()

        # Run-On native continuation adapters (pure native + echo-KL factored)
        runon_native = _fit_runon_native_adapter(model, fit_mod10, site, rank=rank, echo_kl_weight=0.0, steps=runon_steps, seed=seed)
        runon_factored = _fit_runon_native_adapter(model, fit_mod10, site, rank=rank, echo_kl_weight=4.0, steps=runon_steps, seed=seed + 1)

        # Measure energy fraction of fit donor-recipient deltas retained by each projector
        def _retained_energy(B: torch.Tensor) -> float:
            proj = (D_mat @ B) @ B.T
            return round(float((proj.square().sum() / D_mat.square().sum()).item()), 4)

        artifacts[site] = {
            "median_delta_norm": median_delta_norm,
            "rank": rank,
            "k_echo_95": k_echo_95,
            "U_fin_r": U_fin_r,
            "U_echo_null": U_echo_null,
            "P_echo_null": P_echo_null,
            "U_bpd_quotient_r": U_bpd_quotient_r,
            "U_pca_r": U_pca_r,
            "U_rand_r": U_rand_r,
            "runon_native": runon_native,
            "runon_factored": runon_factored,
        }
        geometry_summary[site] = {
            "fit_mod10_roots": len(fit_mod10),
            "median_h_norm": round(float(np.median(h_norms)), 3),
            "median_delta_norm": round(median_delta_norm, 3),
            "min_delta_norm": round(delta_norms[0], 3),
            "max_delta_norm": round(delta_norms[-1], 3),
            "J_fin_top9_energy_frac": round(float(e_fin[:9].sum().item()), 4),
            "J_fin_top16_energy_frac": round(float(e_fin[:16].sum().item()), 4),
            "J_echo_top9_energy_frac": round(float(e_echo[:9].sum().item()), 4),
            "J_echo_k95_rank": k_echo_95,
            "principal_angles_Jfin_vs_Jecho": _principal_angles_deg(U_fin_r, U_echo_r),
            "principal_angles_Ubpd_vs_Jecho": _principal_angles_deg(U_bpd_quotient_r, U_echo_null),
            "fit_delta_energy_retained": {
                "jacobian_native_r16": _retained_energy(U_fin_r),
                "bpd_jacobian_echo_nullspace_r16": _retained_energy(U_bpd_quotient_r),
                "bpd_raw_echo_nullspace": round(float(((D_mat @ P_echo_null).square().sum() / D_mat.square().sum()).item()), 4),
                "pca_native_r16": _retained_energy(U_pca_r),
                "random_subspace_r16": _retained_energy(U_rand_r),
            },
            "runon_native_loss": runon_native["final_loss"],
            "runon_factored_loss": runon_factored["final_loss"],
            "fit_elapsed_s": round(time.monotonic() - t0, 2),
        }
        print(
            f"[native_steering] Fit {site} in {geometry_summary[site]['fit_elapsed_s']}s: "
            f"med||Δ||={median_delta_norm:.2f}, k_echo95={k_echo_95}, "
            f"angle(J_fin,J_echo)={geometry_summary[site]['principal_angles_Jfin_vs_Jecho']['median_angle_deg']}° "
            f"(overlap={geometry_summary[site]['principal_angles_Jfin_vs_Jecho']['mean_cos_sq_overlap']})",
            flush=True,
        )
    return artifacts, geometry_summary


def compute_steering_direction(
    method: str,
    raw_delta: torch.Tensor,
    site_art: dict,
    dev: torch.device,
) -> torch.Tensor:
    """Compute unnormalized steering vector for `method` given clean `raw_delta = h_donor - h_recip`."""
    d = raw_delta.float().to(dev)
    if method == "raw_donor_delta":
        return d
    if method == "jacobian_native_r16":
        U = site_art["U_fin_r"].to(dev)
        return U @ (U.T @ d)
    if method == "bpd_jacobian_echo_nullspace_r16":
        U = site_art["U_bpd_quotient_r"].to(dev)
        return U @ (U.T @ d)
    if method == "bpd_raw_echo_nullspace":
        P = site_art["P_echo_null"].to(dev)
        return P @ d
    if method == "pca_native_r16":
        U = site_art["U_pca_r"].to(dev)
        return U @ (U.T @ d)
    if method == "random_subspace_r16":
        U = site_art["U_rand_r"].to(dev)
        return U @ (U.T @ d)
    if method == "runon_native_r16":
        ad = site_art["runon_native"]
        return (d @ ad["L"].to(dev)) @ ad["R"].to(dev)
    if method == "runon_factored_r16":
        ad = site_art["runon_factored"]
        return (d @ ad["L"].to(dev)) @ ad["R"].to(dev)
    raise ValueError(f"unknown steering method: {method}")


ALL_METHODS = (
    "raw_donor_delta",
    "jacobian_native_r16",
    "bpd_jacobian_echo_nullspace_r16",
    "bpd_raw_echo_nullspace",
    "runon_native_r16",
    "runon_factored_r16",
    "pca_native_r16",
    "random_subspace_r16",
)


@torch.inference_mode()
def evaluate_steering_sweep(
    model: MiniInklingModel,
    artifacts: dict,
    oracle: dict,
    sites: tuple[str, ...] = ("v41_act_in", "v42_coda_in_mix"),
    dose_fractions: tuple[float, ...] = (0.25, 0.50, 0.75, 1.00),
    methods: tuple[str, ...] = ALL_METHODS,
    seed: int = 20261217,
) -> dict:
    """Evaluate all methods across sites & natural-fraction doses on `dev` (target + echo specificity)."""
    dev = next(model.parameters()).device
    roots = [r for r in oracle["roots"] if r["family"] == "mod10"]
    rng = np.random.default_rng(seed)

    results = {}
    for site in sites:
        site_art = artifacts[site]
        med_norm = site_art["median_delta_norm"]
        sv = _site_visit(site)

        # Pre-capture clean recipient, donor, and echo baselines once per site
        cached = []
        for r in roots:
            rc, dc = r["cases"]["recipient"], r["cases"]["donor"]
            xr = torch.tensor([encode_root_case("mod10", r["structure"], rc["start"], TOK_QUERY_FINAL)], device=dev)
            xd = torch.tensor([encode_root_case("mod10", r["structure"], dc["start"], TOK_QUERY_FINAL)], device=dev)
            xe = torch.tensor([encode_root_case("mod10", r["structure"], rc["start"], TOK_QUERY_ECHO_START)], device=dev)
            tr_r = _forward_from_site(model, xr, site)
            tr_d = _forward_from_site(model, xd, site)
            tr_e = _forward_from_site(model, xe, site)

            hr = tr_r["captured_states"][sv][0, -1].float()
            hd = tr_d["captured_states"][sv][0, -1].float()
            clean_ok = int(int(tr_r["logits"][0, -1, :10].argmax()) == int(rc["final"]))
            donor_ok = int(int(tr_d["logits"][0, -1, :10].argmax()) == int(dc["final"]))
            echo_lp = tr_e["logits"][0, -1].float().log_softmax(-1)
            echo_ok = int(int(echo_lp[:10].argmax()) == int(rc["start"]))
            cached.append({
                "root_id": r["root_id"],
                "xr": xr, "xe": xe,
                "raw_delta": hd - hr,
                "r_fin": int(rc["final"]), "d_fin": int(dc["final"]), "r_start": int(rc["start"]),
                "clean_ok": clean_ok, "donor_ok": donor_ok, "echo_clean_ok": echo_ok,
                "echo_clean_probs": echo_lp.exp(),
                "rand_a": torch.from_numpy(rng.normal(size=(hr.shape[0],)).astype(np.float32)).to(dev),
                "rand_b": torch.from_numpy(rng.normal(size=(hr.shape[0],)).astype(np.float32)).to(dev),
            })

        qual_count = sum(int(x["clean_ok"] and x["donor_ok"]) for x in cached)
        site_grid = {}
        for frac in dose_fractions:
            dose = round(float(frac * med_norm), 4)
            dose_key = f"frac_{frac:.2f}_dose_{dose:.2f}"
            site_grid[dose_key] = {"dose_fraction": frac, "dose_l2": dose, "n_roots": len(cached), "n_qualified": qual_count, "methods": {}}

            # Evaluate matched random controls once per (site, dose)
            for rname, rkey in (("random_a", "rand_a"), ("random_b", "rand_b")):
                t_hits, e_ok, e_tv, joint_ok = [], [], [], []
                for x in cached:
                    def _ef(st, bk, _d=x[rkey]):
                        out = st.clone()
                        out[0, -1] = calibrated(st[0, -1], _d, target_dose=dose)
                        return out
                    lf = _forward_from_site(model, x["xr"], site, edit_fn=_ef)["logits"][0, -1].float()
                    le = _forward_from_site(model, x["xe"], site, edit_fn=_ef)["logits"][0, -1].float().log_softmax(-1)
                    hit = int(int(lf.argmax()) == x["d_fin"])
                    ec = int(int(le.argmax()) == x["r_start"])
                    tv = float(0.5 * (le.exp() - x["echo_clean_probs"]).abs().sum().item())
                    if x["clean_ok"] and x["donor_ok"]:
                        t_hits.append(hit)
                        joint_ok.append(int(hit and ec))
                    e_ok.append(ec)
                    e_tv.append(tv)
                site_grid[dose_key]["methods"][rname] = {
                    "donor_transfer_qual": round(float(np.mean(t_hits)), 4),
                    "echo_acc_all": round(float(np.mean(e_ok)), 4),
                    "echo_drop_vs_clean": round(float(np.mean(e_ok) - np.mean([x["echo_clean_ok"] for x in cached])), 4),
                    "echo_tv_mean": round(float(np.mean(e_tv)), 4),
                    "joint_transfer_and_echo_qual": round(float(np.mean(joint_ok)), 4),
                }

            for method in methods:
                t_hits, e_ok, e_tv, joint_ok, dlp_list, dose_ok_cnt = [], [], [], [], [], 0
                for x in cached:
                    sdir = compute_steering_direction(method, x["raw_delta"], site_art, dev)
                    dl2_box = [0.0]

                    def _ef(st, bk, _d=sdir):
                        out = st.clone()
                        before = st[0, -1].detach().clone()
                        out[0, -1] = calibrated(before, _d, target_dose=dose)
                        dl2_box[0] = delivered_l2(before, out[0, -1])
                        return out

                    lf = _forward_from_site(model, x["xr"], site, edit_fn=_ef)["logits"][0, -1].float().log_softmax(-1)
                    if check_dose_tolerance(dl2_box[0], dose, 0.01):
                        dose_ok_cnt += 1
                    le = _forward_from_site(model, x["xe"], site, edit_fn=_ef)["logits"][0, -1].float().log_softmax(-1)
                    hit = int(int(lf.argmax()) == x["d_fin"])
                    ec = int(int(le.argmax()) == x["r_start"])
                    tv = float(0.5 * (le.exp() - x["echo_clean_probs"]).abs().sum().item())
                    if x["clean_ok"] and x["donor_ok"]:
                        t_hits.append(hit)
                        dlp_list.append(float(lf[x["d_fin"]].item()))
                        joint_ok.append(int(hit and ec))
                    e_ok.append(ec)
                    e_tv.append(tv)

                clean_echo = float(np.mean([x["echo_clean_ok"] for x in cached]))
                site_grid[dose_key]["methods"][method] = {
                    "donor_transfer_qual": round(float(np.mean(t_hits)), 4),
                    "donor_final_logp_qual": round(float(np.mean(dlp_list)), 4),
                    "echo_acc_all": round(float(np.mean(e_ok)), 4),
                    "echo_drop_vs_clean": round(float(np.mean(e_ok) - clean_echo), 4),
                    "echo_tv_mean": round(float(np.mean(e_tv)), 4),
                    "joint_transfer_and_echo_qual": round(float(np.mean(joint_ok)), 4),
                    "dose_within_1pct_rate": round(dose_ok_cnt / len(cached), 4),
                }
        results[site] = site_grid
    return results


@torch.inference_mode()
def collect_factored_calibration_panel(
    model: MiniInklingModel,
    artifacts: dict,
    public_path: Path,
    oracle_path: Path,
    out_dir: Path,
    site: str,
    method: str,
    dose_fraction: float,
    seed: int = 20261217,
) -> dict:
    """Run full 7-arm README-contract physical panel + unrelated echo specificity on 96-root calibration split.

    For `v41_act_in`, emits exact `gym.py score`-compatible `physical.jsonl` (visit=41, 7 arms per root)
    PLUS paired unrelated `echo_start` specificity receipts across clean, zero, random_a, random_b,
    raw_donor_delta (unfactored comparator), and locked candidate!
    """
    t0 = time.monotonic()
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    pub = json.loads(public_path.read_text(encoding="utf-8"))
    orc = json.loads(oracle_path.read_text(encoding="utf-8"))
    validate_oracle(pub, orc)
    pub_sha = digest(pub)

    site_art = artifacts[site]
    sv = _site_visit(site)
    dose = round(float(dose_fraction * site_art["median_delta_norm"]), 4)
    rng = np.random.default_rng(seed + sv * 1009)

    tok_sha = digest({"vocab": "mini_inkling_fixed_v1", "digits": DIGIT_IDS})
    runtime_id = f"local_torch_{torch.__version__}_{dev.type}_{str(dtype).replace('torch.', '')}"
    cand_sha = digest({"site": site, "method": method, "dose_fraction": dose_fraction, "dose": dose})
    model_id = f"mini_inkling_topology_control:{site}:{method}"

    def _scores(lp10: torch.Tensor) -> dict[str, float]:
        return {ALPHABET[i]: float(lp10[i].item()) for i in range(10)}

    def _greedy(full_lp: torch.Tensor) -> tuple[str | None, int, bool]:
        top2 = full_lp.topk(2)
        bid = int(top2.indices[0].item())
        tied = bool(top2.values[0].item() == top2.values[1].item())
        dig = None if (tied or bid not in DIGIT_IDS) else ALPHABET[DIGIT_IDS.index(bid)]
        return dig, bid, tied

    out_dir.mkdir(parents=True, exist_ok=True)
    physical_rows = []
    per_root_rows = []
    n_failed = 0

    for r in orc["roots"]:
        rid = r["root_id"]
        rc, dc = r["cases"]["recipient"], r["cases"]["donor"]
        rec_ids = encode_root_case(r["family"], r["structure"], rc["start"], TOK_QUERY_FINAL)
        don_ids = encode_root_case(r["family"], r["structure"], dc["start"], TOK_QUERY_FINAL)
        echo_ids = encode_root_case(r["family"], r["structure"], rc["start"], TOK_QUERY_ECHO_START)
        rec_ids_sha = digest(rec_ids)

        try:
            x_don = torch.tensor([don_ids], dtype=torch.long, device=dev)
            tr_don = _forward_from_site(model, x_don, site)
            donor_st = tr_don["captured_states"][sv]
            donor_h = donor_st[0, -1].detach().clone()
            donor_nat = tr_don["logits"][0, -1].float().log_softmax(-1)
            donor_g, _, _ = _greedy(donor_nat)
            donor_coda = model.coda_lens(donor_st, donor_st.shape[1] - 1, bank=None).float()[0].log_softmax(-1)[DIGIT_IDS].cpu()
            donor_logit = model.logit_lens(donor_h).float().log_softmax(-1)[DIGIT_IDS].cpu()

            # Same-forward 7-lane recipient batch:
            # 0=clean, 1=zero, 2=random_a, 3=random_b, 4=zero_component, 5=candidate, 6=raw_donor_comparator
            lane_names = ("clean", "zero", "random_a", "random_b", "zero_component", "candidate", "raw_donor_comparator")
            x_rec7 = torch.tensor([rec_ids], dtype=torch.long, device=dev).repeat(7, 1)
            D = donor_h.shape[0]
            rand_a = torch.from_numpy(rng.normal(size=(D,)).astype(np.float32)).to(dev)
            rand_b = torch.from_numpy(rng.normal(size=(D,)).astype(np.float32)).to(dev)

            pre_h, post_h, coda_h, logit_h = {}, {}, {}, {}
            dir_holder = {}

            def _edit_rec(st: torch.Tensor, bk: torch.Tensor) -> torch.Tensor:
                before = st[:, -1, :].detach().clone()
                pre_h["b"] = before.float().cpu()
                raw_d = donor_h.float() - before[0].float()
                cand_d = compute_steering_direction(method, raw_d, site_art, dev)
                dir_holder["raw"] = raw_d
                dir_holder["cand"] = cand_d
                written = st.clone()
                written[0, -1] = before[0]
                written[1, -1] = before[1] + torch.zeros_like(before[1])
                written[2, -1] = calibrated(before[2], rand_a, target_dose=dose)
                written[3, -1] = calibrated(before[3], rand_b, target_dose=dose)
                written[4, -1] = before[4]
                written[5, -1] = calibrated(before[5], cand_d, target_dose=dose)
                written[6, -1] = calibrated(before[6], raw_d, target_dose=dose)
                post_h["a"] = written[:, -1, :].detach().clone().float().cpu()
                coda_h["lp"] = model.coda_lens(written, written.shape[1] - 1, bank=None).float().log_softmax(-1)[:, DIGIT_IDS].cpu()
                logit_h["lp"] = model.logit_lens(written[:, -1, :]).float().log_softmax(-1)[:, DIGIT_IDS].cpu()
                return written

            tr_rec = _forward_from_site(model, x_rec7, site, edit_fn=_edit_rec)
            before_all, after_all = pre_h["b"], post_h["a"]
            rec_lp = tr_rec["logits"][:, -1, :].float().log_softmax(-1)
            rec_probs = rec_lp.exp()
            clean_sham_gap = float((rec_probs[0] - rec_probs[1]).abs().max().item())

            # Same-forward 7-lane unrelated QUERY_ECHO_START batch using the EXACT SAME directions & dose!
            x_echo7 = torch.tensor([echo_ids], dtype=torch.long, device=dev).repeat(7, 1)

            def _edit_echo(st: torch.Tensor, bk: torch.Tensor) -> torch.Tensor:
                before = st[:, -1, :].detach().clone()
                written = st.clone()
                written[0, -1] = before[0]
                written[1, -1] = before[1] + torch.zeros_like(before[1])
                written[2, -1] = calibrated(before[2], rand_a, target_dose=dose)
                written[3, -1] = calibrated(before[3], rand_b, target_dose=dose)
                written[4, -1] = before[4]
                written[5, -1] = calibrated(before[5], dir_holder["cand"], target_dose=dose)
                written[6, -1] = calibrated(before[6], dir_holder["raw"], target_dose=dose)
                return written

            tr_echo = _forward_from_site(model, x_echo7, site, edit_fn=_edit_echo)
            echo_lp = tr_echo["logits"][:, -1, :].float().log_softmax(-1)
            echo_probs = echo_lp.exp()

            # Emit exact 7-arm README-contract JSONL rows (when visit == 41, directly scorable by gym.py score)
            common = {
                "root_id": rid, "visit": 41, "public_sha256": pub_sha,
                "model_id": model_id, "runtime_id": runtime_id, "tokenizer_sha256": tok_sha,
                "candidate_sha256": cand_sha, "recipient_ids_sha256": rec_ids_sha,
            }
            physical_rows.append({
                **common, "case_id": rid + "/donor", "arm": "donor", "status": "ok",
                "latent_logp": _scores(donor_logit), "coda_logp": _scores(donor_coda),
                "native_logp": _scores(donor_nat[DIGIT_IDS].cpu()), "native_greedy_digit": donor_g,
                "delivered_l2": 0.0, "prewrite_max_abs": 0.0, "clean_sham_max_abs": clean_sham_gap,
            })

            lane_out = {}
            for idx, arm in enumerate(lane_names):
                pre_gap = float((before_all[idx] - before_all[0]).abs().max().item())
                dl2 = delivered_l2(before_all[idx], after_all[idx])
                g_dig, _, _ = _greedy(rec_lp[idx])
                eg_dig, _, _ = _greedy(echo_lp[idx])
                etv = float(0.5 * (echo_probs[idx] - echo_probs[0]).abs().sum().item())
                lane_out[arm] = {
                    "native_greedy": g_dig,
                    "donor_hit": int(g_dig == dc["final"]),
                    "recip_kept": int(g_dig == rc["final"]),
                    "donor_logp": float(rec_lp[idx, int(dc["final"])].item()),
                    "echo_ok": int(eg_dig == str(rc["start"])),
                    "echo_tv": etv,
                    "delivered_l2": dl2,
                    "dose_within_1pct": check_dose_tolerance(
                        dl2, dose if arm in ("random_a", "random_b", "candidate", "raw_donor_comparator") else 0.0
                    ),
                    "prewrite_max_abs": pre_gap,
                }
                if arm in ARMS:
                    physical_rows.append({
                        **common, "case_id": rid + "/recipient", "arm": arm, "status": "ok",
                        "latent_logp": _scores(logit_h["lp"][idx]), "coda_logp": _scores(coda_h["lp"][idx]),
                        "native_logp": _scores(rec_lp[idx, DIGIT_IDS].cpu()), "native_greedy_digit": g_dig,
                        "delivered_l2": dl2, "prewrite_max_abs": pre_gap, "clean_sham_max_abs": clean_sham_gap,
                    })

            clean_ok = lane_out["clean"]["recip_kept"]
            donor_ok = int(donor_g == dc["final"])
            echo_clean_ok = lane_out["clean"]["echo_ok"]
            per_root_rows.append({
                "root_id": rid,
                "family": r["family"],
                "clean_ok": clean_ok,
                "donor_ok": donor_ok,
                "qualified": int(clean_ok and donor_ok),
                "triple_qualified": int(clean_ok and donor_ok and echo_clean_ok),
                "clean_sham_max_abs": clean_sham_gap,
                "lanes": lane_out,
            })
        except Exception as exc:
            n_failed += 1
            per_root_rows.append({"root_id": rid, "status": "failed", "error": str(exc)})

    jsonl_path = out_dir / f"physical_{site}_{method}.jsonl"
    jsonl_path.write_text(
        "\n".join(json.dumps(x, sort_keys=True) for x in physical_rows) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    ok_rows = [r for r in per_root_rows if "lanes" in r]
    qual_rows = [r for r in ok_rows if r["qualified"]]
    triple_rows = [r for r in ok_rows if r["triple_qualified"]]

    def _safe_sum(vals: list) -> dict:
        if not vals:
            return {"n_roots": 0, "mean": None, "descriptive_bootstrap_95": [None, None], "positive": 0, "negative": 0, "zero": 0}
        return summarize(vals)

    def _agg(arm: str) -> dict:
        return {
            "donor_transfer_itt": _safe_sum([r["lanes"][arm]["donor_hit"] for r in ok_rows]),
            "donor_transfer_qual": _safe_sum([r["lanes"][arm]["donor_hit"] for r in qual_rows]),
            "echo_acc_all": _safe_sum([r["lanes"][arm]["echo_ok"] for r in ok_rows]),
            "echo_drop_vs_clean_all": _safe_sum([r["lanes"][arm]["echo_ok"] - r["lanes"]["clean"]["echo_ok"] for r in ok_rows]),
            "echo_tv_mean": round(float(np.mean([r["lanes"][arm]["echo_tv"] for r in ok_rows])), 4) if ok_rows else None,
            "joint_transfer_and_echo_triple": _safe_sum(
                [int(r["lanes"][arm]["donor_hit"] and r["lanes"][arm]["echo_ok"]) for r in triple_rows]
            ),
            "all_dose_within_1pct": all(r["lanes"][arm]["dose_within_1pct"] for r in ok_rows),
            "max_prewrite_abs": max((r["lanes"][arm]["prewrite_max_abs"] for r in ok_rows), default=0.0),
        }

    receipt = {
        "schema_version": 2,
        "evidence_class": "trained_mini_inkling_topology_control",
        "site": site,
        "method": method,
        "dose_fraction": dose_fraction,
        "dose_l2": dose,
        "public_sha256": pub_sha,
        "n_roots": len(orc["roots"]),
        "n_failed": n_failed,
        "n_qualified": len(qual_rows),
        "n_triple_qualified": len(triple_rows),
        "max_clean_sham_gap": max((r["clean_sham_max_abs"] for r in ok_rows), default=0.0),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "physical_jsonl_file": jsonl_path.name,
        "physical_jsonl_sha256": hashlib.sha256(jsonl_path.read_bytes()).hexdigest(),
        "arms": {a: _agg(a) for a in ("clean", "zero", "random_a", "random_b", "candidate", "raw_donor_comparator")},
        "head_to_head_qual": {
            "candidate_minus_random_a": _safe_sum([r["lanes"]["candidate"]["donor_hit"] - r["lanes"]["random_a"]["donor_hit"] for r in qual_rows]),
            "sham_random_b_minus_random_a": _safe_sum([r["lanes"]["random_b"]["donor_hit"] - r["lanes"]["random_a"]["donor_hit"] for r in qual_rows]),
            "candidate_minus_raw_transfer": _safe_sum([r["lanes"]["candidate"]["donor_hit"] - r["lanes"]["raw_donor_comparator"]["donor_hit"] for r in qual_rows]),
            "candidate_minus_raw_echo": _safe_sum([r["lanes"]["candidate"]["echo_ok"] - r["lanes"]["raw_donor_comparator"]["echo_ok"] for r in ok_rows]),
            "candidate_minus_raw_joint_triple": _safe_sum([
                int(r["lanes"]["candidate"]["donor_hit"] and r["lanes"]["candidate"]["echo_ok"])
                - int(r["lanes"]["raw_donor_comparator"]["donor_hit"] and r["lanes"]["raw_donor_comparator"]["echo_ok"])
                for r in triple_rows
            ]),
        },
        "per_root": per_root_rows,
        "confirmation_authorized": False,
    }
    rec_path = out_dir / f"factored_cal_receipt_{site}_{method}.json"
    rec_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    def _fmt(v):
        return f"{v:.3f}" if v is not None else "n/a"
    print(
        f"[native_steering] Cal {site}/{method} (dose={dose}, n_qual={len(qual_rows)}/{len(ok_rows)}, triple={len(triple_rows)}): "
        f"cand_transfer={_fmt(receipt['arms']['candidate']['donor_transfer_qual']['mean'])} "
        f"cand_echo={_fmt(receipt['arms']['candidate']['echo_acc_all']['mean'])} "
        f"cand_joint={_fmt(receipt['arms']['candidate']['joint_transfer_and_echo_triple']['mean'])} | "
        f"raw_transfer={_fmt(receipt['arms']['raw_donor_comparator']['donor_transfer_qual']['mean'])} "
        f"raw_echo={_fmt(receipt['arms']['raw_donor_comparator']['echo_acc_all']['mean'])} "
        f"raw_joint={_fmt(receipt['arms']['raw_donor_comparator']['joint_transfer_and_echo_triple']['mean'])}",
        flush=True,
    )
    return receipt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--fit-oracle", type=Path, required=True)
    p.add_argument("--dev-oracle", type=Path, required=True)
    p.add_argument("--cal-public", type=Path, required=True)
    p.add_argument("--cal-oracle", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()

    dev = torch.device(args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    model = load_mini_inkling(args.ckpt, dev)
    fit_orc = json.loads(args.fit_oracle.read_text(encoding="utf-8"))
    dev_orc = json.loads(args.dev_oracle.read_text(encoding="utf-8"))

    args.out.mkdir(parents=True, exist_ok=True)
    artifacts, geom = fit_native_steering_artifacts(model, fit_orc, rank=args.rank)
    torch.save(artifacts, args.out / "native_steering_artifacts.pt")
    (args.out / "jacobian_geometry.json").write_text(json.dumps(geom, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    # Dev dose-response & site sweep (strictly before inspecting calibration!)
    sweep = evaluate_steering_sweep(model, artifacts, dev_orc)
    # Lock ONE (site, method, dose_fraction) maximizing joint_transfer_and_echo_qual subject to echo_drop >= -0.05
    # (fallback: highest joint_transfer_and_echo_qual across all non-raw factored candidates)
    factored_candidates = (
        "jacobian_native_r16",
        "bpd_jacobian_echo_nullspace_r16",
        "bpd_raw_echo_nullspace",
        "runon_native_r16",
        "runon_factored_r16",
    )
    ranked = []
    for site, grid in sweep.items():
        for dkey, dval in grid.items():
            for meth in factored_candidates:
                m = dval["methods"][meth]
                passes_echo = m["echo_drop_vs_clean"] >= -0.05
                ranked.append((
                    int(passes_echo),
                    m["joint_transfer_and_echo_qual"],
                    m["donor_transfer_qual"],
                    m["echo_acc_all"],
                    -dval["dose_fraction"],
                    site, meth, dval["dose_fraction"], dval["dose_l2"],
                ))
    ranked.sort(reverse=True)
    best = ranked[0]
    locked = {
        "site": best[5],
        "method": best[6],
        "dose_fraction": best[7],
        "dose_l2": best[8],
        "dev_joint_transfer_and_echo_qual": best[1],
        "dev_donor_transfer_qual": best[2],
        "dev_echo_acc_all": best[3],
        "dev_passes_5pp_echo_preservation_gate": bool(best[0]),
        "selection_basis": "dev dose-fraction x site sweep maximizing joint (donor transfer AND echo preservation) subject to <=5 pp echo drop before touching 96-root calibration split",
    }
    sweep_report = {
        "schema_version": 2,
        "evidence_class": "trained_mini_inkling_topology_control",
        "geometry": geom,
        "dev_sweep": sweep,
        "locked_selection": locked,
        "confirmation_authorized": False,
    }
    (args.out / "dev_steering_sweep.json").write_text(json.dumps(sweep_report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print("LOCKED_SELECTION:", json.dumps(locked, indent=2), flush=True)

    # Run locked calibration panel on fresh 96-root calibration split!
    collect_factored_calibration_panel(
        model, artifacts, args.cal_public, args.cal_oracle, args.out / "cal_locked",
        site=locked["site"], method=locked["method"], dose_fraction=locked["dose_fraction"],
    )
    # Also run the complementary site at the same locked method & dose_fraction for direct act_in vs mlp_in audit
    other_site = "v42_coda_in_mix" if locked["site"] == "v41_act_in" else "v41_act_in"
    collect_factored_calibration_panel(
        model, artifacts, args.cal_public, args.cal_oracle, args.out / "cal_other_site",
        site=other_site, method=locked["method"], dose_fraction=locked["dose_fraction"],
    )


if __name__ == "__main__":
    main()

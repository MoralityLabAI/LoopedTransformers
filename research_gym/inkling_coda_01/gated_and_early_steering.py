"""Phase 3: Internal-state context/manifold-gated native steering vs ungated early-pass
and multi-pass factored steering on `mini_inkling`.

Evidence class: `trained_mini_inkling_topology_control` (strictly distinct from
pretrained `thinkingmachines/Inkling-2-Mini`).

Directly tests the two architectural escape hatches from Phase 2's coda-entry
shared-channel conservation law (`94.2-94.5%` overlap between `J_fin` and `J_echo`
at `V41`/`V42`):
  1. **Internal-state gated native steering (ZERO prompt/token access at inference)**:
     Reads ONLY the hidden state `h` at the intervention site via three strictly
     `fit`-fitted gates:
       - `gate_binary_echo`: linear logistic gate fitted ONLY on `mod10_4step_final`
         vs `mod10_4step_echo` (never sees `permutation` or `2-step` prompts).
       - `gate_positive_manifold_ood`: 1-class positive-only PCA orthogonal-residual
         gate fitted ONLY on `mod10_4step_final` activations (ZERO negative examples!).
       - `gate_multicontrol_linear`: linear logistic gate fitted on `mod10_4step_final`
         vs `{mod10_echo, perm_echo, mod10_2step_final, perm_4step_final}`.
     Audits all gates on FOUR held-out behaviors including two adversarial OOD controls:
       - Target: `mod10` 4-step `QUERY_FINAL` (donor transfer)
       - Control 1 (ID): `mod10` 4-step `QUERY_ECHO_START`
       - Control 2 (unseen family): `permutation` 4-step `QUERY_ECHO_START`
       - Control 3 (adversarial same-query-token & same-family!): `mod10` 2-step `QUERY_FINAL`
  2. **Ungated early-pass & multi-pass factored steering (`V17`, `V29`, `V17+V29`)**:
     Exploits Pass 1 (`39.9%` echo-orthogonal energy, `20.65°` separation) and Pass 2
     (`18.8%`, `14.17°`) with dose sweeps, Run-On KL-factored adapters backpropagated
     through remaining recurrent passes + coda, and simultaneous `V17+V29` steering.
  3. **128-root disjoint calibration (`calibration_mod10_128`, `n_qual >= 93`)**:
     Clears BOTH EvalMath's 59-root sham threshold AND the `n >= 93` threshold for
     1-outlier-tolerant 95/95 nonparametric sham bounds (`order_statistic_rank = n - 1`).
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
from mini_inkling import (
    MiniInklingModel,
    TOK_QUERY_ECHO_START,
    TOK_QUERY_FINAL,
    encode_prefix_case,
    encode_root_case,
)
from native_steering import (
    _capture_site_jacobian,
    _forward_from_site,
    _orthonormal_top_r,
    _principal_angles_deg,
)
from readout_suite import DIGIT_IDS, load_mini_inkling


def _forward_multi_visit(
    model: MiniInklingModel,
    input_ids: torch.Tensor,
    capture_visits: tuple[int, ...] = (),
    visit_edit_fns: dict[int, object] | None = None,
    edit_v42_mix_fn=None,
) -> dict:
    """Exact 48-visit Inkling forward supporting simultaneous multi-visit hooks & V42 `mlp_in` hook."""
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
    captured = {}
    prewrites = {}
    postwrites = {}
    v_edits = visit_edit_fns or {}

    for visit, (layer_idx, pass_idx) in enumerate(schedule):
        if visit in v_edits and v_edits[visit] is not None:
            prewrites[visit] = state.detach().clone()
            state = v_edits[visit](state, bank)
            postwrites[visit] = state.detach().clone()
        if visit in capture_visits and visit != 42:
            captured[visit] = state.detach().clone()

        layer = model.layers[layer_idx]
        msg = prev_pass_msg if (layer.is_core and pass_idx > 0) else None
        if visit == 42 and (42 in capture_visits or edit_v42_mix_fn is not None):
            mixed, _ = layer.input_mix(bank, state)
            pre_mix = mixed.detach().clone()
            if 42 in capture_visits:
                captured[42] = pre_mix
            if edit_v42_mix_fn is not None:
                prewrites[42] = pre_mix
                mixed = edit_v42_mix_fn(mixed, bank)
                postwrites[42] = mixed.detach().clone()
            delta = mixed - pre_mix.to(dtype=mixed.dtype)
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

    head_in, _ = model.final_input(bank, state)
    raw_logits = model.lm_head(model.norm(head_in))
    cap = c.final_logit_softcapping
    logits = torch.tanh(raw_logits / cap) * cap if cap else raw_logits
    return {
        "logits": logits,
        "raw_logits": raw_logits,
        "captured_states": captured,
        "prewrites": prewrites,
        "postwrites": postwrites,
    }


def _capture_visit_jacobian_any(
    model: MiniInklingModel,
    seq: list[int],
    visit: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact analytic 10 x D Jacobian d(logits[0..9]) / d(h_last) at visit 17, 29, 41, or 42 (`mlp_in`)."""
    if visit in (41, 42):
        return _capture_site_jacobian(model, seq, "v41_act_in" if visit == 41 else "v42_coda_in_mix", device)
    x = torch.tensor([seq], dtype=torch.long, device=device)
    model_dtype = next(model.parameters()).dtype
    with torch.no_grad():
        tr0 = _forward_multi_visit(model, x, capture_visits=(visit,))
        base_h = tr0["captured_states"][visit][0, -1].float().detach().clone()
    delta = torch.zeros_like(base_h, dtype=torch.float32, requires_grad=True)

    def _inj(st, bk):
        out = st.clone()
        out[0, -1] = (st[0, -1].float() + delta).to(model_dtype)
        return out

    tr = _forward_multi_visit(model, x, visit_edit_fns={visit: _inj})
    logits10 = tr["logits"][0, -1, :10].float()
    rows = []
    for c_idx in range(10):
        g = torch.autograd.grad(logits10[c_idx], delta, retain_graph=(c_idx < 9))[0]
        rows.append(g.detach().cpu())
    return base_h.cpu(), torch.stack(rows, dim=0)


def _fit_logistic_gate(pos_h: torch.Tensor, neg_h: torch.Tensor, l2_reg: float = 1e-2, steps: int = 400) -> dict:
    """Fit L2-regularized linear logistic gate g(h) = sigmoid(w^T h + b) strictly on FP32 fit activations."""
    X = torch.cat([pos_h.float(), neg_h.float()], dim=0)
    y = torch.cat([torch.ones(pos_h.shape[0]), torch.zeros(neg_h.shape[0])], dim=0)
    D = X.shape[1]
    # Standardize input norm scale inside w, b directly for numerical conditioning
    w = torch.zeros(D, dtype=torch.float32, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.05)
    # Balance positive & negative class weights so multi-control negatives don't swamp positives
    pos_weight = torch.tensor([neg_h.shape[0] / max(pos_h.shape[0], 1)], dtype=torch.float32)
    for _ in range(steps):
        opt.zero_grad()
        logits = X @ w + b
        loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight) + 0.5 * l2_reg * w.square().sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        p_pos = torch.sigmoid(pos_h.float() @ w + b)
        p_neg = torch.sigmoid(neg_h.float() @ w + b)
        w_unit = w / w.norm().clamp_min(1e-12)
    return {
        "kind": "linear_logistic",
        "w": w.detach().clone(),
        "b": float(b.item()),
        "w_unit": w_unit.detach().clone(),
        "fit_pos_mean": round(float(p_pos.mean().item()), 4),
        "fit_pos_min": round(float(p_pos.min().item()), 4),
        "fit_neg_mean": round(float(p_neg.mean().item()), 4),
        "fit_neg_max": round(float(p_neg.max().item()), 4),
    }


def _fit_positive_manifold_ood_gate(pos_h: torch.Tensor, pca_rank: int = 10, z_margin: float = 4.0) -> dict:
    """Fit ZERO-NEGATIVE-EXAMPLE 1-class manifold gate solely on `fit` positive activations.

    Models the positive task manifold via mean `mu` + top-`r` PCA subspace `U_pos`
    (capturing all 10-digit task variation) and computes orthogonal residual distance
    `d_perp(h) = ||(I - U_pos U_pos^T)(h - mu)||_2` via leave-one-root-out CV on `fit`
    to set the threshold `tau` and sharpness `temp` WITHOUT ever seeing any negative task!
    """
    X = pos_h.float()
    N, D = X.shape
    mu = X.mean(dim=0)
    Xc = X - mu
    _, s, vh = torch.linalg.svd(Xc.double(), full_matrices=False)
    eff_r = min(pca_rank, vh.shape[0], N - 2)
    U_pos = vh[:eff_r].T.float().contiguous()
    var_explained = float((s[:eff_r].square().sum() / s.square().sum().clamp_min(1e-12)).item())

    # Leave-one-pair-out (root-wise, pairs are consecutive recip/donor rows) residual calibration
    loo_dists = []
    n_pairs = N // 2
    for p_idx in range(n_pairs):
        keep = [i for i in range(N) if i not in (2 * p_idx, 2 * p_idx + 1)]
        Xk = X[keep]
        muk = Xk.mean(dim=0)
        _, _, vhk = torch.linalg.svd((Xk - muk).double(), full_matrices=False)
        Uk = vhk[:eff_r].T.float()
        for held_i in (2 * p_idx, 2 * p_idx + 1):
            diff = X[held_i] - muk
            resid = diff - Uk @ (Uk.T @ diff)
            loo_dists.append(float(resid.norm().item()))
    loo_arr = np.array(loo_dists, dtype=np.float64)
    loo_mean = float(loo_arr.mean())
    loo_std = float(max(loo_arr.std(ddof=1), 1e-4))
    loo_max = float(loo_arr.max())
    # Place smooth boundary comfortably above held-out in-distribution LOO max so target g(h) -> 1.0
    tau = max(loo_mean + z_margin * loo_std, loo_max * 1.45)
    temp = max(0.12 * tau, 0.05)

    return {
        "kind": "positive_manifold_ood",
        "mu": mu.detach().clone(),
        "U_pos": U_pos.detach().clone(),
        "pca_rank": eff_r,
        "var_explained": round(var_explained, 4),
        "loo_mean_resid": round(loo_mean, 4),
        "loo_std_resid": round(loo_std, 4),
        "loo_max_resid": round(loo_max, 4),
        "tau": round(float(tau), 4),
        "temp": round(float(temp), 4),
    }


def eval_gate_score(gate: dict, h: torch.Tensor) -> torch.Tensor:
    """Evaluate gate g(h) in [0, 1] purely from activation tensor h [..., D] (ZERO prompt/token access)."""
    hf = h.float()
    if gate["kind"] == "linear_logistic":
        w = gate["w"].to(hf.device)
        return torch.sigmoid(hf @ w + gate["b"])
    if gate["kind"] == "positive_manifold_ood":
        mu = gate["mu"].to(hf.device)
        U = gate["U_pos"].to(hf.device)
        diff = hf - mu
        proj = (diff @ U) @ U.T
        d_perp = (diff - proj).norm(dim=-1)
        return torch.sigmoid((gate["tau"] - d_perp) / gate["temp"])
    raise ValueError(f"unknown gate kind: {gate['kind']}")


def _fit_early_runon_factored(
    model: MiniInklingModel,
    fit_mod10: list[dict],
    visits: tuple[int, ...],
    rank: int = 16,
    echo_kl_weight: float = 4.0,
    steps: int = 180,
    seed: int = 20261217,
) -> dict:
    """Fit ungated rank-r Run-On factored adapter at early visit(s) (V17, V29, or V17+V29).

    Backpropagates through ALL remaining core loop passes + coda to maximize native donor
    final transfer while penalizing KL divergence on unrelated QUERY_ECHO_START prompts.
    """
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    D = model.config.hidden_size
    torch.manual_seed(seed)

    rec_x, don_x, echo_x, don_y = [], [], [], []
    for r in fit_mod10:
        rc, dc = r["cases"]["recipient"], r["cases"]["donor"]
        rec_x.append(encode_root_case("mod10", r["structure"], rc["start"], TOK_QUERY_FINAL))
        don_x.append(encode_root_case("mod10", r["structure"], dc["start"], TOK_QUERY_FINAL))
        echo_x.append(encode_root_case("mod10", r["structure"], rc["start"], TOK_QUERY_ECHO_START))
        don_y.append(int(dc["final"]))
    rx_t = torch.tensor(rec_x, dtype=torch.long, device=dev)
    dx_t = torch.tensor(don_x, dtype=torch.long, device=dev)
    ex_t = torch.tensor(echo_x, dtype=torch.long, device=dev)
    dy_t = torch.tensor(don_y, dtype=torch.long, device=dev)

    with torch.no_grad():
        tr_r = _forward_multi_visit(model, rx_t, capture_visits=visits)
        tr_d = _forward_multi_visit(model, dx_t, capture_visits=visits)
        tr_e = _forward_multi_visit(model, ex_t)
        pe_clean = tr_e["logits"][:, -1, :10].float().log_softmax(-1).exp().detach()
        raw_deltas = {
            v: (tr_d["captured_states"][v][:, -1, :].float() - tr_r["captured_states"][v][:, -1, :].float()).detach()
            for v in visits
        }

    params = {}
    opt_params = []
    for v in visits:
        L = torch.nn.Parameter(torch.randn(D, rank, device=dev) * 0.02)
        R = torch.nn.Parameter(torch.zeros(rank, D, device=dev))
        params[v] = (L, R)
        opt_params.extend([L, R])
    opt = torch.optim.Adam(opt_params, lr=0.02, weight_decay=1e-4)

    for _ in range(steps):
        opt.zero_grad()
        v_fns = {}
        for v in visits:
            L, R = params[v]
            d_steer = (raw_deltas[v] @ L) @ R

            def _make_fn(ds):
                def _fn(st, bk):
                    out = st.clone()
                    out[:, -1, :] = (st[:, -1, :].float() + ds).to(dtype)
                    return out
                return _fn

            v_fns[v] = _make_fn(d_steer)

        logits_f = _forward_multi_visit(model, rx_t, visit_edit_fns=v_fns)["logits"][:, -1, :10].float()
        loss = F.cross_entropy(logits_f, dy_t)
        if echo_kl_weight > 0.0:
            logits_e = _forward_multi_visit(model, ex_t, visit_edit_fns=v_fns)["logits"][:, -1, :10].float()
            kl = F.kl_div(logits_e.log_softmax(-1), pe_clean, reduction="batchmean")
            loss = loss + echo_kl_weight * kl
        loss.backward()
        opt.step()

    return {
        "visits": list(visits),
        "rank": rank,
        "echo_kl_weight": echo_kl_weight,
        "adapters": {str(v): {"L": params[v][0].detach().cpu(), "R": params[v][1].detach().cpu()} for v in visits},
        "final_loss": round(float(loss.item()), 5),
    }


def fit_phase3_artifacts(
    model: MiniInklingModel,
    fit_oracle: dict,
    rank: int = 16,
    seed: int = 20261217,
    runon_steps: int = 180,
    gate_steps: int = 400,
    visits_for_gates: tuple[int, ...] = (17, 29, 41, 42),
) -> tuple[dict, dict]:
    """Fit all Phase 3 internal-state gates, geometric angle audits, and early-pass factored subspaces on `fit`."""
    dev = next(model.parameters()).device
    D = model.config.hidden_size
    fit_mod10 = [r for r in fit_oracle["roots"] if r["family"] == "mod10"]
    fit_perm = [r for r in fit_oracle["roots"] if r["family"] == "permutation"]
    require(len(fit_mod10) >= 16 and len(fit_perm) >= 16, "need >= 16 fit mod10 and perm roots")

    # Capture clean activations across ALL 5 task/family distributions at visits (17, 29, 41, 42)
    def _collect_h(seqs: list[list[int]]) -> dict[int, torch.Tensor]:
        out = {v: [] for v in visits_for_gates}
        with torch.no_grad():
            for s in seqs:
                x = torch.tensor([s], dtype=torch.long, device=dev)
                tr = _forward_multi_visit(model, x, capture_visits=visits_for_gates)
                for v in visits_for_gates:
                    out[v].append(tr["captured_states"][v][0, -1].float().cpu())
        return {v: torch.stack(hs, dim=0) for v, hs in out.items()}

    seqs_target = [
        encode_root_case("mod10", r["structure"], r["cases"][role]["start"], TOK_QUERY_FINAL)
        for r in fit_mod10 for role in ("recipient", "donor")
    ]
    seqs_echo = [
        encode_root_case("mod10", r["structure"], r["cases"][role]["start"], TOK_QUERY_ECHO_START)
        for r in fit_mod10 for role in ("recipient", "donor")
    ]
    seqs_perm_echo = [
        encode_root_case("permutation", r["structure"], r["cases"][role]["start"], TOK_QUERY_ECHO_START)
        for r in fit_perm for role in ("recipient", "donor")
    ]
    seqs_2step = [
        encode_prefix_case("mod10", r["structure"], r["cases"][role]["start"], n_steps=2, query_token=TOK_QUERY_FINAL)
        for r in fit_mod10 for role in ("recipient", "donor")
    ]
    seqs_perm_final = [
        encode_root_case("permutation", r["structure"], r["cases"][role]["start"], TOK_QUERY_FINAL)
        for r in fit_perm for role in ("recipient", "donor")
    ]

    h_target = _collect_h(seqs_target)
    h_echo = _collect_h(seqs_echo)
    h_perm_echo = _collect_h(seqs_perm_echo)
    h_2step = _collect_h(seqs_2step)
    h_perm_final = _collect_h(seqs_perm_final)

    artifacts = {"sites": {}, "early_adapters": {}}
    geometry_audit = {"sites": {}, "early_adapters": {}}

    for v in visits_for_gates:
        t0 = time.monotonic()
        sname = "v42_coda_in_mix" if v == 42 else f"v{v}_act_in"
        # Compute analytic Jacobians J_fin and J_echo at visit v
        j_fin_list, j_echo_list, deltas = [], [], []
        for r in fit_mod10:
            rc, dc = r["cases"]["recipient"], r["cases"]["donor"]
            hr, jr = _capture_visit_jacobian_any(model, encode_root_case("mod10", r["structure"], rc["start"], TOK_QUERY_FINAL), v, dev)
            hd, jd = _capture_visit_jacobian_any(model, encode_root_case("mod10", r["structure"], dc["start"], TOK_QUERY_FINAL), v, dev)
            _, jer = _capture_visit_jacobian_any(model, encode_root_case("mod10", r["structure"], rc["start"], TOK_QUERY_ECHO_START), v, dev)
            _, jed = _capture_visit_jacobian_any(model, encode_root_case("mod10", r["structure"], dc["start"], TOK_QUERY_ECHO_START), v, dev)
            j_fin_list.extend([jr, jd])
            j_echo_list.extend([jer, jed])
            deltas.append(hd - hr)

        J_fin = torch.cat(j_fin_list, dim=0)
        J_echo = torch.cat(j_echo_list, dim=0)
        D_mat = torch.stack(deltas, dim=0)
        med_norm = float(np.median([float(d.norm()) for d in deltas]))

        sv_echo = torch.linalg.svdvals(J_echo.double())
        e_echo = (sv_echo ** 2) / (sv_echo ** 2).sum()
        k_echo_95 = max(8, min(32, int((torch.cumsum(e_echo, dim=0) < 0.95).sum().item()) + 1))

        U_fin_r = _orthonormal_top_r(J_fin, rank)
        U_echo_r = _orthonormal_top_r(J_echo, rank)
        U_echo_null = _orthonormal_top_r(J_echo, k_echo_95)
        P_echo_null = torch.eye(D, dtype=torch.float32) - (U_echo_null @ U_echo_null.T)

        U_bpd_q = _orthonormal_top_r(J_fin @ P_echo_null, rank)
        U_bpd_q = U_bpd_q - U_echo_null @ (U_echo_null.T @ U_bpd_q)
        U_bpd_q, _ = torch.linalg.qr(U_bpd_q)
        U_bpd_q = U_bpd_q[:, :rank].contiguous()

        # Fit all 4 internal-state gates strictly on fit activations
        g_bin = _fit_logistic_gate(h_target[v], h_echo[v], l2_reg=1e-2, steps=gate_steps)
        g_ood = _fit_positive_manifold_ood_gate(h_target[v], pca_rank=min(10, rank), z_margin=4.0)
        neg_multi = torch.cat([h_echo[v], h_perm_echo[v], h_2step[v], h_perm_final[v]], dim=0)
        g_multi = _fit_logistic_gate(h_target[v], neg_multi, l2_reg=1e-2, steps=gate_steps)
        g_sharp = _fit_logistic_gate(h_target[v], neg_multi, l2_reg=1e-4, steps=max(gate_steps, 1000) if gate_steps >= 200 else gate_steps)

        # Geometric orthogonality audit: task-context gate direction vs digit subspaces!
        w_bin = g_bin["w_unit"].unsqueeze(1)
        w_multi = g_multi["w_unit"].unsqueeze(1)
        ang_wbin_jfin = _principal_angles_deg(w_bin, U_fin_r)
        ang_wbin_jecho = _principal_angles_deg(w_bin, U_echo_r)
        ang_wmulti_jfin = _principal_angles_deg(w_multi, U_fin_r)
        ang_wmulti_jecho = _principal_angles_deg(w_multi, U_echo_r)
        ang_jfin_jecho = _principal_angles_deg(U_fin_r, U_echo_r)

        artifacts["sites"][sname] = {
            "visit": v,
            "median_delta_norm": med_norm,
            "k_echo_95": k_echo_95,
            "U_fin_r": U_fin_r,
            "U_echo_null": U_echo_null,
            "P_echo_null": P_echo_null,
            "U_bpd_quotient_r": U_bpd_q,
            "gates": {
                "gate_binary_echo": g_bin,
                "gate_positive_manifold_ood": g_ood,
                "gate_multicontrol_linear": g_multi,
                "gate_multicontrol_sharp": g_sharp,
            },
        }
        geometry_audit["sites"][sname] = {
            "visit": v,
            "median_delta_norm": round(med_norm, 3),
            "k_echo_95": k_echo_95,
            "angle_Jfin_vs_Jecho_median_deg": ang_jfin_jecho["median_angle_deg"],
            "angle_w_binary_echo_vs_Jfin_deg": ang_wbin_jfin["min_angle_deg"],
            "angle_w_binary_echo_vs_Jecho_deg": ang_wbin_jecho["min_angle_deg"],
            "angle_w_multicontrol_vs_Jfin_deg": ang_wmulti_jfin["min_angle_deg"],
            "angle_w_multicontrol_vs_Jecho_deg": ang_wmulti_jecho["min_angle_deg"],
            "fit_delta_energy_in_Jfin": round(float((((D_mat @ U_fin_r) @ U_fin_r.T).square().sum() / D_mat.square().sum()).item()), 4),
            "fit_delta_energy_in_ker_Jecho": round(float(((D_mat @ P_echo_null).square().sum() / D_mat.square().sum()).item()), 4),
            "gate_binary_echo_fit": {k: g_bin[k] for k in ("fit_pos_mean", "fit_pos_min", "fit_neg_mean", "fit_neg_max")},
            "gate_positive_manifold_ood_fit": {
                k: g_ood[k] for k in ("pca_rank", "var_explained", "loo_mean_resid", "loo_std_resid", "loo_max_resid", "tau", "temp")
            },
            "gate_multicontrol_linear_fit": {k: g_multi[k] for k in ("fit_pos_mean", "fit_pos_min", "fit_neg_mean", "fit_neg_max")},
            "elapsed_s": round(time.monotonic() - t0, 2),
        }
        print(
            f"[p3_fit] {sname}: med||Δ||={med_norm:.2f}, ∠(Jfin,Jecho)={ang_jfin_jecho['median_angle_deg']}°, "
            f"∠(w_bin,Jfin)={ang_wbin_jfin['min_angle_deg']}°, ∠(w_multi,Jfin)={ang_wmulti_jfin['min_angle_deg']}°, "
            f"ood_tau={g_ood['tau']} (loo_max={g_ood['loo_max_resid']})",
            flush=True,
        )

    # Fit ungated early-pass & multi-pass Run-On factored adapters (V17, V29, V17+V29) if 17 & 29 present
    if 17 in visits_for_gates and 29 in visits_for_gates:
        for name, vs, kl_w in (
            ("runon_factored_v17", (17,), 4.0),
            ("runon_factored_v29", (29,), 4.0),
            ("runon_factored_v17_v29", (17, 29), 4.0),
            ("runon_factored_v17_v29_strongkl", (17, 29), 12.0),
        ):
            t0 = time.monotonic()
            ad = _fit_early_runon_factored(model, fit_mod10, vs, rank=rank, echo_kl_weight=kl_w, steps=runon_steps, seed=seed)
            artifacts["early_adapters"][name] = ad
            geometry_audit["early_adapters"][name] = {
                "visits": list(vs), "rank": rank, "echo_kl_weight": kl_w,
                "final_loss": ad["final_loss"], "elapsed_s": round(time.monotonic() - t0, 2),
            }
            print(f"[p3_fit] adapter {name} (visits={vs}, kl={kl_w}): loss={ad['final_loss']} in {geometry_audit['early_adapters'][name]['elapsed_s']}s", flush=True)

    return artifacts, geometry_audit


@torch.inference_mode()
def evaluate_p3_dev_benchmark(
    model: MiniInklingModel,
    artifacts: dict,
    dev_oracle: dict,
    seed: int = 20261217,
) -> dict:
    """Comprehensive dev sweep comparing:
      (A) Internal-state gated native steering (3 gates x 2 coda-entry sites x 2 doses + matched gated shams)
      (B) Ungated early-pass & multi-pass factored steering (V17, V29, V17+V29 across doses)
    evaluated on ALL FOUR held-out behaviors (`mod10_4step_final`, `mod10_4step_echo`,
    `perm_4step_echo` unseen family, and `mod10_2step_final` adversarial same-query-token!).
    """
    dev = next(model.parameters()).device
    mod_roots = [r for r in dev_oracle["roots"] if r["family"] == "mod10"]
    perm_roots = [r for r in dev_oracle["roots"] if r["family"] == "permutation"]
    rng = np.random.default_rng(seed)

    # Pre-capture clean baselines for all 4 tasks across all visits (17, 29, 41, 42)
    cap_vs = (17, 29, 41, 42)
    mod_cache = []
    for r in mod_roots:
        rc, dc = r["cases"]["recipient"], r["cases"]["donor"]
        xr = torch.tensor([encode_root_case("mod10", r["structure"], rc["start"], TOK_QUERY_FINAL)], device=dev)
        xd = torch.tensor([encode_root_case("mod10", r["structure"], dc["start"], TOK_QUERY_FINAL)], device=dev)
        xe = torch.tensor([encode_root_case("mod10", r["structure"], rc["start"], TOK_QUERY_ECHO_START)], device=dev)
        x2 = torch.tensor([encode_prefix_case("mod10", r["structure"], rc["start"], 2, TOK_QUERY_FINAL)], device=dev)
        tr_r = _forward_multi_visit(model, xr, capture_visits=cap_vs)
        tr_d = _forward_multi_visit(model, xd, capture_visits=cap_vs)
        tr_e = _forward_multi_visit(model, xe, capture_visits=cap_vs)
        tr_2 = _forward_multi_visit(model, x2, capture_visits=cap_vs)
        D = model.config.hidden_size
        mod_cache.append({
            "root_id": r["root_id"],
            "xr": xr, "xe": xe, "x2": x2,
            "r_fin": int(rc["final"]), "d_fin": int(dc["final"]),
            "r_start": int(rc["start"]), "r_2step": int(rc["intermediate"]),
            "clean_ok": int(int(tr_r["logits"][0, -1, :10].argmax()) == int(rc["final"])),
            "donor_ok": int(int(tr_d["logits"][0, -1, :10].argmax()) == int(dc["final"])),
            "echo_clean_ok": int(int(tr_e["logits"][0, -1, :10].argmax()) == int(rc["start"])),
            "s2_clean_ok": int(int(tr_2["logits"][0, -1, :10].argmax()) == int(rc["intermediate"])),
            "deltas": {v: (tr_d["captured_states"][v][0, -1].float() - tr_r["captured_states"][v][0, -1].float()) for v in cap_vs},
            "h_r": {v: tr_r["captured_states"][v][0, -1].float() for v in cap_vs},
            "h_e": {v: tr_e["captured_states"][v][0, -1].float() for v in cap_vs},
            "h_2": {v: tr_2["captured_states"][v][0, -1].float() for v in cap_vs},
            "rand_a": torch.from_numpy(rng.normal(size=(D,)).astype(np.float32)).to(dev),
            "rand_b": torch.from_numpy(rng.normal(size=(D,)).astype(np.float32)).to(dev),
        })

    perm_cache = []
    for r in perm_roots:
        rc = r["cases"]["recipient"]
        xpe = torch.tensor([encode_root_case("permutation", r["structure"], rc["start"], TOK_QUERY_ECHO_START)], device=dev)
        xpf = torch.tensor([encode_root_case("permutation", r["structure"], rc["start"], TOK_QUERY_FINAL)], device=dev)
        tr_pe = _forward_multi_visit(model, xpe, capture_visits=cap_vs)
        tr_pf = _forward_multi_visit(model, xpf, capture_visits=cap_vs)
        perm_cache.append({
            "root_id": r["root_id"],
            "xpe": xpe, "xpf": xpf, "p_start": int(rc["start"]),
            "pe_clean_ok": int(int(tr_pe["logits"][0, -1, :10].argmax()) == int(rc["start"])),
            "h_pe": {v: tr_pe["captured_states"][v][0, -1].float() for v in cap_vs},
            "h_pf": {v: tr_pf["captured_states"][v][0, -1].float() for v in cap_vs},
        })

    qual_n = sum(int(x["clean_ok"] and x["donor_ok"]) for x in mod_cache)
    out = {
        "n_mod10_roots": len(mod_cache),
        "n_mod10_qualified": qual_n,
        "n_perm_roots": len(perm_cache),
        "clean_baselines": {
            "mod10_echo_acc": round(float(np.mean([x["echo_clean_ok"] for x in mod_cache])), 4),
            "perm_echo_acc": round(float(np.mean([x["pe_clean_ok"] for x in perm_cache])), 4),
            "mod10_2step_acc": round(float(np.mean([x["s2_clean_ok"] for x in mod_cache])), 4),
        },
        "gate_selectivity_audit": {},
        "gated_coda_entry_results": {},
        "ungated_early_multipass_results": {},
    }

    # --- Audit gate activation distributions g(h) on ALL 5 dev distributions (before steering) ---
    for sname in ("v41_act_in", "v42_coda_in_mix"):
        sart = artifacts["sites"][sname]
        v = sart["visit"]
        out["gate_selectivity_audit"][sname] = {}
        for gname, gate in sart["gates"].items():
            g_t = [float(eval_gate_score(gate, x["h_r"][v]).item()) for x in mod_cache]
            g_e = [float(eval_gate_score(gate, x["h_e"][v]).item()) for x in mod_cache]
            g_pe = [float(eval_gate_score(gate, p["h_pe"][v]).item()) for p in perm_cache]
            g_2 = [float(eval_gate_score(gate, x["h_2"][v]).item()) for x in mod_cache]
            g_pf = [float(eval_gate_score(gate, p["h_pf"][v]).item()) for p in perm_cache]
            out["gate_selectivity_audit"][sname][gname] = {
                "target_mod10_4step_final": {"mean": round(float(np.mean(g_t)), 4), "min": round(float(np.min(g_t)), 4)},
                "ctrl1_mod10_4step_echo": {"mean": round(float(np.mean(g_e)), 4), "max": round(float(np.max(g_e)), 4)},
                "ctrl2_perm_4step_echo_unseen_fam": {"mean": round(float(np.mean(g_pe)), 4), "max": round(float(np.max(g_pe)), 4)},
                "ctrl3_mod10_2step_final_same_query": {"mean": round(float(np.mean(g_2)), 4), "max": round(float(np.max(g_2)), 4)},
                "ctrl4_perm_4step_final_same_query": {"mean": round(float(np.mean(g_pf)), 4), "max": round(float(np.max(g_pf)), 4)},
            }

    # --- Part A: Internal-state gated native Jacobian steering vs ungated & gated random shams ---
    for sname, frac in (("v41_act_in", 0.75), ("v42_coda_in_mix", 1.00)):
        sart = artifacts["sites"][sname]
        v = sart["visit"]
        U_fin = sart["U_fin_r"].to(dev)
        dose = round(float(frac * sart["median_delta_norm"]), 4)
        out["gated_coda_entry_results"][sname] = {"dose_fraction": frac, "dose_l2": dose, "arms": {}}

        arm_specs = [
            ("ungated_jacobian_r16", None, "jacobian"),
            ("gate_binary_echo__jacobian_r16", sart["gates"]["gate_binary_echo"], "jacobian"),
            ("gate_positive_manifold_ood__jacobian_r16", sart["gates"]["gate_positive_manifold_ood"], "jacobian"),
            ("gate_multicontrol_linear__jacobian_r16", sart["gates"]["gate_multicontrol_linear"], "jacobian"),
            ("gate_positive_manifold_ood__random_a", sart["gates"]["gate_positive_manifold_ood"], "rand_a"),
            ("gate_multicontrol_linear__random_a", sart["gates"]["gate_multicontrol_linear"], "rand_a"),
        ]
        for aname, gate, mode in arm_specs:
            hits, e_ok, pe_ok, s2_ok, joint_all4, target_dl2_ok = [], [], [], [], [], []
            for idx, x in enumerate(mod_cache):
                if mode == "jacobian":
                    sdir = U_fin @ (U_fin.T @ x["deltas"][v])
                else:
                    sdir = x[mode]

                def _make_edit(d_vec):
                    def _ef(st, bk):
                        before = st[0, -1].detach().clone()
                        g_val = 1.0 if gate is None else float(eval_gate_score(gate, before).item())
                        eff_dose = g_val * dose
                        out_st = st.clone()
                        out_st[0, -1] = calibrated(before, d_vec, target_dose=eff_dose)
                        return out_st
                    return _ef

                ef = _make_edit(sdir)
                kwargs = {"edit_v42_mix_fn": ef} if v == 42 else {"visit_edit_fns": {v: ef}}
                tr_f = _forward_multi_visit(model, x["xr"], **kwargs)
                tr_e = _forward_multi_visit(model, x["xe"], **kwargs)
                tr_2 = _forward_multi_visit(model, x["x2"], **kwargs)
                p = perm_cache[idx % len(perm_cache)]
                tr_pe = _forward_multi_visit(model, p["xpe"], **kwargs)

                dl2_t = delivered_l2(tr_f["prewrites"][v][0, -1], tr_f["postwrites"][v][0, -1])
                target_dl2_ok.append(int(check_dose_tolerance(dl2_t, dose, 0.01)))
                h_hit = int(int(tr_f["logits"][0, -1, :10].argmax()) == x["d_fin"])
                ec = int(int(tr_e["logits"][0, -1, :10].argmax()) == x["r_start"])
                pec = int(int(tr_pe["logits"][0, -1, :10].argmax()) == p["p_start"])
                s2c = int(int(tr_2["logits"][0, -1, :10].argmax()) == x["r_2step"])
                if x["clean_ok"] and x["donor_ok"]:
                    hits.append(h_hit)
                    joint_all4.append(int(h_hit and ec and pec and s2c))
                e_ok.append(ec)
                pe_ok.append(pec)
                s2_ok.append(s2c)

            out["gated_coda_entry_results"][sname]["arms"][aname] = {
                "donor_transfer_qual": round(float(np.mean(hits)), 4),
                "mod10_echo_acc": round(float(np.mean(e_ok)), 4),
                "perm_echo_acc": round(float(np.mean(pe_ok)), 4),
                "mod10_2step_acc": round(float(np.mean(s2_ok)), 4),
                "joint_transfer_and_all3_controls_qual": round(float(np.mean(joint_all4)), 4),
                "target_dose_within_1pct_rate": round(float(np.mean(target_dl2_ok)), 4),
            }

    # --- Part B: Ungated early-pass (V17, V29) & multi-pass (V17+V29) factored steering ---
    s17 = artifacts["sites"]["v17_act_in"]
    s29 = artifacts["sites"]["v29_act_in"]
    U17_bpd = s17["U_bpd_quotient_r"].to(dev)
    P17_null = s17["P_echo_null"].to(dev)
    U29_bpd = s29["U_bpd_quotient_r"].to(dev)

    early_specs = []
    for frac in (0.5, 1.0, 1.5, 2.0, 2.5):
        early_specs.append((f"v17_bpd_nullspace_r16_f{frac:.1f}", (17,), "bpd_q", frac))
        early_specs.append((f"v17_bpd_raw_null_f{frac:.1f}", (17,), "bpd_raw", frac))
        early_specs.append((f"v29_bpd_nullspace_r16_f{frac:.1f}", (29,), "bpd_q", frac))
    for frac in (0.5, 1.0, 1.5, 2.0):
        early_specs.append((f"v17_v29_joint_bpd_null_f{frac:.1f}", (17, 29), "bpd_q", frac))
    for ad_name in ("runon_factored_v17", "runon_factored_v29", "runon_factored_v17_v29", "runon_factored_v17_v29_strongkl"):
        if ad_name in artifacts["early_adapters"]:
            vs = tuple(artifacts["early_adapters"][ad_name]["visits"])
            for frac in (0.5, 1.0, 1.5):
                early_specs.append((f"{ad_name}_f{frac:.1f}", vs, f"adapter:{ad_name}", frac))

    for ename, vs, kind, frac in early_specs:
        hits, e_ok, pe_ok, s2_ok, joint_echo, joint_all4 = [], [], [], [], [], []
        for idx, x in enumerate(mod_cache):
            v_fns = {}
            for v in vs:
                sart = s17 if v == 17 else s29
                dose_v = round(float(frac * sart["median_delta_norm"]), 4)
                rd = x["deltas"][v]
                if kind == "bpd_q":
                    U = U17_bpd if v == 17 else U29_bpd
                    sdir = U @ (U.T @ rd)
                elif kind == "bpd_raw":
                    sdir = P17_null @ rd
                else:
                    ad = artifacts["early_adapters"][kind.split(":", 1)[1]]["adapters"][str(v)]
                    sdir = (rd @ ad["L"].to(dev)) @ ad["R"].to(dev)

                def _mk(dv, td):
                    def _ef(st, bk):
                        out_st = st.clone()
                        out_st[0, -1] = calibrated(st[0, -1], dv, target_dose=td)
                        return out_st
                    return _ef

                v_fns[v] = _mk(sdir, dose_v)

            tr_f = _forward_multi_visit(model, x["xr"], visit_edit_fns=v_fns)
            tr_e = _forward_multi_visit(model, x["xe"], visit_edit_fns=v_fns)
            tr_2 = _forward_multi_visit(model, x["x2"], visit_edit_fns=v_fns)
            p = perm_cache[idx % len(perm_cache)]
            tr_pe = _forward_multi_visit(model, p["xpe"], visit_edit_fns=v_fns)

            h_hit = int(int(tr_f["logits"][0, -1, :10].argmax()) == x["d_fin"])
            ec = int(int(tr_e["logits"][0, -1, :10].argmax()) == x["r_start"])
            pec = int(int(tr_pe["logits"][0, -1, :10].argmax()) == p["p_start"])
            s2c = int(int(tr_2["logits"][0, -1, :10].argmax()) == x["r_2step"])
            if x["clean_ok"] and x["donor_ok"]:
                hits.append(h_hit)
                joint_echo.append(int(h_hit and ec))
                joint_all4.append(int(h_hit and ec and pec and s2c))
            e_ok.append(ec)
            pe_ok.append(pec)
            s2_ok.append(s2c)

        out["ungated_early_multipass_results"][ename] = {
            "visits": list(vs),
            "dose_fraction": frac,
            "donor_transfer_qual": round(float(np.mean(hits)), 4),
            "mod10_echo_acc": round(float(np.mean(e_ok)), 4),
            "perm_echo_acc": round(float(np.mean(pe_ok)), 4),
            "mod10_2step_acc": round(float(np.mean(s2_ok)), 4),
            "joint_transfer_and_echo_qual": round(float(np.mean(joint_echo)), 4),
            "joint_transfer_and_all3_controls_qual": round(float(np.mean(joint_all4)), 4),
        }

    return out


@torch.inference_mode()
def collect_gated_calibration_panel(
    model: MiniInklingModel,
    artifacts: dict,
    public_path: Path,
    oracle_path: Path,
    perm_oracle_path: Path | None,
    out_dir: Path,
    site: str,
    gate_name: str,
    dose_fraction: float,
    seed: int = 20261217,
) -> dict:
    """Run full 128-root 7-arm README-contract physical panel + 3-control OOD specificity audit!

    Applies the EXACT SAME internal-state gate g(h) (with ZERO prompt/token access) to:
      - candidate (`jacobian_native_r16`),
      - matched random controls (`random_a`, `random_b`), AND
      - all unrelated specificity controls (`mod10_echo`, `mod10_2step_final`, and `perm_echo`).
    Also runs ungated `raw_donor_comparator` in lane 6 for direct paired head-to-head comparison!
    """
    t0 = time.monotonic()
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    pub = json.loads(public_path.read_text(encoding="utf-8"))
    orc = json.loads(oracle_path.read_text(encoding="utf-8"))
    validate_oracle(pub, orc)
    pub_sha = digest(pub)

    perm_roots = []
    if perm_oracle_path is not None and perm_oracle_path.exists():
        porc = json.loads(perm_oracle_path.read_text(encoding="utf-8"))
        perm_roots = [r for r in porc["roots"] if r["family"] == "permutation"]

    sart = artifacts["sites"][site]
    v = sart["visit"]
    U_fin = sart["U_fin_r"].to(dev)
    gate = sart["gates"][gate_name] if gate_name != "ungated" else None
    dose = round(float(dose_fraction * sart["median_delta_norm"]), 4)
    rng = np.random.default_rng(seed + v * 1009 + (0 if gate_name == "ungated" else len(gate_name) * 37))

    tok_sha = digest({"vocab": "mini_inkling_fixed_v1", "digits": DIGIT_IDS})
    runtime_id = f"local_torch_{torch.__version__}_{dev.type}_{str(dtype).replace('torch.', '')}"
    cand_sha = digest({"site": site, "gate": gate_name, "method": "jacobian_native_r16", "dose_fraction": dose_fraction, "dose": dose})
    model_id = f"mini_inkling_topology_control:{site}:{gate_name}:jacobian_native_r16"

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
    per_root = []
    n_failed = 0
    g_stats = {"target": [], "mod10_echo": [], "mod10_2step": [], "perm_echo": []}

    for r_idx, r in enumerate(orc["roots"]):
        rid = r["root_id"]
        rc, dc = r["cases"]["recipient"], r["cases"]["donor"]
        rec_ids = encode_root_case("mod10", r["structure"], rc["start"], TOK_QUERY_FINAL)
        don_ids = encode_root_case("mod10", r["structure"], dc["start"], TOK_QUERY_FINAL)
        echo_ids = encode_root_case("mod10", r["structure"], rc["start"], TOK_QUERY_ECHO_START)
        s2_ids = encode_prefix_case("mod10", r["structure"], rc["start"], 2, TOK_QUERY_FINAL)
        rec_ids_sha = digest(rec_ids)

        try:
            x_don = torch.tensor([don_ids], dtype=torch.long, device=dev)
            tr_don = _forward_multi_visit(model, x_don, capture_visits=(v,))
            donor_st = tr_don["captured_states"][v]
            donor_h = donor_st[0, -1].detach().clone()
            donor_nat = tr_don["logits"][0, -1].float().log_softmax(-1)
            donor_g, _, _ = _greedy(donor_nat)
            donor_coda = model.coda_lens(donor_st, donor_st.shape[1] - 1, bank=None).float()[0].log_softmax(-1)[DIGIT_IDS].cpu()
            donor_logit = model.logit_lens(donor_h).float().log_softmax(-1)[DIGIT_IDS].cpu()

            lane_names = ("clean", "zero", "random_a", "random_b", "zero_component", "candidate", "raw_donor_comparator")
            x_rec7 = torch.tensor([rec_ids], dtype=torch.long, device=dev).repeat(7, 1)
            D = donor_h.shape[0]
            rand_a = torch.from_numpy(rng.normal(size=(D,)).astype(np.float32)).to(dev)
            rand_b = torch.from_numpy(rng.normal(size=(D,)).astype(np.float32)).to(dev)

            pre_h, post_h, coda_h, logit_h, dirs = {}, {}, {}, {}, {}

            def _edit_rec7(st: torch.Tensor, bk: torch.Tensor) -> torch.Tensor:
                before = st[:, -1, :].detach().clone()
                pre_h["b"] = before.float().cpu()
                raw_d = donor_h.float() - before[0].float()
                cand_d = U_fin @ (U_fin.T @ raw_d)
                dirs["raw"] = raw_d
                dirs["cand"] = cand_d
                g_val = 1.0 if gate is None else float(eval_gate_score(gate, before[0]).item())
                g_stats["target"].append(g_val)
                eff_d = g_val * dose
                written = st.clone()
                written[0, -1] = before[0]
                written[1, -1] = before[1] + torch.zeros_like(before[1])
                written[2, -1] = calibrated(before[2], rand_a, target_dose=eff_d)
                written[3, -1] = calibrated(before[3], rand_b, target_dose=eff_d)
                written[4, -1] = before[4]
                written[5, -1] = calibrated(before[5], cand_d, target_dose=eff_d)
                # Lane 6 is ALWAYS ungated full-dose raw donor comparator!
                written[6, -1] = calibrated(before[6], raw_d, target_dose=dose)
                post_h["a"] = written[:, -1, :].detach().clone().float().cpu()
                coda_h["lp"] = model.coda_lens(written, written.shape[1] - 1, bank=None).float().log_softmax(-1)[:, DIGIT_IDS].cpu()
                logit_h["lp"] = model.logit_lens(written[:, -1, :]).float().log_softmax(-1)[:, DIGIT_IDS].cpu()
                return written

            kw_rec = {"edit_v42_mix_fn": _edit_rec7} if v == 42 else {"visit_edit_fns": {v: _edit_rec7}}
            tr_rec = _forward_multi_visit(model, x_rec7, **kw_rec)
            before_all, after_all = pre_h["b"], post_h["a"]
            rec_lp = tr_rec["logits"][:, -1, :].float().log_softmax(-1)
            rec_probs = rec_lp.exp()
            clean_sham_gap = float((rec_probs[0] - rec_probs[1]).abs().max().item())

            def _run_ctrl7(ctrl_ids: list[int], bucket_key: str) -> tuple[torch.Tensor, torch.Tensor]:
                xc7 = torch.tensor([ctrl_ids], dtype=torch.long, device=dev).repeat(7, 1)

                def _edit_c(st: torch.Tensor, bk: torch.Tensor) -> torch.Tensor:
                    before = st[:, -1, :].detach().clone()
                    gv = 1.0 if gate is None else float(eval_gate_score(gate, before[0]).item())
                    g_stats[bucket_key].append(gv)
                    ed = gv * dose
                    written = st.clone()
                    written[0, -1] = before[0]
                    written[1, -1] = before[1] + torch.zeros_like(before[1])
                    written[2, -1] = calibrated(before[2], rand_a, target_dose=ed)
                    written[3, -1] = calibrated(before[3], rand_b, target_dose=ed)
                    written[4, -1] = before[4]
                    written[5, -1] = calibrated(before[5], dirs["cand"], target_dose=ed)
                    written[6, -1] = calibrated(before[6], dirs["raw"], target_dose=dose)
                    return written

                kw = {"edit_v42_mix_fn": _edit_c} if v == 42 else {"visit_edit_fns": {v: _edit_c}}
                tr = _forward_multi_visit(model, xc7, **kw)
                lp = tr["logits"][:, -1, :].float().log_softmax(-1)
                return lp, lp.exp()

            echo_lp, echo_probs = _run_ctrl7(echo_ids, "mod10_echo")
            s2_lp, s2_probs = _run_ctrl7(s2_ids, "mod10_2step")
            if perm_roots:
                pr = perm_roots[r_idx % len(perm_roots)]
                pe_ids = encode_root_case("permutation", pr["structure"], pr["cases"]["recipient"]["start"], TOK_QUERY_ECHO_START)
                pe_target = str(pr["cases"]["recipient"]["start"])
                pe_lp, _ = _run_ctrl7(pe_ids, "perm_echo")
            else:
                pe_lp, pe_target = None, None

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
                s2_dig, _, _ = _greedy(s2_lp[idx])
                pe_dig = _greedy(pe_lp[idx])[0] if pe_lp is not None else None
                lane_out[arm] = {
                    "native_greedy": g_dig,
                    "donor_hit": int(g_dig == dc["final"]),
                    "recip_kept": int(g_dig == rc["final"]),
                    "echo_ok": int(eg_dig == str(rc["start"])),
                    "echo_tv": float(0.5 * (echo_probs[idx] - echo_probs[0]).abs().sum().item()),
                    "s2_ok": int(s2_dig == str(rc["intermediate"])),
                    "s2_tv": float(0.5 * (s2_probs[idx] - s2_probs[0]).abs().sum().item()),
                    "perm_echo_ok": int(pe_dig == pe_target) if pe_target is not None else None,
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
            echo_c = lane_out["clean"]["echo_ok"]
            s2_c = lane_out["clean"]["s2_ok"]
            per_root.append({
                "root_id": rid,
                "clean_ok": clean_ok, "donor_ok": donor_ok,
                "qualified": int(clean_ok and donor_ok),
                "quad_qualified": int(clean_ok and donor_ok and echo_c and s2_c),
                "clean_sham_max_abs": clean_sham_gap,
                "lanes": lane_out,
            })
        except Exception as exc:
            n_failed += 1
            per_root.append({"root_id": rid, "status": "failed", "error": str(exc)})

    jsonl_path = out_dir / f"physical_{site}_{gate_name}.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(x, sort_keys=True) for x in physical_rows) + "\n", encoding="utf-8", newline="\n")

    ok_rows = [r for r in per_root if "lanes" in r]
    qual_rows = [r for r in ok_rows if r["qualified"]]
    quad_rows = [r for r in ok_rows if r["quad_qualified"]]

    def _ss(vals: list) -> dict:
        if not vals:
            return {"n_roots": 0, "mean": None, "descriptive_bootstrap_95": [None, None], "positive": 0, "negative": 0, "zero": 0}
        return summarize(vals)

    def _agg(arm: str) -> dict:
        res = {
            "donor_transfer_itt": _ss([r["lanes"][arm]["donor_hit"] for r in ok_rows]),
            "donor_transfer_qual": _ss([r["lanes"][arm]["donor_hit"] for r in qual_rows]),
            "mod10_echo_acc": _ss([r["lanes"][arm]["echo_ok"] for r in ok_rows]),
            "mod10_echo_tv_mean": round(float(np.mean([r["lanes"][arm]["echo_tv"] for r in ok_rows])), 4) if ok_rows else None,
            "mod10_2step_acc": _ss([r["lanes"][arm]["s2_ok"] for r in ok_rows]),
            "mod10_2step_tv_mean": round(float(np.mean([r["lanes"][arm]["s2_tv"] for r in ok_rows])), 4) if ok_rows else None,
            "joint_transfer_and_echo_qual": _ss([int(r["lanes"][arm]["donor_hit"] and r["lanes"][arm]["echo_ok"]) for r in qual_rows]),
            "joint_transfer_echo_and_2step_quad": _ss([
                int(r["lanes"][arm]["donor_hit"] and r["lanes"][arm]["echo_ok"] and r["lanes"][arm]["s2_ok"]) for r in quad_rows
            ]),
            "dose_within_1pct_rate": round(float(np.mean([int(r["lanes"][arm]["dose_within_1pct"]) for r in ok_rows])), 4) if ok_rows else None,
            "max_prewrite_abs": max((r["lanes"][arm]["prewrite_max_abs"] for r in ok_rows), default=0.0),
        }
        if perm_roots:
            res["perm_echo_acc"] = _ss([r["lanes"][arm]["perm_echo_ok"] for r in ok_rows])
        return res

    receipt = {
        "schema_version": 3,
        "evidence_class": "trained_mini_inkling_topology_control",
        "site": site,
        "gate": gate_name,
        "method": "jacobian_native_r16",
        "dose_fraction": dose_fraction,
        "dose_l2": dose,
        "public_sha256": pub_sha,
        "n_roots": len(orc["roots"]),
        "n_failed": n_failed,
        "n_qualified": len(qual_rows),
        "n_quad_qualified": len(quad_rows),
        "clears_93_root_1outlier_sham_threshold": len(qual_rows) >= 93,
        "max_clean_sham_gap": max((r["clean_sham_max_abs"] for r in ok_rows), default=0.0),
        "gate_activation_summary": {
            k: ({"mean": round(float(np.mean(v_l)), 5), "min": round(float(np.min(v_l)), 5), "max": round(float(np.max(v_l)), 5)} if v_l else None)
            for k, v_l in g_stats.items()
        },
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "physical_jsonl_file": jsonl_path.name,
        "physical_jsonl_sha256": hashlib.sha256(jsonl_path.read_bytes()).hexdigest(),
        "arms": {a: _agg(a) for a in ("clean", "zero", "random_a", "random_b", "candidate", "raw_donor_comparator")},
        "head_to_head_qual": {
            "candidate_minus_random_a": _ss([r["lanes"]["candidate"]["donor_hit"] - r["lanes"]["random_a"]["donor_hit"] for r in qual_rows]),
            "sham_random_b_minus_random_a": _ss([r["lanes"]["random_b"]["donor_hit"] - r["lanes"]["random_a"]["donor_hit"] for r in qual_rows]),
            "candidate_minus_raw_transfer": _ss([r["lanes"]["candidate"]["donor_hit"] - r["lanes"]["raw_donor_comparator"]["donor_hit"] for r in qual_rows]),
            "candidate_minus_raw_echo": _ss([r["lanes"]["candidate"]["echo_ok"] - r["lanes"]["raw_donor_comparator"]["echo_ok"] for r in ok_rows]),
            "candidate_minus_raw_2step": _ss([r["lanes"]["candidate"]["s2_ok"] - r["lanes"]["raw_donor_comparator"]["s2_ok"] for r in ok_rows]),
            "candidate_minus_raw_joint_quad": _ss([
                int(r["lanes"]["candidate"]["donor_hit"] and r["lanes"]["candidate"]["echo_ok"] and r["lanes"]["candidate"]["s2_ok"])
                - int(r["lanes"]["raw_donor_comparator"]["donor_hit"] and r["lanes"]["raw_donor_comparator"]["echo_ok"] and r["lanes"]["raw_donor_comparator"]["s2_ok"])
                for r in quad_rows
            ]),
        },
        "per_root": per_root,
        "confirmation_authorized": False,
    }
    rec_path = out_dir / f"p3_cal_receipt_{site}_{gate_name}.json"
    rec_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    def _f(x):
        return f"{x:.3f}" if x is not None else "n/a"
    print(
        f"[p3_cal] {site}/{gate_name} (n_qual={len(qual_rows)}/{len(ok_rows)}, dose={dose}): "
        f"xfer={_f(receipt['arms']['candidate']['donor_transfer_qual']['mean'])} "
        f"echo={_f(receipt['arms']['candidate']['mod10_echo_acc']['mean'])} "
        f"s2={_f(receipt['arms']['candidate']['mod10_2step_acc']['mean'])} "
        f"quad_joint={_f(receipt['arms']['candidate']['joint_transfer_echo_and_2step_quad']['mean'])} | "
        f"raw_xfer={_f(receipt['arms']['raw_donor_comparator']['donor_transfer_qual']['mean'])} "
        f"raw_echo={_f(receipt['arms']['raw_donor_comparator']['mod10_echo_acc']['mean'])} "
        f"raw_s2={_f(receipt['arms']['raw_donor_comparator']['mod10_2step_acc']['mean'])}",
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
    p.add_argument("--perm-oracle", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()

    dev = torch.device(args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    model = load_mini_inkling(args.ckpt, dev)
    fit_orc = json.loads(args.fit_oracle.read_text(encoding="utf-8"))
    dev_orc = json.loads(args.dev_oracle.read_text(encoding="utf-8"))

    args.out.mkdir(parents=True, exist_ok=True)
    artifacts, geom = fit_phase3_artifacts(model, fit_orc, rank=args.rank)
    torch.save(artifacts, args.out / "phase3_artifacts.pt")
    (args.out / "phase3_geometry_audit.json").write_text(json.dumps(geom, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    dev_bench = evaluate_p3_dev_benchmark(model, artifacts, dev_orc)
    (args.out / "phase3_dev_benchmark.json").write_text(json.dumps(dev_bench, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    # Run 128-root calibration panels for ALL 3 gate architectures at V42 (mlp_in, 1.0x) and top 2 at V41 (0.75x)
    cal_panels = [
        ("cal128_v42_manifold_ood", "v42_coda_in_mix", "gate_positive_manifold_ood", 1.00),
        ("cal128_v42_multicontrol", "v42_coda_in_mix", "gate_multicontrol_linear", 1.00),
        ("cal128_v42_binary_echo", "v42_coda_in_mix", "gate_binary_echo", 1.00),
        ("cal128_v41_manifold_ood", "v41_act_in", "gate_positive_manifold_ood", 0.75),
        ("cal128_v41_multicontrol", "v41_act_in", "gate_multicontrol_linear", 0.75),
    ]
    for pname, site, gname, frac in cal_panels:
        collect_gated_calibration_panel(
            model, artifacts, args.cal_public, args.cal_oracle, args.perm_oracle,
            args.out / pname, site=site, gate_name=gname, dose_fraction=frac,
        )


if __name__ == "__main__":
    main()

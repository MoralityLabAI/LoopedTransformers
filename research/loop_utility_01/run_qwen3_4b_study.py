"""Optimized Phase D/E/F study runner for Qwen3-4B on RTX 3050 4 GB (int8_wo_cpu) or RTX 5080 16 GB (native BF16).

Key engineering optimizations (zero approximation to wrapper semantics, all parity-audited):
  1. Native GPU BF16 reference audit streams 1 layer at a time to CUDA (~2s for 3 prompts, <0.6 GiB VRAM).
  2. Under `int8_wo_cpu`, the 4-layer active window (~440 MiB in INT8) stays GPU-resident while
     prelude and coda stream from pinned host RAM ONCE per prompt via `run_coda_batched` across all
     arms + probes, achieving ~0.35s/prompt within ~1.4 GiB peak VRAM!
  3. Emits the exact same JSONL & summary schema as `run_frozen_gpu_study.py` so Phase E/F/H
     tournaments and TraceFixer demos run identically on Qwen3-0.6B and Qwen3-4B.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from lsa.retrofit import RetrofitSpec
from research.loop_utility_01.benchmarks import CHOICE_LABELS, build_dev_suite, suite_manifest
from research.loop_utility_01.features import (
    extract_confidence_features,
    extract_residual_and_weight_features,
    extract_trajectory_and_spectral_features,
    precompute_window_weight_geometry,
)
from research.loop_utility_01.run_frozen_gpu_study import build_arms_for_window, paired_ledger, query_nvidia_smi
from research.loop_utility_01.wrapper import (
    FrozenRecurrenceWrapper,
    Int8WOLinear,
    checkpoint_provenance,
    quantize_decoder_int8_wo,
)


@torch.no_grad()
def bf16_layer_streamed_ref_logits(
    model: nn.Module,
    input_ids_list: list[torch.Tensor],
    cand_ids: torch.Tensor,
    device: str,
    dtype: torch.dtype,
) -> list[torch.Tensor]:
    """Compute exact native BF16 CUDA logits by streaming 1 layer at a time (<0.6 GiB VRAM)."""
    core = model.model
    wrapper = FrozenRecurrenceWrapper(model)
    core.embed_tokens.to(device=device, dtype=dtype)
    if hasattr(core, "rotary_emb"):
        core.rotary_emb.to(device=device)
    ctxs = []
    hiddens = []
    for ids in input_ids_list:
        ids_d = ids.to(device)
        ctx = wrapper.prepare_prefill(ids_d)
        ctxs.append(ctx)
        hiddens.append(ctx.embed_hidden)
    core.embed_tokens.to("cpu")

    for idx in range(len(core.layers)):
        layer = core.layers[idx].to(device=device, dtype=dtype)
        for j in range(len(hiddens)):
            hiddens[j] = wrapper._call_layer(idx, hiddens[j], ctxs[j], past_key_values=None, use_cache=False)
        layer.to("cpu")

    core.norm.to(device=device, dtype=dtype)
    w_cand = model.lm_head.weight.detach().index_select(0, cand_ids.cpu()).to(device=device, dtype=dtype)
    out_logits = []
    for h in hiddens:
        hn = core.norm(h[:, -1, :])
        lg = torch.nn.functional.linear(hn, w_cand).float()[0].detach().cpu()
        out_logits.append(lg)
    core.norm.to("cpu")
    del w_cand, ctxs, hiddens
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return out_logits


def move_window_int8_buffers(model: nn.Module, a: int, b: int, dst: str) -> None:
    """Place INT8 linear buffers for window [a, b] on GPU (`dst='cuda'`) or return them to pinned CPU."""
    for idx in range(a, b + 1):
        layer = model.model.layers[idx]
        for parent, names in (
            (layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
            (layer.mlp, ("gate_proj", "up_proj", "down_proj")),
        ):
            for nm in names:
                mod = getattr(parent, nm, None)
                if isinstance(mod, Int8WOLinear):
                    if dst == "cpu":
                        mod.q_w = mod.q_w.to("cpu").pin_memory() if torch.cuda.is_available() else mod.q_w.to("cpu")
                        mod.scale = mod.scale.to("cpu").pin_memory() if torch.cuda.is_available() else mod.scale.to("cpu")
                    else:
                        mod.q_w = mod.q_w.to(dst)
                        mod.scale = mod.scale.to(dst)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.no_grad()
def run_window_only(
    wrapper: FrozenRecurrenceWrapper,
    ctx,
    z_pre: torch.Tensor,
    spec: RetrofitSpec,
    *,
    early_stop_rel_tol: float | None = None,
    capture_mid_stage1: bool = False,
) -> dict[str, Any]:
    """Execute window recurrence ONLY (returning post-window hidden state for batched coda)."""
    t0 = time.perf_counter()
    a, b = spec.window_start, spec.window_end
    K = spec.stage_budget_k
    window_layers = 0
    stages = [z_pre[0, -1, :].detach().cpu().float()]
    mid_s1_state: torch.Tensor | None = None
    base_end: torch.Tensor | None = None
    h = z_pre
    actual_stages = 0
    early_stopped = False

    if spec.integrator == "baseline" or K == 1:
        h, wv = wrapper.apply_window_once(z_pre, ctx, a, b)
        window_layers += wv
        actual_stages = 1
        base_end = h
        stages.append(h[0, -1, :].detach().cpu().float())

    elif spec.granularity == "window":
        if spec.integrator == "naive":
            for j in range(K):
                h_prev = h
                h, wv = wrapper.apply_window_once(h, ctx, a, b)
                window_layers += wv
                actual_stages = j + 1
                if j == 0:
                    base_end = h
                stages.append(h[0, -1, :].detach().cpu().float())
                if early_stop_rel_tol is not None and j + 1 < K:
                    rel = float((h[0, -1].float() - h_prev[0, -1].float()).norm() / h_prev[0, -1].float().norm().clamp_min(1e-8))
                    if rel < early_stop_rel_tol:
                        early_stopped = True
                        break
        elif spec.integrator in ("euler", "anchored_euler"):
            step_h = 1.0 / float(K)
            for j in range(K):
                h_prev = h
                u_h, wv = wrapper.apply_window_once(h, ctx, a, b)
                window_layers += wv
                if j == 0:
                    base_end = u_h
                h = (h.float() + step_h * (u_h.float() - h.float())).to(z_pre.dtype)
                actual_stages = j + 1
                stages.append(h[0, -1, :].detach().cpu().float())
                if capture_mid_stage1 and j == 0 and K >= 2:
                    mid_s1_state = h.clone()
                if early_stop_rel_tol is not None and j + 1 < K:
                    rel = float((h[0, -1].float() - h_prev[0, -1].float()).norm() / h_prev[0, -1].float().norm().clamp_min(1e-8))
                    if rel < early_stop_rel_tol:
                        early_stopped = True
                        break
            if spec.integrator == "anchored_euler":
                beta = float(spec.anchor_beta)
                h = (beta * base_end.float() + (1.0 - beta) * h.float()).to(z_pre.dtype)
        elif spec.integrator == "rk2_midpoint":
            step_h = 1.0 / float(K)
            for j in range(K):
                u_h, wv1 = wrapper.apply_window_once(h, ctx, a, b)
                window_layers += wv1
                if j == 0:
                    base_end = u_h
                f0 = u_h.float() - h.float()
                h_mid = (h.float() + 0.5 * step_h * f0).to(z_pre.dtype)
                u_mid, wv2 = wrapper.apply_window_once(h_mid, ctx, a, b)
                window_layers += wv2
                f_mid = u_mid.float() - h_mid.float()
                h = (h.float() + step_h * f_mid).to(z_pre.dtype)
                actual_stages = j + 1
                stages.append(h[0, -1, :].detach().cpu().float())
    else:  # layer-mode
        step_h = 1.0 if spec.integrator == "naive" else (1.0 / float(K))
        for layer_idx in range(a, b + 1):
            u_l0: torch.Tensor | None = None
            for j in range(K):
                u_l = wrapper._call_layer(layer_idx, h, ctx, past_key_values=None, use_cache=False)
                window_layers += 1
                if j == 0:
                    u_l0 = u_l
                h = u_l if spec.integrator == "naive" else (h.float() + step_h * (u_l.float() - h.float())).to(z_pre.dtype)
            if spec.integrator == "anchored_euler" and u_l0 is not None:
                beta = float(spec.anchor_beta)
                h = (beta * u_l0.float() + (1.0 - beta) * h.float()).to(z_pre.dtype)
            stages.append(h[0, -1, :].detach().cpu().float())
        actual_stages = K

    return {
        "h_end": h,
        "base_end": base_end,
        "mid_s1_state": mid_s1_state,
        "stage_states_last": stages,
        "window_layers": window_layers,
        "actual_stages": actual_stages,
        "early_stopped": early_stopped,
        "window_ms": (time.perf_counter() - t0) * 1000.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quant", choices=("int8_wo_cpu", "none"), default="int8_wo_cpu")
    parser.add_argument("--n-per-family", type=int, default=64)
    parser.add_argument("--sweep-n-per-family", type=int, default=16)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "receipts")
    args = parser.parse_args()

    model_dir = Path(r"E:\Research_Engine\models\Qwen3-4B")
    primary_win = (15, 18)
    secondary_wins = [(11, 14), (19, 22)]

    smi_before = query_nvidia_smi()
    if smi_before.get("utilization_pct", 0) > 60:
        raise RuntimeError(f"Foreign GPU workload active: {smi_before}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"[LOOP-UTILITY-01 Qwen3-4B] quant={args.quant} device={device} dtype={compute_dtype} n_per_fam={args.n_per_family}", flush=True)

    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    cand_tokens = [tokenizer.encode(" " + c, add_special_tokens=False) for c in CHOICE_LABELS]
    assert all(len(t) == 1 for t in cand_tokens)
    cand_ids = torch.tensor([t[0] for t in cand_tokens], dtype=torch.long, device=device)

    items = build_dev_suite(n_per_family=args.n_per_family)
    man = suite_manifest(items)

    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), local_files_only=True, dtype=compute_dtype, device_map=None
    ).eval()

    quant_audit: dict[str, Any] = {"quant_mode": args.quant, "performed": False}
    if args.quant == "int8_wo_cpu":
        ref_samples = [items[0], items[args.n_per_family], items[2 * args.n_per_family]]
        ref_ids = [tokenizer(it.prompt, return_tensors="pt")["input_ids"] for it in ref_samples]
        t_ref = time.perf_counter()
        ref_logits = bf16_layer_streamed_ref_logits(model, ref_ids, cand_ids, device=device, dtype=compute_dtype)
        ref_s = time.perf_counter() - t_ref
        n_rep = quantize_decoder_int8_wo(model, store_device="cpu", compute_device=device, compute_dtype=compute_dtype)
        # Keep primary window resident on GPU!
        move_window_int8_buffers(model, primary_win[0], primary_win[1], device)
        wrapper_tmp = FrozenRecurrenceWrapper(model)
        diffs = []
        agree = 0
        for ids, ref_lg in zip(ref_ids, ref_logits):
            q_lg = wrapper_tmp.run_arm(
                ids.to(device), RetrofitSpec(primary_win[0], primary_win[1], 1, "window", "baseline"), cand_ids
            ).cand_logits
            diffs.append(round(float((q_lg - ref_lg).abs().max().item()), 6))
            if int(q_lg.argmax().item()) == int(ref_lg.argmax().item()):
                agree += 1
        quant_audit = {
            "quant_mode": "int8_wo_cpu",
            "performed": True,
            "linears_quantized": n_rep,
            "bf16_streamed_ref_seconds": round(ref_s, 2),
            "bf16_vs_int8_max_abs_logit_diffs": diffs,
            "bf16_vs_int8_worst_diff": max(diffs),
            "bf16_vs_int8_pred_agreement": agree / len(ref_samples),
        }
        print(f"[Qwen3-4B BF16-vs-INT8 audit] {quant_audit}", flush=True)
    else:
        model = model.to(device)

    load_s = time.perf_counter() - t_load0
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    wrapper = FrozenRecurrenceWrapper(model)
    prov = checkpoint_provenance(model_dir, model, compute_dtype, device, quant_mode=args.quant)

    # Verify GPU K=1 parity + batched-coda parity!
    parity_rows = []
    for idx_p in (0, args.n_per_family, 2 * args.n_per_family):
        it = items[idx_p]
        enc = tokenizer(it.prompt, return_tensors="pt").to(device)
        rec = wrapper.verify_k1_parity(enc["input_ids"], primary_win[0], primary_win[1], cand_ids=cand_ids, atol=1e-2)
        parity_rows.append({"case_id": it.case_id, "family": it.family, **rec})
    assert all(r["passed"] for r in parity_rows), f"K=1 parity failed: {parity_rows}"

    # Verify batched coda matches single-state coda
    enc0 = tokenizer(items[0].prompt, return_tensors="pt").to(device)
    ctx0 = wrapper.prepare_prefill(enc0["input_ids"])
    zp0, _ = wrapper.run_prelude(ctx0, primary_win[0])
    u0, _ = wrapper.apply_window_once(zp0, ctx0, primary_win[0], primary_win[1])
    lg_single, _ = wrapper.run_coda(u0, ctx0, primary_win[1], cand_ids)
    lg_batch, _ = wrapper.run_coda_batched([u0, u0], ctx0, primary_win[1], cand_ids)
    batch_coda_diff = float((lg_batch[0] - lg_single).abs().max().item())
    batch_coda_pred_match = int(lg_batch[0].argmax().item()) == int(lg_single.argmax().item())
    # In BF16 at logit magnitude ~20, 1 ULP is 0.125 (cuBLAS M=1 vs M=2 kernel rounding); allow <=0.25 + exact argmax!
    assert batch_coda_diff <= 0.25 and batch_coda_pred_match, (
        f"Batched coda parity failed: diff={batch_coda_diff}, pred_match={batch_coda_pred_match}"
    )
    print(f"[Parity] K=1 PASS (worst={max(r['max_native_abs_diff'] for r in parity_rows):.2e}), batched_coda_diff={batch_coda_diff:.2e}", flush=True)

    weight_geom = precompute_window_weight_geometry(model, primary_win[0], primary_win[1], top_r=8)
    # Unembedding rows for cheap observability subspace proxy
    head = model.lm_head
    if isinstance(head, Int8WOLinear):
        idx_c = cand_ids.detach().cpu()
        W_c = head.q_w.index_select(0, idx_c).float() * head.scale.index_select(0, idx_c).float()
    else:
        W_c = head.weight.detach().index_select(0, cand_ids.to(head.weight.device)).cpu().float()
    W_cent = W_c - W_c.mean(dim=0, keepdim=True)
    _, s_w, vh_w = torch.linalg.svd(W_cent, full_matrices=False)
    s_w_pos = s_w[s_w > 1e-6]
    d_obs_unembed = float((s_w_pos.sum().item() ** 2) / max(float((s_w_pos ** 2).sum().item()), 1e-12))

    # ---- Primary Window [15, 18] (all 192 independent roots, batched coda!) ----
    t_prim0 = time.perf_counter()
    a0, b0 = primary_win
    primary_arms = build_arms_for_window(a0, b0, include_rk2=True)
    adapt_spec = RetrofitSpec(a0, b0, 4, "window", "euler", exit_rule="adaptive_rel005")
    all_specs = [("baseline", RetrofitSpec(a0, b0, 1, "window", "baseline"))] + primary_arms + [("euler_win_k4_adapt005", adapt_spec)]
    n_coda = wrapper.n_layers - 1 - b0
    primary_rows: list[dict[str, Any]] = []

    for i, it in enumerate(items):
        t_case0 = time.perf_counter()
        enc = tokenizer(it.prompt, return_tensors="pt").to(device)
        input_ids = enc["input_ids"]
        prompt_len = int(input_ids.shape[1])
        ctx = wrapper.prepare_prefill(input_ids)
        z_pre, n_pre = wrapper.run_prelude(ctx, a0)

        # Run all window arms on GPU-resident [15, 18]
        win_outs: dict[str, dict[str, Any]] = {}
        for aname, spec in all_specs:
            win_outs[aname] = run_window_only(
                wrapper, ctx, z_pre, spec,
                early_stop_rel_tol=0.05 if aname == "euler_win_k4_adapt005" else None,
                capture_mid_stage1=(aname == "euler_win_k3"),
            )

        u_base = win_outs["baseline"]["h_end"]
        z_last = z_pre[0, -1, :].float()
        u_last = u_base[0, -1, :].float()
        f0_last = u_last - z_last
        f0_norm = float(f0_last.norm().item())
        z_norm = float(z_last.norm().item())
        eps = max(1e-2 * z_norm / math.sqrt(float(z_last.numel())), 1e-3)
        v_dir = f0_last / max(f0_norm, 1e-8)

        # Family 3: local_dynamics (2 GPU-resident window probes)
        t_dyn0 = time.perf_counter()
        z_p1 = z_pre.clone(); z_p1[0, -1, :] = (z_last + eps * v_dir).to(z_pre.dtype)
        u_p1, wv1 = wrapper.apply_window_once(z_p1, ctx, a0, b0)
        jvp_dir = ((u_p1[0, -1, :].float() - z_p1[0, -1, :].float()) - f0_last) / eps
        dir_deriv_norm = float(jvp_dir.norm().item())
        dir_rayleigh = float(torch.dot(v_dir, jvp_dir).item())
        dir_ortho_norm = float((jvp_dir - dir_rayleigh * v_dir).norm().item())

        g = torch.Generator(device="cpu").manual_seed(7777 + i)
        r_vec = torch.randn(z_last.numel(), generator=g, dtype=torch.float32).to(device)
        r_vec = r_vec / r_vec.norm().clamp_min(1e-8)
        z_p2 = z_pre.clone(); z_p2[0, -1, :] = (z_last + eps * r_vec).to(z_pre.dtype)
        u_p2, wv2 = wrapper.apply_window_once(z_p2, ctx, a0, b0)
        hutch_lip = float((((u_p2[0, -1, :].float() - z_p2[0, -1, :].float()) - f0_last) / eps).norm().item())
        t_dyn_ms = (time.perf_counter() - t_dyn0) * 1000.0
        f_dyn = {
            "dir_deriv_norm": dir_deriv_norm,
            "dir_rayleigh": dir_rayleigh,
            "dir_ortho_norm": dir_ortho_norm,
            "dir_nonnormal_ratio": dir_ortho_norm / max(dir_deriv_norm, 1e-8),
            "hutch_lip_est": hutch_lip,
            "local_L_hat": max(dir_deriv_norm, hutch_lip),
        }

        # Perturbed state for observability coda sensitivity (batched together with all arms!)
        u_pert_coda = u_base.clone()
        u_pert_coda[0, -1, :] = (u_last + eps * v_dir).to(z_pre.dtype)

        # Stack ALL post-window states for ONE batched coda pass!
        arm_order = [a for a, _ in all_specs]
        batch_states = [win_outs[a]["h_end"] for a in arm_order] + [u_pert_coda]
        has_mid_s1 = win_outs["euler_win_k3"]["mid_s1_state"] is not None
        if has_mid_s1:
            batch_states.append(win_outs["euler_win_k3"]["mid_s1_state"])

        t_coda0 = time.perf_counter()
        batch_logits, nc = wrapper.run_coda_batched(batch_states, ctx, b0, cand_ids)
        coda_ms = (time.perf_counter() - t_coda0) * 1000.0

        logits_by_arm = {a: batch_logits[idx] for idx, a in enumerate(arm_order)}
        lg_base = logits_by_arm["baseline"]
        lg_pert_coda = batch_logits[len(arm_order)]
        lg_mid_s1 = batch_logits[len(arm_order) + 1] if has_mid_s1 else None

        # Family 1, 2, 5, 6
        f_conf = extract_confidence_features(lg_base)
        f_res, f_w = extract_residual_and_weight_features(z_pre[0, -1, :], u_base[0, -1, :], weight_geom, prompt_len)
        dlg = (lg_pert_coda - lg_base) / eps
        top2_idx = torch.topk(lg_base, k=2).indices
        margin_deriv = float((dlg[top2_idx[0]] - dlg[top2_idx[1]]).item())
        f_obs = {
            "coda_sens_inf": float(dlg.abs().max().item()),
            "coda_sens_l2": float(dlg.norm().item()),
            "coda_margin_deriv": margin_deriv,
            "coda_margin_deriv_abs": abs(margin_deriv),
            "d_obs_unembed": d_obs_unembed,
            "unembed_proj_frac_f0": float(((vh_w @ f0_last.detach().cpu()).norm().item()) / max(f0_norm, 1e-8)),
        }

        base_pred, base_margin, base_ent = wrapper._logits_stats(lg_base)
        base_correct = int(base_pred == it.answer_idx)
        base_end_cpu = u_base[0, -1, :].detach().cpu().float()

        arm_records: dict[str, Any] = {}
        arm_traj_feats: dict[str, dict[str, float]] = {}
        arm_spec_feats: dict[str, dict[str, float]] = {}

        for aname, spec in all_specs:
            if aname == "baseline":
                continue
            wo = win_outs[aname]
            lg = logits_by_arm[aname]
            p_i, m_i, e_i = wrapper._logits_stats(lg)
            c_i = int(p_i == it.answer_idx)
            inter_ro = []
            extra_coda_obs = 0
            if aname == "euler_win_k3" and lg_mid_s1 is not None:
                mp, mm, me = wrapper._logits_stats(lg_mid_s1)
                inter_ro.append({"stage": 1, "pred_idx": mp, "margin": mm, "entropy": me})
                extra_coda_obs = nc
            arm_records[aname] = {
                "pred_idx": int(p_i),
                "correct": c_i,
                "signed_u": c_i - base_correct,
                "margin": round(m_i, 6),
                "entropy": round(e_i, 6),
                "cand_logits": [round(float(x), 5) for x in lg.tolist()],
                "actual_stages": int(wo["actual_stages"]),
                "early_stopped": bool(wo["early_stopped"]),
                "total_layer_visits": int(n_pre + wo["window_layers"] + nc + extra_coda_obs),
                "window_layers": int(wo["window_layers"]),
                "coda_layers": int(nc + extra_coda_obs),
                "head_calls": 1 + (1 if extra_coda_obs else 0),
                "wall_ms": round(wo["window_ms"] + coda_ms / len(batch_states), 3),
                "intermediate_readouts": inter_ro,
            }
            if aname in ("naive_win_k2", "euler_win_k2", "euler_win_k3", "euler_win_k4", "anch_win_k2_b05", "rk2_win_k2"):
                fin_cpu = wo["h_end"][0, -1, :].detach().cpu().float()
                t_f, s_f = extract_trajectory_and_spectral_features(
                    wo["stage_states_last"], base_end_cpu, fin_cpu,
                    base_margin, f_obs["coda_sens_inf"], f_dyn["local_L_hat"], spec.stage_budget_k,
                )
                if aname == "euler_win_k3" and inter_ro:
                    ir1 = inter_ro[0]
                    t_f["mid_s1_margin"] = float(ir1["margin"])
                    t_f["mid_s1_entropy"] = float(ir1["entropy"])
                    t_f["mid_s1_flip_from_base"] = 1.0 if int(ir1["pred_idx"]) != base_pred else 0.0
                    t_f["mid_s1_margin_delta"] = float(ir1["margin"] - base_margin)
                arm_traj_feats[aname] = {k: round(float(v), 6) for k, v in t_f.items()}
                arm_spec_feats[aname] = {k: round(float(v), 6) for k, v in s_f.items()}

        primary_rows.append({
            "case_id": it.case_id,
            "root_id": it.root_id,
            "family": it.family,
            "subfamily": it.subfamily,
            "answer_idx": it.answer_idx,
            "prompt_len": prompt_len,
            "window": [a0, b0],
            "base_pred_idx": int(base_pred),
            "base_correct": base_correct,
            "base_margin": round(base_margin, 6),
            "base_entropy": round(base_ent, 6),
            "base_logits": [round(float(x), 5) for x in lg_base.tolist()],
            "base_layer_visits": int(wrapper.n_layers),
            "base_wall_ms": round((time.perf_counter() - t_case0) * 1000.0 / len(all_specs), 3),
            "features": {
                "confidence": {k: round(float(v), 6) for k, v in f_conf.items()},
                "residual_geometry": {k: round(float(v), 6) for k, v in f_res.items()},
                "weight_geometry": {k: round(float(v), 6) for k, v in f_w.items()},
                "local_dynamics": {k: round(float(v), 6) for k, v in f_dyn.items()},
                "observability": {k: round(float(v), 6) for k, v in f_obs.items()},
                "trajectory_by_arm": arm_traj_feats,
                "spectral_by_arm": arm_spec_feats,
                "probe_costs": {
                    "local_dynamics_layers": int(wv1 + wv2),
                    "local_dynamics_ms": round(t_dyn_ms, 3),
                    "observability_coda_layers": int(nc),
                    "observability_head_calls": 1,
                },
            },
            "arms": arm_records,
        })
        if (i + 1) % 16 == 0 or (i + 1) == len(items):
            print(f"  [Qwen3-4B primary {primary_win}] {i + 1}/{len(items)} done ({time.perf_counter() - t_prim0:.1f}s)", flush=True)

    # Return primary window buffers to CPU before secondary windows
    if args.quant == "int8_wo_cpu":
        move_window_int8_buffers(model, a0, b0, "cpu")

    # ---- Secondary windows [11, 14] and [19, 22] ----
    sec_items = (
        items[:args.sweep_n_per_family]
        + items[args.n_per_family:args.n_per_family + args.sweep_n_per_family]
        + items[2 * args.n_per_family:2 * args.n_per_family + args.sweep_n_per_family]
    )
    secondary_summaries: dict[str, Any] = {}
    for wa, wb in secondary_wins:
        if args.quant == "int8_wo_cpu":
            move_window_int8_buffers(model, wa, wb, device)
        t_w0 = time.perf_counter()
        w_arms = [("baseline", RetrofitSpec(wa, wb, 1, "window", "baseline"))] + build_arms_for_window(wa, wb, include_rk2=False)
        w_rows = []
        for it in sec_items:
            enc = tokenizer(it.prompt, return_tensors="pt").to(device)
            ctx = wrapper.prepare_prefill(enc["input_ids"])
            zp, n_pre_w = wrapper.run_prelude(ctx, wa)
            w_outs = {an: run_window_only(wrapper, ctx, zp, sp) for an, sp in w_arms}
            an_order = [an for an, _ in w_arms]
            b_lgs, nc_w = wrapper.run_coda_batched([w_outs[an]["h_end"] for an in an_order], ctx, wb, cand_ids)
            bp = int(b_lgs[0].argmax().item())
            a_rec = {}
            for j, an in enumerate(an_order[1:], start=1):
                pj = int(b_lgs[j].argmax().item())
                a_rec[an] = {
                    "pred_idx": pj,
                    "correct": int(pj == it.answer_idx),
                    "total_layer_visits": int(n_pre_w + w_outs[an]["window_layers"] + nc_w),
                    "wall_ms": round(w_outs[an]["window_ms"], 3),
                }
            w_rows.append({
                "root_id": it.root_id, "family": it.family,
                "base_pred_idx": bp, "base_correct": int(bp == it.answer_idx), "arms": a_rec,
            })
        if args.quant == "int8_wo_cpu":
            move_window_int8_buffers(model, wa, wb, "cpu")
        w_key = f"w_{wa}_{wb}"
        secondary_summaries[w_key] = {
            "window": [wa, wb], "n_cases": len(w_rows), "elapsed_s": round(time.perf_counter() - t_w0, 2),
            "arms": {an: paired_ledger(w_rows, an) for an, _ in w_arms[1:]},
        }
        print(f"  [Qwen3-4B secondary {(wa, wb)}] {len(w_rows)} cases done ({secondary_summaries[w_key]['elapsed_s']}s)", flush=True)

    all_primary_arm_names = [a for a, _ in all_specs if a != "baseline"]
    primary_overall = {a: paired_ledger(primary_rows, a) for a in all_primary_arm_names}
    primary_by_family = {}
    for fam in ("arithmetic_chain", "symbolic_state", "knowledge_mc"):
        f_rows = [r for r in primary_rows if r["family"] == fam]
        primary_by_family[fam] = {a: paired_ledger(f_rows, a) for a in all_primary_arm_names}

    peak_vram_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if device == "cuda" else 0.0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.out_dir / "cases_qwen3_4b.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in primary_rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")

    summary = {
        "evidence_class": "development_only_empirical_receipt; confirmation_unopened",
        "model_key": "qwen3_4b",
        "quant_mode": args.quant,
        "hardware_note": (
            "Native BF16 on RTX 5080 16 GB"
            if args.quant == "none"
            else "CPU-streamed per-row symmetric INT8 (GPU-resident 4-layer window, batched coda) on local RTX 3050 4 GB; RTX 5080 16 GB not attached to this host (run with --quant none on 5080)."
        ),
        "provenance": prov,
        "suite_manifest": man,
        "gpu_preflight_before": smi_before,
        "gpu_after": query_nvidia_smi(),
        "peak_torch_allocated_mib": round(peak_vram_mb, 2),
        "load_seconds": round(load_s, 3),
        "primary_elapsed_seconds": round(time.perf_counter() - t_prim0, 2),
        "quant_parity_audit": quant_audit,
        "gpu_k1_parity": parity_rows,
        "batched_coda_max_abs_diff": round(batch_coda_diff, 6),
        "weight_geometry_summary": {k: v for k, v in weight_geom.items() if k != "basis"},
        "primary_window": list(primary_win),
        "primary_overall": primary_overall,
        "primary_by_family": primary_by_family,
        "secondary_windows": secondary_summaries,
        "cases_jsonl": jsonl_path.name,
    }
    sum_path = args.out_dir / "summary_qwen3_4b.json"
    sum_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"\n=== qwen3_4b PRIMARY WINDOW {primary_win} (n={len(primary_rows)}, peak_vram={peak_vram_mb:.1f} MiB) ===", flush=True)
    print(f"{'Arm':<24} {'Base':>6} {'Cand':>6} {'Net':>7} {'n01':>4} {'n10':>4} {'Churn':>6} {'Oracle+':>7} {'Layers':>6}", flush=True)
    for a in all_primary_arm_names:
        m = primary_overall[a]
        print(
            f"{a:<24} {m['base_acc']*100:5.1f}% {m['cand_acc']*100:5.1f}% "
            f"{m['net_change_case']*100:+6.2f}% {m['n01']:4d} {m['n10']:4d} "
            f"{m['churn_mass']*100:5.1f}% {m['oracle_headroom_over_base']*100:+6.2f}% {m['mean_layer_visits']:6.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()

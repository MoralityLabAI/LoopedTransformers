"""Phase D/E/F GPU study runner for frozen-checkpoint recurrence on Qwen3-0.6B and Qwen3-4B.

Captures:
  - Hardware & foreign-workload preflight receipt (`nvidia-smi`)
  - GPU K=1 parity + deterministic double replay (+ BF16 CPU vs INT8-WO audit when quantized)
  - Full paired correctness transition tables (n00, n01, n10, n11) + correctness-tie output changes
    across all predeclared windows and arms (including catastrophic regressions!)
  - All 8 mechanistic & Transcendgram/spectral feature families with exact cost accounting on the
    primary predeclared window (`[12, 15]` for Qwen3-0.6B; `[15, 18]` for Qwen3-4B)
  - Raw immutable per-case JSONL receipts + aggregated JSON summary.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import subprocess
import time
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lsa.retrofit import RetrofitSpec
from research.loop_utility_01.benchmarks import CHOICE_LABELS, build_dev_suite, suite_manifest
from research.loop_utility_01.features import (
    extract_confidence_features,
    extract_local_dynamics_and_observability,
    extract_residual_and_weight_features,
    extract_trajectory_and_spectral_features,
    precompute_window_weight_geometry,
)
from research.loop_utility_01.wrapper import (
    FrozenRecurrenceWrapper,
    checkpoint_provenance,
    quantize_decoder_int8_wo,
)


MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "qwen3_0p6b": {
        "model_dir": r"E:\Research_Engine\models\Qwen3-0.6B",
        "default_quant": "none",
        "primary_window": (12, 15),
        "sweep_windows": [(8, 11), (12, 15), (16, 19), (20, 23)],
    },
    "qwen3_1p7b": {
        "model_dir": r"E:\Research_Engine\models\Qwen3-1.7B",
        "default_quant": "int8_wo_gpu",
        "primary_window": (12, 15),
        "sweep_windows": [(12, 15)],
    },
    "qwen3_4b": {
        "model_dir": r"E:\Research_Engine\models\Qwen3-4B",
        "default_quant": "int8_wo_cpu",
        "primary_window": (15, 18),  # Chen et al. arXiv:2605.23872 Qwen3-4B canonical window
        "sweep_windows": [(11, 14), (15, 18), (19, 22)],
    },
}


def query_nvidia_smi() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return {
            "gpu_name": parts[0],
            "memory_used_mib": int(parts[1]),
            "memory_total_mib": int(parts[2]),
            "utilization_pct": int(parts[3]),
            "temperature_c": int(parts[4]),
        }
    except Exception as exc:
        return {"error": str(exc)}


def build_arms_for_window(a: int, b: int, include_rk2: bool = True) -> list[tuple[str, RetrofitSpec]]:
    arms = [
        ("naive_win_k2", RetrofitSpec(a, b, 2, "window", "naive")),
        ("naive_win_k3", RetrofitSpec(a, b, 3, "window", "naive")),
        ("euler_win_k2", RetrofitSpec(a, b, 2, "window", "euler")),
        ("euler_win_k3", RetrofitSpec(a, b, 3, "window", "euler")),
        ("euler_win_k4", RetrofitSpec(a, b, 4, "window", "euler")),
        ("euler_lay_k2", RetrofitSpec(a, b, 2, "layer", "euler")),
        ("euler_lay_k3", RetrofitSpec(a, b, 3, "layer", "euler")),
        ("anch_win_k2_b05", RetrofitSpec(a, b, 2, "window", "anchored_euler", anchor_beta=0.5, reuse_stage0_anchor=True)),
        ("anch_win_k3_b05", RetrofitSpec(a, b, 3, "window", "anchored_euler", anchor_beta=0.5, reuse_stage0_anchor=True)),
    ]
    if include_rk2:
        arms.append(("rk2_win_k2", RetrofitSpec(a, b, 2, "window", "rk2_midpoint")))
    return arms


def paired_ledger(rows: list[dict[str, Any]], arm_key: str) -> dict[str, Any]:
    """Compute exact LSA-02U paired transition statistics (root-macro & case-weighted)."""
    n00 = n01 = n10 = n11 = 0
    ties_00_changed = 0
    ties_11_changed = 0
    root_utils: dict[str, list[int]] = {}
    layer_visits: list[int] = []
    wall_ms: list[float] = []

    for r in rows:
        cb = int(r["base_correct"])
        arm = r["arms"][arm_key]
        cm = int(arm["correct"])
        if cb == 0 and cm == 0:
            n00 += 1
            if int(arm["pred_idx"]) != int(r["base_pred_idx"]):
                ties_00_changed += 1
        elif cb == 0 and cm == 1:
            n01 += 1
        elif cb == 1 and cm == 0:
            n10 += 1
        else:
            n11 += 1
            if int(arm["pred_idx"]) != int(r["base_pred_idx"]):
                ties_11_changed += 1
        root_utils.setdefault(r["root_id"], []).append(cm - cb)
        layer_visits.append(int(arm["total_layer_visits"]))
        wall_ms.append(float(arm["wall_ms"]))

    n = n00 + n01 + n10 + n11
    root_means = [float(np.mean(v)) for v in root_utils.values()]
    churn = n01 + n10
    return {
        "n_cases": n,
        "n_roots": len(root_utils),
        "n00": n00,
        "n01": n01,
        "n10": n10,
        "n11": n11,
        "base_acc": (n10 + n11) / n if n else 0.0,
        "cand_acc": (n01 + n11) / n if n else 0.0,
        "net_change_case": (n01 - n10) / n if n else 0.0,
        "net_change_root_macro": float(np.mean(root_means)) if root_means else 0.0,
        "repair_mass": n01 / n if n else 0.0,
        "regression_mass": n10 / n if n else 0.0,
        "churn_mass": churn / n if n else 0.0,
        "beneficial_frac": (n01 / churn) if churn > 0 else None,
        "cond_repair": (n01 / (n00 + n01)) if (n00 + n01) > 0 else None,
        "cond_regression": (n10 / (n10 + n11)) if (n10 + n11) > 0 else None,
        "oracle_acc": (n01 + n10 + n11) / n if n else 0.0,
        "oracle_headroom_over_base": n01 / n if n else 0.0,
        "oracle_headroom_over_cand": n10 / n if n else 0.0,
        "ties_00_changed": ties_00_changed,
        "ties_11_changed": ties_11_changed,
        "mean_layer_visits": float(np.mean(layer_visits)) if layer_visits else 0.0,
        "mean_wall_ms": float(np.mean(wall_ms)) if wall_ms else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(MODEL_PRESETS.keys()), required=True)
    parser.add_argument("--quant", choices=("auto", "none", "int8_wo_gpu", "int8_wo_cpu"), default="auto")
    parser.add_argument("--n-per-family", type=int, default=96)
    parser.add_argument("--sweep-n-per-family", type=int, default=32, help="Roots/family for secondary windows")
    parser.add_argument("--all-windows-full", action="store_true", help="Run full n_per_family on all windows")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "receipts")
    args = parser.parse_args()

    preset = MODEL_PRESETS[args.model]
    model_dir = Path(preset["model_dir"])
    quant_mode = preset["default_quant"] if args.quant == "auto" else args.quant
    primary_win = tuple(preset["primary_window"])
    sweep_windows = [tuple(w) for w in preset["sweep_windows"]]

    smi_before = query_nvidia_smi()
    if smi_before.get("utilization_pct", 0) > 60:
        raise RuntimeError(f"Foreign GPU workload active ({smi_before}); aborting to avoid interference.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"[LOOP-UTILITY-01] model={args.model} dir={model_dir} quant={quant_mode} device={device} dtype={compute_dtype}", flush=True)
    print(f"[GPU preflight] {smi_before}", flush=True)

    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    cand_tokens = [tokenizer.encode(" " + c, add_special_tokens=False) for c in CHOICE_LABELS]
    assert all(len(t) == 1 for t in cand_tokens), f"Non-single-token choices: {cand_tokens}"
    cand_ids = torch.tensor([t[0] for t in cand_tokens], dtype=torch.long, device=device)

    items = build_dev_suite(n_per_family=args.n_per_family)
    man = suite_manifest(items)

    # Load model on CPU first (to allow BF16 parity audit before INT8 quantization if quantized!)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        dtype=compute_dtype,
        device_map=None,
    ).eval()

    quant_audit: dict[str, Any] = {"quant_mode": quant_mode, "performed": False}
    if quant_mode != "none":
        # Audit BF16 CPU reference logits on 3 prompts (1 per family) BEFORE quantizing
        ref_samples = [items[0], items[args.n_per_family], items[2 * args.n_per_family]]
        ref_logits_list = []
        with torch.no_grad():
            for it in ref_samples:
                enc = tokenizer(it.prompt, return_tensors="pt")
                lg = model(input_ids=enc["input_ids"], use_cache=False).logits[0, -1, :].float()
                ref_logits_list.append(lg.index_select(0, cand_ids.cpu()))
        store_dev = "cpu" if quant_mode == "int8_wo_cpu" else device
        n_rep = quantize_decoder_int8_wo(model, store_device=store_dev, compute_device=device, compute_dtype=compute_dtype)
        # Re-score the same 3 prompts after quantization
        diffs = []
        pred_agree = 0
        wrapper_tmp = FrozenRecurrenceWrapper(model)
        with torch.no_grad():
            for it, ref_lg in zip(ref_samples, ref_logits_list):
                enc = tokenizer(it.prompt, return_tensors="pt").to(device)
                q_lg = wrapper_tmp.run_arm(
                    enc["input_ids"],
                    RetrofitSpec(primary_win[0], primary_win[1], 1, "window", "baseline"),
                    cand_ids,
                ).cand_logits
                diffs.append(float((q_lg - ref_lg).abs().max().item()))
                if int(q_lg.argmax().item()) == int(ref_lg.argmax().item()):
                    pred_agree += 1
        quant_audit = {
            "quant_mode": quant_mode,
            "performed": True,
            "linears_quantized": n_rep,
            "n_audit_prompts": len(ref_samples),
            "bf16_vs_int8_max_abs_logit_diffs": diffs,
            "bf16_vs_int8_worst_diff": max(diffs),
            "bf16_vs_int8_pred_agreement": pred_agree / len(ref_samples),
        }
        print(f"[INT8-WO parity audit] {quant_audit}")
    else:
        model = model.to(device)

    load_s = time.perf_counter() - t_load0
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    wrapper = FrozenRecurrenceWrapper(model)
    prov = checkpoint_provenance(model_dir, model, compute_dtype, device, quant_mode=quant_mode)

    # GPU K=1 parity & deterministic double replay qualification
    parity_rows = []
    parity_atol = 1e-2 if compute_dtype == torch.bfloat16 else 1e-4
    for idx_p in (0, args.n_per_family, 2 * args.n_per_family):
        it = items[idx_p]
        enc = tokenizer(it.prompt, return_tensors="pt").to(device)
        rec = wrapper.verify_k1_parity(enc["input_ids"], primary_win[0], primary_win[1], cand_ids=cand_ids, atol=parity_atol)
        parity_rows.append({"case_id": it.case_id, "family": it.family, **rec})
    if not all(r["passed"] for r in parity_rows):
        raise RuntimeError(f"GPU K=1 parity FAILED: {parity_rows}")
    print(f"[GPU K=1 parity] PASS ({len(parity_rows)}/3, worst_diff={max(r['max_native_abs_diff'] for r in parity_rows):.2e})")

    # Precompute weight geometry for the primary window ONCE
    weight_geom = precompute_window_weight_geometry(model, primary_win[0], primary_win[1], top_r=8)
    print(f"[Weight geometry] window={primary_win} precomputed in {weight_geom['precompute_ms']} ms")

    # ---- Phase 1: Primary window full run (all n_per_family * 3 roots, all arms + all 8 feature families) ----
    t_prim0 = time.perf_counter()
    a0, b0 = primary_win
    primary_arms = build_arms_for_window(a0, b0, include_rk2=True)
    primary_rows: list[dict[str, Any]] = []

    for i, it in enumerate(items):
        enc = tokenizer(it.prompt, return_tensors="pt").to(device)
        input_ids = enc["input_ids"]
        prompt_len = int(input_ids.shape[1])
        ctx = wrapper.prepare_prefill(input_ids)
        z_pre, n_pre = wrapper.run_prelude(ctx, a0)

        # Baseline K=1 (shared stage-0 endpoint U_I(z_pre)!)
        base_spec = RetrofitSpec(a0, b0, 1, "window", "baseline")
        r_base = wrapper.run_arm_from_prelude(ctx, z_pre, n_pre, base_spec, cand_ids, record_stages=True)
        # Re-obtain tensor u_base on device for directional probes (1 window pass, or save from apply_window_once)
        u_base_dev, _ = wrapper.apply_window_once(z_pre, ctx, a0, b0)

        # Family 1: confidence; Family 2: residual_geometry; Family 6: weight_geometry
        f_conf = extract_confidence_features(r_base.cand_logits)
        f_res, f_w = extract_residual_and_weight_features(
            z_pre[0, -1, :], u_base_dev[0, -1, :], weight_geom, prompt_len
        )
        # Family 3: local_dynamics; Family 5: observability (explicitly costed!)
        f_dyn, f_obs, probe_costs = extract_local_dynamics_and_observability(
            wrapper, ctx, z_pre, u_base_dev, r_base.cand_logits, a0, b0, cand_ids, seed=i
        )

        arm_records: dict[str, Any] = {}
        arm_traj_feats: dict[str, dict[str, float]] = {}
        arm_spec_feats: dict[str, dict[str, float]] = {}

        for arm_name, spec in primary_arms:
            # Enable costed intermediate coda readout on euler_win_k3 to collect Z_mid readout features!
            do_inter_coda = (arm_name == "euler_win_k3")
            res = wrapper.run_arm_from_prelude(
                ctx, z_pre, n_pre, spec, cand_ids, record_stages=True, intermediate_coda=do_inter_coda
            )
            correct = int(res.pred_idx == it.answer_idx)
            arm_rec: dict[str, Any] = {
                "pred_idx": int(res.pred_idx),
                "correct": correct,
                "signed_u": correct - int(r_base.pred_idx == it.answer_idx),
                "margin": round(res.margin, 6),
                "entropy": round(res.entropy, 6),
                "cand_logits": [round(float(x), 5) for x in res.cand_logits.tolist()],
                "actual_stages": int(res.actual_stages),
                "total_layer_visits": int(res.ledger.total_layer_visits),
                "window_layers": int(res.ledger.window_layers),
                "coda_layers": int(res.ledger.coda_layers),
                "head_calls": int(res.ledger.head_calls),
                "wall_ms": round(res.ledger.wall_ms, 3),
                "intermediate_readouts": res.intermediate_readouts,
            }
            arm_records[arm_name] = arm_rec

            # Extract trajectory & spectral/Transcendgram features for key arms
            if arm_name in ("naive_win_k2", "euler_win_k2", "euler_win_k3", "euler_win_k4", "anch_win_k2_b05", "rk2_win_k2"):
                t_f, s_f = extract_trajectory_and_spectral_features(
                    res.stage_states_last,
                    r_base.final_endpoint_last,
                    res.final_endpoint_last,
                    r_base.margin,
                    f_obs["coda_sens_inf"],
                    f_dyn["local_L_hat"],
                    spec.stage_budget_k,
                )
                # For euler_win_k3, also attach Z_mid stage-1 margin & flip indicator!
                if arm_name == "euler_win_k3" and res.intermediate_readouts:
                    ir1 = res.intermediate_readouts[0]
                    t_f["mid_s1_margin"] = float(ir1["margin"])
                    t_f["mid_s1_entropy"] = float(ir1["entropy"])
                    t_f["mid_s1_flip_from_base"] = 1.0 if int(ir1["pred_idx"]) != int(r_base.pred_idx) else 0.0
                    t_f["mid_s1_margin_delta"] = float(ir1["margin"] - r_base.margin)
                arm_traj_feats[arm_name] = {k: round(float(v), 6) for k, v in t_f.items()}
                arm_spec_feats[arm_name] = {k: round(float(v), 6) for k, v in s_f.items()}

        # Adaptive early-exit arm on euler_win_k4 (stop if rel_step < 0.05)
        adapt_spec = RetrofitSpec(a0, b0, 4, "window", "euler", exit_rule="adaptive_rel005")
        r_adapt = wrapper.run_arm_from_prelude(
            ctx, z_pre, n_pre, adapt_spec, cand_ids, record_stages=False, early_stop_rel_tol=0.05
        )
        c_ad = int(r_adapt.pred_idx == it.answer_idx)
        arm_records["euler_win_k4_adapt005"] = {
            "pred_idx": int(r_adapt.pred_idx),
            "correct": c_ad,
            "signed_u": c_ad - int(r_base.pred_idx == it.answer_idx),
            "margin": round(r_adapt.margin, 6),
            "entropy": round(r_adapt.entropy, 6),
            "cand_logits": [round(float(x), 5) for x in r_adapt.cand_logits.tolist()],
            "actual_stages": int(r_adapt.actual_stages),
            "early_stopped": bool(r_adapt.early_stopped),
            "total_layer_visits": int(r_adapt.ledger.total_layer_visits),
            "window_layers": int(r_adapt.ledger.window_layers),
            "coda_layers": int(r_adapt.ledger.coda_layers),
            "head_calls": int(r_adapt.ledger.head_calls),
            "wall_ms": round(r_adapt.ledger.wall_ms, 3),
        }

        primary_rows.append({
            "case_id": it.case_id,
            "root_id": it.root_id,
            "family": it.family,
            "subfamily": it.subfamily,
            "answer_idx": it.answer_idx,
            "prompt_len": prompt_len,
            "window": [a0, b0],
            "base_pred_idx": int(r_base.pred_idx),
            "base_correct": int(r_base.pred_idx == it.answer_idx),
            "base_margin": round(r_base.margin, 6),
            "base_entropy": round(r_base.entropy, 6),
            "base_logits": [round(float(x), 5) for x in r_base.cand_logits.tolist()],
            "base_layer_visits": int(r_base.ledger.total_layer_visits),
            "base_wall_ms": round(r_base.ledger.wall_ms, 3),
            "features": {
                "confidence": {k: round(float(v), 6) for k, v in f_conf.items()},
                "residual_geometry": {k: round(float(v), 6) for k, v in f_res.items()},
                "weight_geometry": {k: round(float(v), 6) for k, v in f_w.items()},
                "local_dynamics": {k: round(float(v), 6) for k, v in f_dyn.items()},
                "observability": {k: round(float(v), 6) for k, v in f_obs.items()},
                "trajectory_by_arm": arm_traj_feats,
                "spectral_by_arm": arm_spec_feats,
                "probe_costs": probe_costs,
            },
            "arms": arm_records,
        })
        if (i + 1) % 16 == 0 or (i + 1) == len(items):
            el = time.perf_counter() - t_prim0
            print(f"  [primary {primary_win}] {i + 1}/{len(items)} done ({el:.1f}s)", flush=True)

    # ---- Phase 2: Secondary windows sweep (testing sensitivity to window depth!) ----
    secondary_summaries: dict[str, Any] = {}
    sec_items = items if args.all_windows_full else (
        items[:args.sweep_n_per_family]
        + items[args.n_per_family:args.n_per_family + args.sweep_n_per_family]
        + items[2 * args.n_per_family:2 * args.n_per_family + args.sweep_n_per_family]
    )
    for win in sweep_windows:
        if win == primary_win:
            continue
        wa, wb = win
        w_key = f"w_{wa}_{wb}"
        t_w0 = time.perf_counter()
        w_arms = build_arms_for_window(wa, wb, include_rk2=False)
        w_rows = []
        for it in sec_items:
            enc = tokenizer(it.prompt, return_tensors="pt").to(device)
            ctx = wrapper.prepare_prefill(enc["input_ids"])
            z_pre, n_pre = wrapper.run_prelude(ctx, wa)
            r_b = wrapper.run_arm_from_prelude(
                ctx, z_pre, n_pre, RetrofitSpec(wa, wb, 1, "window", "baseline"), cand_ids, record_stages=False
            )
            a_rec = {}
            for arm_name, spec in w_arms:
                res = wrapper.run_arm_from_prelude(ctx, z_pre, n_pre, spec, cand_ids, record_stages=False)
                a_rec[arm_name] = {
                    "pred_idx": int(res.pred_idx),
                    "correct": int(res.pred_idx == it.answer_idx),
                    "total_layer_visits": int(res.ledger.total_layer_visits),
                    "wall_ms": round(res.ledger.wall_ms, 3),
                }
            w_rows.append({
                "root_id": it.root_id,
                "family": it.family,
                "base_pred_idx": int(r_b.pred_idx),
                "base_correct": int(r_b.pred_idx == it.answer_idx),
                "arms": a_rec,
            })
        secondary_summaries[w_key] = {
            "window": [wa, wb],
            "n_cases": len(w_rows),
            "elapsed_s": round(time.perf_counter() - t_w0, 2),
            "arms": {arm_name: paired_ledger(w_rows, arm_name) for arm_name, _ in w_arms},
        }
        print(f"  [secondary {win}] {len(w_rows)} cases done ({secondary_summaries[w_key]['elapsed_s']}s)", flush=True)

    # Aggregate primary window ledgers overall + by family
    all_primary_arm_names = [a for a, _ in primary_arms] + ["euler_win_k4_adapt005"]
    primary_overall = {a: paired_ledger(primary_rows, a) for a in all_primary_arm_names}
    primary_by_family: dict[str, dict[str, Any]] = {}
    for fam in ("arithmetic_chain", "symbolic_state", "knowledge_mc"):
        f_rows = [r for r in primary_rows if r["family"] == fam]
        primary_by_family[fam] = {a: paired_ledger(f_rows, a) for a in all_primary_arm_names}

    peak_vram_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if device == "cuda" else 0.0
    smi_after = query_nvidia_smi()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.out_dir / f"cases_{args.model}.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in primary_rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")

    summary = {
        "evidence_class": "development_only_empirical_receipt; confirmation_unopened",
        "model_key": args.model,
        "quant_mode": quant_mode,
        "hardware_note": (
            "Native BF16 on local RTX 3050 4 GB"
            if quant_mode == "none" and device == "cuda"
            else f"Bounded {quant_mode} on local RTX 3050 4 GB (RTX 5080 16 GB not attached to this host; native BF16 script ready via --quant none)"
        ),
        "provenance": prov,
        "suite_manifest": man,
        "gpu_preflight_before": smi_before,
        "gpu_after": smi_after,
        "peak_torch_allocated_mib": round(peak_vram_mb, 2),
        "load_seconds": round(load_s, 3),
        "primary_elapsed_seconds": round(time.perf_counter() - t_prim0, 2),
        "quant_parity_audit": quant_audit,
        "gpu_k1_parity": parity_rows,
        "weight_geometry_summary": {k: v for k, v in weight_geom.items() if k != "basis"},
        "primary_window": list(primary_win),
        "primary_overall": primary_overall,
        "primary_by_family": primary_by_family,
        "secondary_windows": secondary_summaries,
        "cases_jsonl": jsonl_path.name,
    }
    sum_path = args.out_dir / f"summary_{args.model}.json"
    sum_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Concise table printout
    print(f"\n=== {args.model} PRIMARY WINDOW {primary_win} (n={len(primary_rows)}, peak_vram={peak_vram_mb:.1f} MiB) ===")
    print(f"{'Arm':<24} {'Base':>6} {'Cand':>6} {'Net':>7} {'n01':>4} {'n10':>4} {'Churn':>6} {'Oracle+':>7} {'Layers':>6}")
    for a in all_primary_arm_names:
        m = primary_overall[a]
        print(
            f"{a:<24} {m['base_acc']*100:5.1f}% {m['cand_acc']*100:5.1f}% "
            f"{m['net_change_case']*100:+6.2f}% {m['n01']:4d} {m['n10']:4d} "
            f"{m['churn_mass']*100:5.1f}% {m['oracle_headroom_over_base']*100:+6.2f}% {m['mean_layer_visits']:6.1f}"
        )


if __name__ == "__main__":
    main()

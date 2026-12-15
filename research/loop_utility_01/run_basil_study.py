"""Phase G: Native trained recurrence study on Rhine-AI/basil-1b and basil-1b-tsd.

Evaluates native P2 C5^K D7 recurrence across K in {1, 2, 3, 4, 6, 8} under deterministic
s_0 noise on the exact same 3-family benign benchmark suite (arithmetic_chain, symbolic_state,
knowledge_mc), capturing paired transitions (n00, n01, n10, n11), churn, regression rates,
latent trajectory stability, spectral/Transcendgram descriptors, and utility predictability.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
import types
from typing import Any

import numpy as np
import torch

from research.loop_utility_01.benchmarks import CHOICE_LABELS, build_dev_suite, suite_manifest
from research.loop_utility_01.features import extract_confidence_features
from research.loop_utility_01.run_frozen_gpu_study import paired_ledger, query_nvidia_smi


BASIL_SRC = Path(r"C:\Users\patri\.gemini\antigravity\scratch\basil\src")
BASIL_SNAPSHOTS = {
    "basil_1b": Path(
        r"D:\Research_Engine\hf_cache\hub\models--Rhine-AI--basil-1b\snapshots\4a6f256d268118832c62fa6e27aa2df9c3d3bd75"
    ),
    "basil_1b_tsd": Path(
        r"D:\Research_Engine\hf_cache\hub\models--Rhine-AI--basil-1b-tsd\snapshots\d7b35d413d3fcb9c174b7e52e7dcd61f161af283"
    ),
}


def _import_basil():
    pkg_dir = BASIL_SRC / "basil_infer"
    if not pkg_dir.exists():
        raise FileNotFoundError(f"basil_infer source not found at {pkg_dir}")
    if "basil_infer" not in sys.modules:
        pkg = types.ModuleType("basil_infer")
        pkg.__path__ = [str(pkg_dir)]
        sys.modules["basil_infer"] = pkg

    def _load(sub: str):
        fq = f"basil_infer.{sub}"
        if fq in sys.modules:
            return sys.modules[fq]
        spec = importlib.util.spec_from_file_location(fq, pkg_dir / f"{sub}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[fq] = mod
        spec.loader.exec_module(mod)
        return mod

    _load("dit")
    fmt_mod = _load("formatting")
    mdl_mod = _load("model")
    from safetensors.torch import load_file
    return mdl_mod.BasilConfig, mdl_mod.BasilInference, mdl_mod.BasilModel, mdl_mod.X0KVCache, fmt_mod.ChatTokenizer, load_file


@torch.no_grad()
def prepare_basil_prompt(inf, prompt: str, seed: int, device: str) -> dict[str, Any]:
    prompt_ids = inf.build_prompt(prompt, reserve=inf.block_size, think=False)
    p_len = len(prompt_ids)
    assert p_len % inf.block_size == 0, f"unaligned prompt length {p_len}"
    x0 = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    block_idx = p_len // inf.block_size
    g_xt = torch.Generator(device="cpu").manual_seed(seed + 424242)
    xt = torch.randint(0, inf.vocab_size, (1, inf.block_size), generator=g_xt).to(device)
    alpha_t = inf.noise.alpha_t(torch.tensor([[1.0]], device=device))
    return {
        "x0": x0,
        "prompt_len": p_len,
        "block_idx": block_idx,
        "xt": xt,
        "alpha_t": alpha_t,
        "prompt_noise_seed": seed + 777111,
        "block_noise_seed": seed + 999111,
    }


@torch.no_grad()
def run_basil_at_k(inf, X0KVCache, prepared: dict[str, Any], cand_ids: torch.Tensor, n_loops: int) -> dict[str, Any]:
    """Run Basil-1B natively at loop count `n_loops` with exact schedule-aligned X0KVCache."""
    t0 = time.perf_counter()
    backbone = inf.model.backbone
    prev_loops = backbone.inference_loops
    backbone.inference_loops = int(n_loops)

    # 1. Prefill clean prompt prefix at the SAME loop count n_loops so X0KVCache slots
    #    (2 prelude + 5*n_loops core + 7 coda) align 1-to-1 with the noisy block schedule.
    torch.manual_seed(prepared["prompt_noise_seed"])
    torch.cuda.manual_seed_all(prepared["prompt_noise_seed"])
    cache = X0KVCache()
    inf.extend_x0_cache(prepared["x0"], prepared["prompt_len"], cache)
    past_kvs = cache.past()
    expected_steps = 2 + len(backbone.loop_layers) * n_loops + (len(backbone.layers) - 2 - len(backbone.loop_layers))
    assert past_kvs is not None and len(past_kvs) == expected_steps, (
        f"KV slot mismatch: {len(past_kvs) if past_kvs else 0} != {expected_steps}"
    )

    last_core_idx = str(backbone.loop_layers[-1])
    core_states: list[torch.Tensor] = []

    def hook(_mod, _args, out):
        h = out[0] if isinstance(out, tuple) else out
        core_states.append(h[0, 0, :].detach().cpu().float())
        return out

    xt = prepared["xt"]
    lo = prepared["block_idx"] * inf.block_size
    length = xt.shape[1]
    positions = torch.arange(lo, lo + length, device=inf.device).unsqueeze(0)
    sigma = -torch.log(prepared["alpha_t"].clamp(min=1e-12)).reshape(())

    # 2. Identical deterministic s_0 noise across all K on the noisy answer block
    torch.manual_seed(prepared["block_noise_seed"])
    torch.cuda.manual_seed_all(prepared["block_noise_seed"])

    handle = backbone.layers[last_core_idx].register_forward_hook(hook)
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = backbone.tok_embeddings(xt)
            cond = inf._cond_tokens(sigma, 1, length)
            out_normed = backbone(
                hidden,
                positions,
                cond,
                attn_mask=None,
                cond_index=None,
                past_kvs=past_kvs,
                collect_kvs=False,
                return_latent=False,
                n_loops=n_loops,
            )
            logits_full = backbone.output(out_normed[:, 0:1, :]).float()
            cand_logits = logits_full[0, 0, :].index_select(0, cand_ids).detach().cpu().float()
    finally:
        handle.remove()
        backbone.inference_loops = prev_loops

    assert len(core_states) == n_loops, f"Expected {n_loops} core states, got {len(core_states)}"
    wall_ms = (time.perf_counter() - t0) * 1000.0
    probs = torch.softmax(cand_logits.double(), dim=-1)
    top2 = torch.topk(cand_logits.double(), k=min(2, cand_logits.numel()))
    pred_idx = int(top2.indices[0].item())
    margin = float((top2.values[0] - top2.values[1]).item())
    entropy = float((-(probs * probs.clamp_min(1e-12).log())).sum().item())
    return {
        "cand_logits": cand_logits,
        "pred_idx": pred_idx,
        "margin": margin,
        "entropy": entropy,
        "core_states": core_states,
        "total_layer_visits": expected_steps,
        "wall_ms": wall_ms,
    }


def basil_trajectory_descriptors(core_states: list[torch.Tensor]) -> dict[str, float]:
    """Compute trajectory stability, Fourier, Transcendgram width, and DMD non-normality on Basil core states."""
    Z = np.stack([s.numpy().astype(np.float64) for s in core_states], axis=0)  # [K, d]
    K = Z.shape[0]
    norms = np.linalg.norm(Z, axis=1)
    if K >= 2:
        deltas = np.diff(Z, axis=0)
        d_norms = np.linalg.norm(deltas, axis=1)
        rel_last = float(d_norms[-1] / max(norms[-2], 1e-8))
        step_ratio = float(d_norms[-1] / max(d_norms[0], 1e-8))
        cos_0_last = float(np.dot(Z[0], Z[-1]) / max(norms[0] * norms[-1], 1e-8))
        disp_from_k1 = float(np.linalg.norm(Z[-1] - Z[0]))
        sv = np.linalg.svd(deltas, compute_uv=False)
        traj_width = float(np.sum(sv))
        eff_rank = (traj_width ** 2) / max(float(np.sum(sv ** 2)), 1e-12)
        Z_cent = Z - Z.mean(axis=0, keepdims=True)
        fft_p = np.sum(np.abs(np.fft.rfft(Z_cent, axis=0)) ** 2, axis=1)
        tot_p = float(np.sum(fft_p))
        osc_frac = float(np.sum(fft_p[2:]) / tot_p) if (tot_p > 1e-12 and len(fft_p) > 2) else 0.0
    else:
        rel_last, step_ratio, cos_0_last, disp_from_k1, traj_width, eff_rank, osc_frac = 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0

    if K >= 3:
        X_prev, X_next = Z[:-1].T, Z[1:].T
        Uq, sq, Vtq = np.linalg.svd(X_prev, full_matrices=False)
        keep = sq > (1e-6 * max(float(sq[0]), 1e-8))
        if np.any(keep):
            A = (Uq[:, keep].T @ X_next) @ (Vtq[keep, :].T / sq[keep][None, :])
            eigs = np.linalg.eigvals(A)
            spec_rad = float(np.max(np.abs(eigs)))
            henrici = math.sqrt(max(0.0, float(np.sum(A ** 2)) - float(np.sum(np.abs(eigs) ** 2))))
        else:
            spec_rad, henrici = 1.0, 0.0
    else:
        spec_rad, henrici = 1.0, 0.0

    return {
        "k1_state_norm": float(norms[0]),
        "final_state_norm": float(norms[-1]),
        "norm_growth_ratio": float(norms[-1] / max(norms[0], 1e-8)),
        "disp_from_k1": disp_from_k1,
        "rel_last_step": rel_last,
        "step_contraction_ratio": step_ratio,
        "cos_k1_final": cos_0_last,
        "transcend_traj_width": traj_width,
        "transcend_eff_rank": eff_rank,
        "fourier_high_osc_frac": osc_frac,
        "dmd_spectral_radius": spec_rad,
        "nonnormal_henrici": henrici,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=sorted(BASIL_SNAPSHOTS.keys()), default="basil_1b")
    parser.add_argument("--n-per-family", type=int, default=64)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "receipts")
    args = parser.parse_args()

    snap = BASIL_SNAPSHOTS[args.variant]
    smi_before = query_nvidia_smi()
    if smi_before.get("utilization_pct", 0) > 60:
        raise RuntimeError(f"Foreign GPU workload active: {smi_before}")

    BasilConfig, BasilInference, BasilModel, X0KVCache, ChatTokenizer, load_file = _import_basil()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    cfg = BasilConfig.from_json(snap / "config.json")
    tok_path = snap / "tokenizer" if (snap / "tokenizer").exists() else snap / "tokenizer.json"
    tokenizer = ChatTokenizer(tok_path, cfg.special_tokens)
    model = BasilModel(cfg)
    sd = load_file(str(snap / "model.safetensors"))
    model.load_state_dict(sd, strict=True)
    model.to(device=device, dtype=torch.bfloat16)
    if hasattr(model.backbone, "rotary_emb") and hasattr(model.backbone.rotary_emb, "inv_freq"):
        model.backbone.rotary_emb.inv_freq.data = model.backbone.rotary_emb.inv_freq.data.float()
    model.eval().requires_grad_(False)
    inf = BasilInference(model, tokenizer, device=device)
    load_s = time.perf_counter() - t_load0

    # Verify single-token candidate IDs for A/B/C/D
    cand_id_lists = [tokenizer.encode_text(c) for c in CHOICE_LABELS]
    assert all(len(ids) == 1 for ids in cand_id_lists), f"Basil multi-token choice IDs: {cand_id_lists}"
    cand_ids = torch.tensor([ids[0] for ids in cand_id_lists], dtype=torch.long, device=device)

    items = build_dev_suite(n_per_family=args.n_per_family)
    man = suite_manifest(items)
    loop_ks = [1, 2, 3, 4, 6, 8]

    # Native K=4 parity + double-replay determinism check
    prep0 = prepare_basil_prompt(inf, items[0].prompt, seed=20261215, device=device)
    r_chk1 = run_basil_at_k(inf, X0KVCache, prep0, cand_ids, n_loops=4)
    r_chk2 = run_basil_at_k(inf, X0KVCache, prep0, cand_ids, n_loops=4)
    replay_diff = float((r_chk1["cand_logits"] - r_chk2["cand_logits"]).abs().max().item())
    assert replay_diff == 0.0, f"Basil replay not deterministic: {replay_diff}"
    # Parity against BasilInference.block_hidden directly at native K=4
    torch.manual_seed(prep0["prompt_noise_seed"])
    torch.cuda.manual_seed_all(prep0["prompt_noise_seed"])
    ref_cache = X0KVCache()
    inf.extend_x0_cache(prep0["x0"], prep0["prompt_len"], ref_cache)
    torch.manual_seed(prep0["block_noise_seed"])
    torch.cuda.manual_seed_all(prep0["block_noise_seed"])
    ref_out = inf.block_hidden(prep0["xt"], prep0["block_idx"], prep0["alpha_t"], ref_cache)
    ref_cand = inf.logits(ref_out[:, 0:1, :]).float()[0, 0, :].index_select(0, cand_ids).detach().cpu().float()
    native_k4_diff = float((r_chk1["cand_logits"] - ref_cand).abs().max().item())
    assert native_k4_diff <= 1e-4, f"Basil native K=4 parity mismatch: {native_k4_diff}"
    del prep0, ref_cache
    torch.cuda.empty_cache()

    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    for i, it in enumerate(items):
        # Format concisely for Basil's direct-answer no-think block
        basil_prompt = f"Respond with only a single uppercase letter (A, B, C, or D).\n{it.prompt}"
        prep = prepare_basil_prompt(inf, basil_prompt, seed=20261215 + i, device=device)
        out_by_k = {k: run_basil_at_k(inf, X0KVCache, prep, cand_ids, n_loops=k) for k in loop_ks}
        del prep

        r1 = out_by_k[1]
        r4 = out_by_k[4]
        base_correct_k1 = int(r1["pred_idx"] == it.answer_idx)
        base_correct_k4 = int(r4["pred_idx"] == it.answer_idx)

        arms_rec = {}
        traj_by_k = {}
        for k in loop_ks:
            rk = out_by_k[k]
            ck = int(rk["pred_idx"] == it.answer_idx)
            arms_rec[f"native_k{k}"] = {
                "pred_idx": int(rk["pred_idx"]),
                "correct": ck,
                "signed_u_vs_k1": ck - base_correct_k1,
                "signed_u_vs_k4": ck - base_correct_k4,
                "margin": round(rk["margin"], 6),
                "entropy": round(rk["entropy"], 6),
                "cand_logits": [round(float(x), 5) for x in rk["cand_logits"].tolist()],
                "total_layer_visits": int(rk["total_layer_visits"]),
                "wall_ms": round(rk["wall_ms"], 3),
            }
            traj_by_k[f"native_k{k}"] = {
                tk: round(float(tv), 6) for tk, tv in basil_trajectory_descriptors(rk["core_states"]).items()
            }

        rows.append({
            "case_id": it.case_id,
            "root_id": it.root_id,
            "family": it.family,
            "subfamily": it.subfamily,
            "answer_idx": it.answer_idx,
            "base_pred_idx": int(r1["pred_idx"]),
            "base_correct": base_correct_k1,
            "base_k4_pred_idx": int(r4["pred_idx"]),
            "base_k4_correct": base_correct_k4,
            "base_margin": round(r1["margin"], 6),
            "base_entropy": round(r1["entropy"], 6),
            "base_layer_visits": int(r1["total_layer_visits"]),
            "features": {
                "confidence_k1": {k: round(float(v), 6) for k, v in extract_confidence_features(r1["cand_logits"]).items()},
                "confidence_k4": {k: round(float(v), 6) for k, v in extract_confidence_features(r4["cand_logits"]).items()},
                "trajectory_by_k": traj_by_k,
            },
            "arms": arms_rec,
        })
        if (i + 1) % 32 == 0 or (i + 1) == len(items):
            print(f"  [{args.variant}] {i + 1}/{len(items)} done ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Compute paired ledgers relative to K=1 AND relative to native default K=4
    arm_names = [f"native_k{k}" for k in loop_ks]
    vs_k1 = {a: paired_ledger(rows, a) for a in arm_names}
    # Also compute vs native default K=4
    rows_vs_k4 = [
        {**r, "base_pred_idx": r["base_k4_pred_idx"], "base_correct": r["base_k4_correct"]}
        for r in rows
    ]
    vs_k4 = {a: paired_ledger(rows_vs_k4, a) for a in arm_names}
    by_family_vs_k1 = {}
    for fam in ("arithmetic_chain", "symbolic_state", "knowledge_mc"):
        f_rows = [r for r in rows if r["family"] == fam]
        by_family_vs_k1[fam] = {a: paired_ledger(f_rows, a) for a in arm_names}

    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.out_dir / f"cases_{args.variant}.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")

    summary = {
        "evidence_class": "development_only_trained_recurrent_empirical_receipt",
        "variant": args.variant,
        "snapshot_dir": str(snap),
        "config_sha256": hashlib.sha256((snap / "config.json").read_bytes()).hexdigest(),
        "loop_layers": list(cfg.loop_layers),
        "train_max_loops": cfg.loop_train_max_loops,
        "default_inference_loops": cfg.loop_inference_loops,
        "replay_k4_max_abs_diff": replay_diff,
        "native_k4_parity_max_abs_diff": native_k4_diff,
        "suite_manifest": man,
        "gpu_preflight_before": smi_before,
        "gpu_after": query_nvidia_smi(),
        "peak_torch_allocated_mib": round(peak_vram_mb, 2),
        "load_seconds": round(load_s, 3),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "vs_k1_overall": vs_k1,
        "vs_k4_overall": vs_k4,
        "vs_k1_by_family": by_family_vs_k1,
        "cases_jsonl": jsonl_path.name,
    }
    sum_path = args.out_dir / f"summary_{args.variant}.json"
    sum_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"\n=== {args.variant} NATIVE RECURRENCE vs K=1 (n={len(rows)}, peak_vram={peak_vram_mb:.1f} MiB) ===", flush=True)
    print(f"{'Arm':<14} {'K1Acc':>6} {'Acc':>6} {'Net':>7} {'n01':>4} {'n10':>4} {'Churn':>6} {'Oracle+':>7} {'Layers':>6}", flush=True)
    for a in arm_names:
        m = vs_k1[a]
        print(
            f"{a:<14} {m['base_acc']*100:5.1f}% {m['cand_acc']*100:5.1f}% "
            f"{m['net_change_case']*100:+6.2f}% {m['n01']:4d} {m['n10']:4d} "
            f"{m['churn_mass']*100:5.1f}% {m['oracle_headroom_over_base']*100:+6.2f}% {m['mean_layer_visits']:6.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()

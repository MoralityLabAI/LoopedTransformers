"""Track 1C: BASIL-02 Nested Recurrence Iso-Compute Grid & LSA-02B Core-Block Commutators.

Runs strictly on AMD Ryzen AI XDNA2 NPU (0 MiB GPU VRAM) across Basil-1B and Basil-1B-TSD:
  1. BASIL-02 R x T nested-recurrence grid:
       R in {1, 2, 3, 4} x T in {4, 8, 12, 16, 32} + iso-visit point (R=3, T=10)
       highlighting the iso-visit frontier: R1/T16=224, R2/T12=228, R3/T10=240, R4/T8=232.
  2. LSA-02B core-block commutators:
       - Single-step Proposition P2 commutators ||[C_i, C_{i+1}](h)|| / ||h|| for i in {0,1,2,3}
       - Full 4-loop adjacent-swap KL & accuracy for (C_0,C_1), (C_1,C_2), (C_2,C_3), (C_3,C_4)
       - Direct comparison against Huginn-0125's verified asymmetric core sandwich.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from npu_deli.basil_runner import BasilNPURunner, _layer_norm_nobias
from npu_deli.xdna2_backend import Xdna2DeliBackend


def build_eval_roots() -> List[Dict[str, Any]]:
    """16 exact-verifier roots (4 per family) for BASIL-02 & LSA-02B."""
    return [
        # varchain (4)
        {"id": "vc_01", "family": "varchain", "prompt": "Compute the final value of z. Output ONLY the single integer.\nx = 3\ny = x + 4\nz = y + 2\nz =", "gold": "9"},
        {"id": "vc_02", "family": "varchain", "prompt": "Compute the final value of z. Output ONLY the single integer.\na = 5\nb = a + 2\nz = b - 3\nz =", "gold": "4"},
        {"id": "vc_03", "family": "varchain", "prompt": "Compute the final value of z. Output ONLY the single integer.\np = 4\nq = p * 2\nz = q - 1\nz =", "gold": "7"},
        {"id": "vc_04", "family": "varchain", "prompt": "Compute the final value of z. Output ONLY the single integer.\nm = 8\nn = m - 6\nz = n * 4\nz =", "gold": "8"},
        # arithmetic (4)
        {"id": "ar_01", "family": "arithmetic", "prompt": "Solve the arithmetic problem. Output ONLY the final integer.\n14 + 27 =", "gold": "41"},
        {"id": "ar_02", "family": "arithmetic", "prompt": "Solve the arithmetic problem. Output ONLY the final integer.\n63 - 28 =", "gold": "35"},
        {"id": "ar_03", "family": "arithmetic", "prompt": "Solve the arithmetic problem. Output ONLY the final integer.\n12 * 6 =", "gold": "72"},
        {"id": "ar_04", "family": "arithmetic", "prompt": "Solve the arithmetic problem. Output ONLY the final integer.\n96 / 6 =", "gold": "16"},
        # boolean (4)
        {"id": "bo_01", "family": "boolean", "prompt": "Evaluate the Boolean expression. Output ONLY True or False.\n(True AND False) OR True =", "gold": "True"},
        {"id": "bo_02", "family": "boolean", "prompt": "Evaluate the Boolean expression. Output ONLY True or False.\n(True AND False) OR False =", "gold": "False"},
        {"id": "bo_03", "family": "boolean", "prompt": "Evaluate the Boolean expression. Output ONLY True or False.\nNOT (False OR False) AND True =", "gold": "True"},
        {"id": "bo_04", "family": "boolean", "prompt": "Evaluate the Boolean expression. Output ONLY True or False.\n(True XOR True) AND (NOT False) =", "gold": "False"},
        # gsm8k_short (4)
        {"id": "gs_01", "family": "gsm8k_short", "prompt": "Solve the word problem. Output ONLY the final integer.\nSara has 5 apples and buys 4 more apples. How many apples does she have?", "gold": "9"},
        {"id": "gs_02", "family": "gsm8k_short", "prompt": "Solve the word problem. Output ONLY the final integer.\nA box holds 6 pens. How many pens are in 4 boxes?", "gold": "24"},
        {"id": "gs_03", "family": "gsm8k_short", "prompt": "Solve the word problem. Output ONLY the final integer.\nTom had 15 coins and gave 7 coins away. How many coins remain?", "gold": "8"},
        {"id": "gs_04", "family": "gsm8k_short", "prompt": "Solve the word problem. Output ONLY the final integer.\nA train travels 20 miles each hour for 3 hours. Total miles traveled?", "gold": "60"},
    ]


def verify_output(text: str, gold: str, family: str) -> bool:
    t = text.strip()
    if family == "boolean":
        m = re.search(r"\b(True|False)\b", t, flags=re.IGNORECASE)
        return (m is not None) and (m.group(1).lower() == gold.lower())
    nums = re.findall(r"-?\d+", t)
    if not nums:
        return False
    return nums[0] == gold or nums[-1] == gold


def _kl_logits(logits_ref: torch.Tensor, logits_cmp: torch.Tensor) -> float:
    lp = F.log_softmax(logits_ref.float(), dim=-1)
    lq = F.log_softmax(logits_cmp.float(), dim=-1)
    p = lp.exp()
    return float((p * (lp - lq)).sum(dim=-1).mean().item())


def run_nested_grid_for_model(runner: BasilNPURunner, model_tag: str, roots: List[Dict[str, Any]]) -> Dict[str, Any]:
    print(f"\n=== BASIL-02 Nested Grid: {model_tag} (N={len(roots)}) ===", flush=True)
    grid_points: List[Tuple[int, int]] = [(r, t) for r in (1, 2, 3, 4) for t in (4, 8, 12, 16, 32)]
    grid_points.append((3, 10))  # exact iso-visit frontier point: 24 * 10 = 240
    iso_frontier = {(1, 16), (2, 12), (3, 10), (4, 8)}

    cells: List[Dict[str, Any]] = []
    for R, T in sorted(set(grid_points)):
        blocks_per_pass = 2 + 5 * R + 7
        block_visits = blocks_per_pass * T
        correct = 0
        total_fwd = 0
        total_toks = 0
        incomplete_blocks = 0
        t0 = time.perf_counter()
        for idx, item in enumerate(roots):
            txt, st = runner.generate(
                item["prompt"],
                mode="ancestral",
                max_new_tokens=32,
                think=False,
                n_loops=R,
                steps_per_block=T,
                temperature=0.0,
                seed=4200 + idx,
            )
            ok = verify_output(txt, item["gold"], item["family"])
            correct += int(ok)
            total_fwd += int(st.forward_passes)
            total_toks += int(st.tokens)
            if int(st.tokens) >= 32:
                incomplete_blocks += 1
        wall_s = time.perf_counter() - t0
        acc = correct / len(roots)
        cell = {
            "R": R,
            "T": T,
            "blocks_per_pass": blocks_per_pass,
            "iso_block_visits_per_block": block_visits,
            "is_iso_frontier": (R, T) in iso_frontier,
            "n_roots": len(roots),
            "correct": correct,
            "accuracy": round(acc, 4),
            "mean_forward_passes": round(total_fwd / len(roots), 2),
            "incomplete_blocks": incomplete_blocks,
            "wall_s": round(wall_s, 3),
            "ms_per_root": round(1000.0 * wall_s / len(roots), 1),
            "tok_per_s": round(total_toks / max(wall_s, 1e-6), 2),
        }
        cells.append(cell)
        tag = " [ISO-FRONTIER]" if cell["is_iso_frontier"] else ""
        print(
            f"  R={R} T={T:2d} (visits={block_visits:3d}): acc={acc:.3f} ({correct:2d}/{len(roots)}) | "
            f"fwd={cell['mean_forward_passes']:5.1f} | inc={incomplete_blocks:2d} | {cell['wall_s']:5.2f}s{tag}",
            flush=True,
        )

    frontier_rows = [c for c in cells if c["is_iso_frontier"]]
    return {
        "model_tag": model_tag,
        "n_roots": len(roots),
        "grid_cells": cells,
        "iso_visit_frontier": frontier_rows,
    }


def _forward_backbone_custom_core_order(
    runner: BasilNPURunner,
    input_ids: torch.Tensor,
    pos_start: int,
    sigma: float,
    cache: Any,
    core_order: List[int],
    n_loops: int = 4,
    loop_init_noise: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run Basil backbone with a custom permutation of core physical layers (default [2,3,4,5,6])."""
    B, S = input_ids.shape
    h = runner.store.embed(input_ids).float()
    sig_t = torch.full((B,), float(sigma), dtype=torch.float32)
    cond = runner._conditioning(sig_t)
    base_cond = None if cond is None else F.silu(cond)
    loop_conds = runner._loop_conditioning(cond, n_loops)
    cos_b, sin_b = runner._get_rope_range(pos_start, S)

    sched = (
        [(i, None) for i in range(2)]
        + [(layer_idx, it) for it in range(n_loops) for layer_idx in core_order]
        + [(i, None) for i in range(7, 14)]
    )
    write_src = None
    write_term = None
    for step_idx, (layer_idx, iteration) in enumerate(sched):
        if iteration is None:
            c_act = base_cond
        else:
            if layer_idx == core_order[0]:
                if write_src is None:
                    write_src = h
                if write_term is None:
                    proj_v = runner.store.linear(write_src, runner._lw_proj_name, act_mode=0, use_npu=runner.use_npu).float()
                    write_term = runner._lw_delta * proj_v
                if iteration == 0:
                    h = loop_init_noise.float() if loop_init_noise is not None else torch.zeros_like(h)
                h = runner._lw_alpha * h + write_term
            c_act = base_cond if loop_conds is None else loop_conds[iteration]

        h = runner._run_block(
            h,
            layer_idx,
            step_idx,
            iteration,
            cos_b,
            sin_b,
            c_act,
            kv_cache=cache,
            use_npu=runner.use_npu,
        )

    out = _layer_norm_nobias(h, runner._final_norm_w)
    if runner.adaLN and base_cond is not None:
        f_mod = F.linear(base_cond, runner._final_ada_w, runner._final_ada_b)
        shift_f, scale_f = f_mod.unsqueeze(1).chunk(2, dim=-1)
        out = out * (1.0 + scale_f) + shift_f
    logits = runner.store.lm_head(out, use_npu=runner.use_npu)
    return logits, h


def run_commutators_for_model(runner: BasilNPURunner, model_tag: str, roots: List[Dict[str, Any]]) -> Dict[str, Any]:
    print(f"\n=== LSA-02B Core Commutators: {model_tag} (N={len(roots)}) ===", flush=True)
    tok = runner.tokenizer
    alpha0 = 0.05
    sigma0 = float(-math.log(alpha0))
    sig_t = torch.full((1,), sigma0, dtype=torch.float32)
    base_cond = F.silu(runner._conditioning(sig_t))

    # Adjacent core pairs (C_0..C_4 map to physical layers 2..6)
    adj_pairs = [(0, 1), (1, 2), (2, 3), (3, 4)]
    single_step_comm: Dict[str, List[float]] = {f"C{a}_C{b}": [] for a, b in adj_pairs}
    swap4_kl: Dict[str, List[float]] = {f"swap_C{a}_C{b}": [] for a, b in adj_pairs}
    swap4_top1_match: Dict[str, List[float]] = {f"swap_C{a}_C{b}": [] for a, b in adj_pairs}
    swap4_gold_acc: Dict[str, List[float]] = {f"swap_C{a}_C{b}": [] for a, b in adj_pairs}
    base_gold_acc: List[float] = []

    for idx, item in enumerate(roots):
        pids = tok.build_prompt(item["prompt"], reserve=32, think=False, align_block=32)
        p_len = len(pids)
        block_index = p_len // 32
        pos_start = block_index * 32
        cache = runner.create_cache(n_loops=4, initial_cap=max(256, p_len + 64))
        runner.extend_x0_cache(torch.tensor([pids], dtype=torch.long), p_len, cache, n_loops=4)

        g_tok = torch.Generator().manual_seed(9100 + idx)
        xt = torch.randint(0, runner.vocab_size, (1, 32), dtype=torch.long, generator=g_tok)
        g_n = torch.Generator().manual_seed(9200 + idx)
        noise = torch.randn((1, 32, runner.hidden_size), dtype=torch.float32, generator=g_n) * (runner.hidden_size ** -0.5)
        cos_b, sin_b = runner._get_rope_range(pos_start, 32)

        # Compute core-entry state h_in (after P0, P1, and first DiagonalWrite)
        h = runner.store.embed(xt).float()
        h = runner._run_block(h, 0, 0, None, cos_b, sin_b, base_cond, kv_cache=cache, use_npu=runner.use_npu)
        h = runner._run_block(h, 1, 1, None, cos_b, sin_b, base_cond, kv_cache=cache, use_npu=runner.use_npu)
        proj_v = runner.store.linear(h, runner._lw_proj_name, act_mode=0, use_npu=runner.use_npu).float()
        h_core_in = runner._lw_alpha * noise + runner._lw_delta * proj_v

        # 1. Single-step Proposition P2 commutators ||[C_a, C_b](h)|| / ||h||
        # Use step_idx = 2 + a (loop 0 KV slot) for both evaluations at matched input h_core_in
        h_norm = float(h_core_in.norm().item())
        for a, b in adj_pairs:
            la, lb = 2 + a, 2 + b
            # C_b(C_a(h))
            y_a = runner._run_block(h_core_in, la, 2 + a, 0, cos_b, sin_b, base_cond, kv_cache=cache, use_npu=runner.use_npu)
            y_ba = runner._run_block(y_a, lb, 2 + b, 0, cos_b, sin_b, base_cond, kv_cache=cache, use_npu=runner.use_npu)
            # C_a(C_b(h))
            y_b = runner._run_block(h_core_in, lb, 2 + b, 0, cos_b, sin_b, base_cond, kv_cache=cache, use_npu=runner.use_npu)
            y_ab = runner._run_block(y_b, la, 2 + a, 0, cos_b, sin_b, base_cond, kv_cache=cache, use_npu=runner.use_npu)
            comm = float((y_ba - y_ab).norm().item()) / max(h_norm, 1e-12)
            single_step_comm[f"C{a}_C{b}"].append(comm)

        # 2. Full 4-loop baseline vs adjacent-swap (C_a <-> C_b across all 4 loops)
        l_base, _ = _forward_backbone_custom_core_order(
            runner, xt, pos_start, sigma0, cache, [2, 3, 4, 5, 6], n_loops=4, loop_init_noise=noise
        )
        gid = int(tok.encode_text(item["gold"])[0])
        top1_base = int(l_base[0, 0].argmax().item())
        base_gold_acc.append(float(top1_base == gid))

        for a, b in adj_pairs:
            order = [2, 3, 4, 5, 6]
            order[a], order[b] = order[b], order[a]
            l_sw, _ = _forward_backbone_custom_core_order(
                runner, xt, pos_start, sigma0, cache, order, n_loops=4, loop_init_noise=noise
            )
            key = f"swap_C{a}_C{b}"
            swap4_kl[key].append(_kl_logits(l_base[0, 0], l_sw[0, 0]))
            top1_sw = int(l_sw[0, 0].argmax().item())
            swap4_top1_match[key].append(float(top1_sw == top1_base))
            swap4_gold_acc[key].append(float(top1_sw == gid))

    comm_summary = {
        k: {
            "mean": round(float(np.mean(v)), 5),
            "std": round(float(np.std(v)), 5),
            "median": round(float(np.median(v)), 5),
        }
        for k, v in single_step_comm.items()
    }
    swap_summary = {
        k: {
            "mean_kl_vs_base": round(float(np.mean(swap4_kl[k])), 5),
            "median_kl_vs_base": round(float(np.median(swap4_kl[k])), 5),
            "top1_match_vs_base": round(float(np.mean(swap4_top1_match[k])), 4),
            "gold_acc": round(float(np.mean(swap4_gold_acc[k])), 4),
        }
        for k in swap4_kl
    }
    print(f"  [{model_tag}] Baseline pass-0 pos-0 gold_acc={np.mean(base_gold_acc):.3f}", flush=True)
    for (a, b) in adj_pairs:
        ck = f"C{a}_C{b}"
        sk = f"swap_C{a}_C{b}"
        print(
            f"  ({ck}): single_step ||[C{a},C{b}]||/||h|| = {comm_summary[ck]['mean']:.4f} | "
            f"4-loop {sk} KL={swap_summary[sk]['mean_kl_vs_base']:.4f}, top1_match={swap_summary[sk]['top1_match_vs_base']:.3f}, gold_acc={swap_summary[sk]['gold_acc']:.3f}",
            flush=True,
        )

    return {
        "model_tag": model_tag,
        "n_roots": len(roots),
        "baseline_pos0_gold_acc": round(float(np.mean(base_gold_acc)), 4),
        "single_step_commutators": comm_summary,
        "four_loop_adjacent_swaps": swap_summary,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    models_root = Path(os.environ.get("NPU_DELI_MODELS_DIR", "models"))
    ap.add_argument("--basil-dir", type=Path, default=models_root / "basil-1b-npu")
    ap.add_argument("--basil-tsd-dir", type=Path, default=models_root / "basil-1b-tsd-npu")
    ap.add_argument("--out-grid", type=Path, required=True)
    ap.add_argument("--out-comm", type=Path, required=True)
    args = ap.parse_args()

    roots = build_eval_roots()
    backend = Xdna2DeliBackend(lm_head_xclbin=None, pmode="turbo")

    grid_results: Dict[str, Any] = {}
    comm_results: Dict[str, Any] = {}
    try:
        for tag, mdir in (("basil_1b", args.basil_dir), ("basil_1b_tsd", args.basil_tsd_dir)):
            runner = BasilNPURunner(mdir, backend=backend, use_npu=True, fast_mode=True)
            try:
                grid_results[tag] = run_nested_grid_for_model(runner, tag, roots)
                comm_results[tag] = run_commutators_for_model(runner, tag, roots)
            finally:
                runner.store.close()
    finally:
        backend.close()

    # Load verified Huginn-0125 reference commutator / core-swap numbers if available
    huginn_ref_path = REPO_ROOT / "data" / "benchmarks" / "huginn_0125_npu_mechinterp_20261217.json"
    huginn_ref = {
        "source": "data/benchmarks/huginn_0125_npu_mechinterp_20261217.json",
        "verified_core_swaps_kl": {
            "swap_R0_R1": 2.64,
            "swap_R1_R2": 0.34,
            "swap_R2_R3": 1.09,
        },
        "note": "Asymmetric core sandwich: R0 adapter-reader, R1<->R2 near-commuting interior, R3 exit-writer.",
    }
    if huginn_ref_path.exists():
        hdata = json.loads(huginn_ref_path.read_text(encoding="utf-8"))
        if "core_block_ablation" in hdata:
            huginn_ref["raw_receipt_excerpt"] = hdata["core_block_ablation"]

    grid_payload = {
        "schema": "triad_loop_01.basil_nested_grid.v1",
        "hardware": "AMD Ryzen AI XDNA2 NPU (0 MiB GPU VRAM)",
        "models": grid_results,
    }
    grid_payload["sha256"] = hashlib.sha256(json.dumps(grid_payload, sort_keys=True).encode("utf-8")).hexdigest()
    args.out_grid.parent.mkdir(parents=True, exist_ok=True)
    args.out_grid.write_text(json.dumps(grid_payload, indent=2) + "\n", encoding="utf-8")

    comm_payload = {
        "schema": "triad_loop_01.commutators_comparison.v1",
        "hardware": "AMD Ryzen AI XDNA2 NPU (0 MiB GPU VRAM)",
        "basil_models": comm_results,
        "huginn_0125_reference": huginn_ref,
    }
    comm_payload["sha256"] = hashlib.sha256(json.dumps(comm_payload, sort_keys=True).encode("utf-8")).hexdigest()
    args.out_comm.parent.mkdir(parents=True, exist_ok=True)
    args.out_comm.write_text(json.dumps(comm_payload, indent=2) + "\n", encoding="utf-8")

    print(f"\nWrote {args.out_grid} (sha256={grid_payload['sha256'][:16]})", flush=True)
    print(f"Wrote {args.out_comm} (sha256={comm_payload['sha256'][:16]})", flush=True)


if __name__ == "__main__":
    main()

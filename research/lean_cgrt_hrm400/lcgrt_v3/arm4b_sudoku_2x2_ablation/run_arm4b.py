"""Arm 4B: Raw-Clue 2x2 Ablation (Peer Graph x Stability Adapter) + Stabilized TRM Control.

Tests what actually makes extra test-time visits useful on fresh 9x9 Sudoku families across
3 independent seeds (`17, 29, 43`), with strictly raw 81-cell clue inputs, matched parameters
(~945k, 1.0% spread), matched training data & step budget, and matched measured inference time
(`ms/puzzle` via `torch.cuda.synchronize()`):

  2x2 Factorial (`LoopedSudoku2x2`, identical embeddings, head_rank=24, pure multi-depth CE):
    - `G0_S0_Dense_PreLN` : Peer Graph OFF, Stability Adapter OFF
    - `G1_S0_Peer_PreLN`  : Peer Graph ON,  Stability Adapter OFF
    - `G0_S1_Dense_Stab`  : Peer Graph OFF, Stability Adapter ON  (`SandwichBlock + ContractiveAdapter <= 0.92`)
    - `G1_S1_Peer_Stab`   : Peer Graph ON,  Stability Adapter ON  (`LCGRT-Raw`)

  TRM Controls (identical raw 81-cell clues, dual-latent `(y, z)` MLP-Mixer, T=4 deep supervision):
    - `TRM_MLP_Base`      : Unstabilized Jolicoeur-Martineau (2025) TRM-MLP
    - `TRM_MLP_Stab`      : Stabilized TRM-MLP (4-RMSNorm Sandwich Mixer + ContractiveAdapter <= 0.92 on y & z)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lcgrt_v3.arm4_sudoku_cgrt_vs_trm.run_arm4 import (
    GPUSudokuSymmetryAugmentor,
    ModelEMA,
    seed_all,
    sudoku_weighted_ce,
)
from lcgrt_v3.arm4_sudoku_cgrt_vs_trm.sudoku_engine import (
    SudokuPuzzle,
    certify_solutions_in_lean4,
    count_violations,
)
from .fresh_families import family_stats, load_or_build_fresh_families
from .models import build_arm4b_models


LOOP_DEPTHS: Tuple[int, ...] = (8, 16, 24, 32, 48, 64, 96)
TRM_CYCLES: Tuple[int, ...] = (1, 2, 4, 6, 8, 12, 16, 24)
EVAL_FAMILIES: Tuple[str, ...] = (
    "fam1_fresh_id",
    "fam2_fresh_hard",
    "fam3_fresh_extreme",
    "fam4_centrosym_hard",
)
OOD_FAMILIES: Tuple[str, ...] = (
    "fam2_fresh_hard",
    "fam3_fresh_extreme",
    "fam4_centrosym_hard",
)


def _mean_std(vals: List[float]) -> Dict[str, float]:
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) >= 2 else 0.0
    return {"mean": round(m, 2), "std": round(s, 2)}


def _train_model(
    model: nn.Module,
    kind: str,
    train_clues: torch.Tensor,
    train_sols: torch.Tensor,
    aug: GPUSudokuSymmetryAugmentor,
    *,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
    use_bf16: bool,
    tag: str,
) -> Tuple[nn.Module, Dict[str, Any]]:
    # Reset RNG identically per seed so EVERY model sees the exact same batch & symmetry stream!
    seed_all(seed)
    model = model.to(device)
    ema = ModelEMA(model, decay=0.995)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.95))
    warmup = max(20, steps // 20)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    N_tr = train_clues.shape[0]
    t0 = time.perf_counter()

    # Dedicated batch generator seeded identically across all 6 models for this seed
    batch_gen = torch.Generator(device=device).manual_seed(seed * 100003 + 7)
    loop_weights = ((5, 0.25), (10, 0.30), (16, 0.70))
    trm_weights = (0.15, 0.25, 0.30, 0.30)
    last_loss = 0.0
    nan_steps = 0

    model.train()
    for step in range(1, steps + 1):
        idx = torch.randint(0, N_tr, (batch_size,), generator=batch_gen, device=device)
        cb, sb = aug.augment(train_clues[idx], train_sols[idx])

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            if kind == "loop2x2":
                out = model(cb, K=16, collect_depths=(5, 10, 16))
                dl = out["depth_logits"]
                loss = sum(w * sudoku_weighted_ce(dl[k], sb, cb) for k, w in loop_weights)
            else:
                out = model(cb, T_cycles=4, detach_between_cycles=True, return_all_cycles=True)
                loss = torch.zeros((), device=device, dtype=torch.float32)
                for w_c, lg, hl in zip(trm_weights, out["cycle_logits"], out["cycle_halts"]):
                    ce_c = sudoku_weighted_ce(lg, sb, cb)
                    exact_ok = ((lg.detach().argmax(dim=-1) + 1) == sb).all(dim=-1).float()
                    halt_c = F.binary_cross_entropy_with_logits(hl.float(), exact_ok)
                    loss = loss + w_c * (ce_c + 0.10 * halt_c)

        if not torch.isfinite(loss):
            nan_steps += 1
            opt.zero_grad(set_to_none=True)
            sched.step()
            continue

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if hasattr(model, "enforce_stability") and (step % 4 == 0 or step == steps):
            model.enforce_stability(max_sigma=0.92)
        sched.step()
        ema.update(model)
        last_loss = float(loss.item())

        if step % max(1, steps // 4) == 0 or step == steps:
            with torch.no_grad():
                pred = out["digit_logits"].argmax(dim=-1) + 1
                emp = cb == 0
                cacc = float(((pred == sb) & emp).float().sum().item() / emp.float().sum().clamp_min(1.0).item())
                exact = float((pred == sb).all(dim=-1).float().mean().item())
            print(
                f"  [{tag:18s} s{seed}] step {step:4d}/{steps} | loss={last_loss:.4f} | "
                f"tr_cell={cacc*100:5.1f}% | tr_exact={exact*100:5.1f}% | {time.perf_counter()-t0:5.1f}s",
                flush=True,
            )

    return ema.ema, {
        "train_seconds": round(time.perf_counter() - t0, 2),
        "final_loss": round(last_loss, 4),
        "steps": steps,
        "batch_size": batch_size,
        "nan_steps": nan_steps,
    }


@torch.inference_mode()
def _measure_inference_ms(
    model: nn.Module,
    kind: str,
    clues_bench: torch.Tensor,  # [B_bench, 81]
    depth_val: int,
    *,
    device: torch.device,
    use_bf16: bool,
    warmup_runs: int = 3,
    timed_runs: int = 7,
) -> Dict[str, float]:
    """Measure exact wall-clock GPU inference time (`ms/puzzle`) with `torch.cuda.synchronize()`."""
    model.eval()
    B = clues_bench.shape[0]
    kw = {"K": depth_val} if kind == "loop2x2" else {"T_cycles": depth_val}

    for _ in range(warmup_runs):
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            _ = model(clues_bench, **kw)
    if device.type == "cuda":
        torch.cuda.synchronize()

    samples_ms: List[float] = []
    for _ in range(timed_runs):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            _ = model(clues_bench, **kw)
        if device.type == "cuda":
            torch.cuda.synchronize()
        samples_ms.append((time.perf_counter() - t0) * 1000.0)

    med_ms = float(statistics.median(samples_ms))
    return {
        "batch_size": int(B),
        "batch_median_ms": round(med_ms, 3),
        "ms_per_puzzle": round(med_ms / max(1, B), 4),
    }


@torch.inference_mode()
def _eval_family_at_depth(
    model: nn.Module,
    kind: str,
    puzzles: List[SudokuPuzzle],
    depth_val: int,
    *,
    device: torch.device,
    use_bf16: bool,
) -> Tuple[Dict[str, Any], List[Tuple[str, Tuple[int, ...], List[int]]]]:
    model.eval()
    clues_t = torch.tensor([p.clues for p in puzzles], dtype=torch.long, device=device)
    sols_t = torch.tensor([p.solution for p in puzzles], dtype=torch.long, device=device)
    kw = {"K": depth_val, "return_trace": True} if kind == "loop2x2" else {"T_cycles": depth_val, "return_trace": True}

    preds_chunks: List[torch.Tensor] = []
    finite_chunks: List[torch.Tensor] = []
    norms_all: List[float] = []
    bs = 64
    for i in range(0, len(puzzles), bs):
        cb = clues_t[i : i + bs]
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(cb, **kw)
        lg = out["digit_logits"].float()
        is_fin = torch.isfinite(lg).all(dim=(1, 2))
        pr = torch.where(is_fin[:, None], lg.argmax(dim=-1) + 1, torch.zeros_like(cb))
        preds_chunks.append(pr.cpu())
        finite_chunks.append(is_fin.cpu())
        if out.get("state_norms"):
            norms_all.append(float(out["state_norms"][-1]))

    preds = torch.cat(preds_chunks, dim=0).numpy()
    fin = torch.cat(finite_chunks, dim=0).numpy()
    clues_np = clues_t.cpu().numpy()
    sols_np = sols_t.cpu().numpy()

    n_solved = 0
    total_viol = 0
    emp_ok = 0
    emp_tot = 0
    solved_items: List[Tuple[str, Tuple[int, ...], List[int]]] = []

    for idx, p in enumerate(puzzles):
        pr_list = preds[idx].tolist()
        if not fin[idx]:
            total_viol += 81
        else:
            v = count_violations(p.clues, pr_list)
            total_viol += v
            if v == 0:
                n_solved += 1
                solved_items.append((p.puzzle_id, p.clues, pr_list))
        em = clues_np[idx] == 0
        emp_ok += int(((preds[idx] == sols_np[idx]) & em).sum())
        emp_tot += int(em.sum())

    if any(not np.isfinite(x) for x in norms_all):
        final_norm: Any = "inf"
    else:
        final_norm = round(float(statistics.mean(norms_all)), 3) if norms_all else 0.0

    layer_calls = int(depth_val) if kind == "loop2x2" else int(depth_val * 10)
    return {
        "n": len(puzzles),
        "depth": int(depth_val),
        "layer_calls": layer_calls,
        "solve_rate_pct": round(100.0 * n_solved / max(1, len(puzzles)), 2),
        "n_solved": n_solved,
        "empty_cell_acc_pct": round(100.0 * emp_ok / max(1, emp_tot), 2),
        "mean_violations": round(total_viol / max(1, len(puzzles)), 2),
        "nonfinite_grids": int((~fin).sum()),
        "final_state_norm": final_norm,
    }, solved_items


def _interp_at_time(points: List[Tuple[float, float]], target_ms: float) -> Optional[float]:
    """Piecewise-linear interpolation of `solve_rate(t)` at measured inference time `target_ms`.
    Returns `None` if `target_ms` is below the model's fastest measured depth; clamps at max depth
    if `target_ms` exceeds the model's deepest measured point (representing flat extra budget)."""
    pts = sorted(points, key=lambda x: x[0])
    if not pts or target_ms < pts[0][0] * 0.98:
        return None
    if target_ms <= pts[0][0]:
        return pts[0][1]
    if target_ms >= pts[-1][0]:
        return pts[-1][1]
    for (t0, y0), (t1, y1) in zip(pts[:-1], pts[1:]):
        if t0 <= target_ms <= t1:
            if t1 <= t0 + 1e-9:
                return max(y0, y1)
            alpha = (target_ms - t0) / (t1 - t0)
            return y0 + alpha * (y1 - y0)
    return pts[-1][1]


def _best_under_budget(points: List[Tuple[float, float]], budget_ms: float) -> Optional[float]:
    """Best achieved solve rate among measured depth points with `ms_per_puzzle <= budget_ms`."""
    ok = [y for t, y in points if t <= budget_ms + 1e-9]
    return max(ok) if ok else None


def main() -> None:
    ap = argparse.ArgumentParser(description="Arm 4B: Raw-Clue 2x2 Ablation + Stabilized TRM")
    ap.add_argument("--fast", action="store_true", help="Fast smoke test (1 seed, tiny steps)")
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--seeds", type=str, default="17,29,43")
    ap.add_argument("--skip-lean-cert", action="store_true")
    args = ap.parse_args()

    if args.fast:
        args.steps = 30
        args.batch_size = 32
        args.seeds = "17"

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    out_dir = Path(__file__).resolve().parent
    scratch_cache = Path(
        os.environ.get(
            "LCGRT_ARM4_CACHE_DIR",
            str(Path.home() / ".gemini" / "antigravity" / "scratch" / "lcgrt_arm4_cache"),
        )
    )
    splits = load_or_build_fresh_families(
        scratch_cache / "arm4b_fresh_families_v1.json",
        arm4_cache_path=scratch_cache / "sudoku_bench_tr500_id80_h60_e30.json",
    )
    fstats = family_stats(splits)

    specs = build_arm4b_models()
    param_counts = {name: fn().count_params() for name, fn, _ in specs}
    spread_pct = round((max(param_counts.values()) - min(param_counts.values())) / min(param_counts.values()) * 100.0, 2)

    print(
        f"[arm4b] Device={device} (bf16={use_bf16}) | seeds={seeds} | steps={args.steps} | "
        f"B={args.batch_size} | lr={args.lr} | param_spread={spread_pct}%",
        flush=True,
    )
    print(f"[arm4b] Params: {param_counts}", flush=True)
    print(f"[arm4b] Fresh families: {json.dumps(fstats)}", flush=True)

    aug = GPUSudokuSymmetryAugmentor(device)
    train_clues = torch.tensor([p.clues for p in splits["train_fresh"]], dtype=torch.long, device=device)
    train_sols = torch.tensor([p.solution for p in splits["train_fresh"]], dtype=torch.long, device=device)
    timing_batch = torch.tensor([p.clues for p in splits["fam2_fresh_hard"]], dtype=torch.long, device=device)

    per_seed: Dict[str, Any] = {}
    # Union pools across seeds strictly for Lean 4 grid-validity certification
    cert_union: Dict[str, Dict[str, Tuple[str, Tuple[int, ...], List[int]]]] = {
        "G1_S1_Peer_Stab_K96": {},
        "G0_S1_Dense_Stab_K96": {},
        "TRM_MLP_Stab_T24": {},
    }
    t0_all = time.perf_counter()

    for seed in seeds:
        print(f"\n==================== ARM 4B SEED {seed} ====================", flush=True)
        seed_out: Dict[str, Any] = {}
        for name, factory, kind in specs:
            model = factory()
            ema_m, tr_meta = _train_model(
                model, kind, train_clues, train_sols, aug,
                steps=args.steps, batch_size=args.batch_size, lr=args.lr,
                seed=seed, device=device, use_bf16=use_bf16, tag=name,
            )
            depths = LOOP_DEPTHS if kind == "loop2x2" else TRM_CYCLES
            timing_by_depth: Dict[str, Dict[str, float]] = {}
            eval_by_fam: Dict[str, Dict[str, Any]] = {f: {} for f in EVAL_FAMILIES}

            for dv in depths:
                tm = _measure_inference_ms(
                    ema_m, kind, timing_batch, dv, device=device, use_bf16=use_bf16,
                    warmup_runs=(1 if args.fast else 3),
                    timed_runs=(2 if args.fast else 7),
                )
                timing_by_depth[str(dv)] = tm
                for fam in EVAL_FAMILIES:
                    ev, solved = _eval_family_at_depth(
                        ema_m, kind, splits[fam], dv, device=device, use_bf16=use_bf16,
                    )
                    ev["ms_per_puzzle"] = tm["ms_per_puzzle"]
                    eval_by_fam[fam][str(dv)] = ev

                    if fam in OOD_FAMILIES:
                        if name == "G1_S1_Peer_Stab" and dv == 96:
                            for it in solved:
                                cert_union["G1_S1_Peer_Stab_K96"][it[0]] = it
                        elif name == "G0_S1_Dense_Stab" and dv == 96:
                            for it in solved:
                                cert_union["G0_S1_Dense_Stab_K96"][it[0]] = it
                        elif name == "TRM_MLP_Stab" and dv == 24:
                            for it in solved:
                                cert_union["TRM_MLP_Stab_T24"][it[0]] = it

            spec = ema_m.spectral_audit() if hasattr(ema_m, "spectral_audit") else {"has_adapter": False}
            peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if device.type == "cuda" else 0.0
            seed_out[name] = {
                "params": param_counts[name],
                "kind": kind,
                "train": tr_meta,
                "spectral": spec,
                "peak_vram_mib": peak_mb,
                "timing_by_depth": timing_by_depth,
                "eval": eval_by_fam,
            }

            d_mid = "32" if kind == "loop2x2" else "8"
            d_top = "96" if kind == "loop2x2" else "24"
            print(
                f"  ==> [{name:18s} s{seed}] "
                f"@d={d_mid} ({timing_by_depth[d_mid]['ms_per_puzzle']:.3f} ms/p): "
                f"Hard={eval_by_fam['fam2_fresh_hard'][d_mid]['solve_rate_pct']:5.1f}% "
                f"Ext={eval_by_fam['fam3_fresh_extreme'][d_mid]['solve_rate_pct']:5.1f}% "
                f"Sym={eval_by_fam['fam4_centrosym_hard'][d_mid]['solve_rate_pct']:5.1f}% | "
                f"@d={d_top} ({timing_by_depth[d_top]['ms_per_puzzle']:.3f} ms/p): "
                f"Hard={eval_by_fam['fam2_fresh_hard'][d_top]['solve_rate_pct']:5.1f}% "
                f"Ext={eval_by_fam['fam3_fresh_extreme'][d_top]['solve_rate_pct']:5.1f}% "
                f"Sym={eval_by_fam['fam4_centrosym_hard'][d_top]['solve_rate_pct']:5.1f}% "
                f"norm={eval_by_fam['fam2_fresh_hard'][d_top]['final_state_norm']} | vram={peak_mb}MiB",
                flush=True,
            )
            del model, ema_m
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

        per_seed[str(seed)] = seed_out
        # Durable incremental progress checkpoint after each seed
        (out_dir / "arm4b_progress.json").write_text(
            json.dumps({"completed_seeds": list(per_seed.keys()), "per_seed": per_seed}, indent=2),
            encoding="utf-8",
        )

    # Aggregate 3-seed mean +/- std across depths, families, and matched measured inference times!
    agg: Dict[str, Any] = {}
    for name, _, kind in specs:
        depths = [str(d) for d in (LOOP_DEPTHS if kind == "loop2x2" else TRM_CYCLES)]
        srows = [per_seed[str(s)][name] for s in seeds]
        agg_m: Dict[str, Any] = {"params": param_counts[name], "kind": kind, "by_family": {}}
        for fam in EVAL_FAMILIES:
            agg_m["by_family"][fam] = {}
            for dk in depths:
                rows_d = [r["eval"][fam][dk] for r in srows]
                norms = [r["final_state_norm"] for r in rows_d]
                if any(x == "inf" or (isinstance(x, (int, float)) and not np.isfinite(x)) for x in norms):
                    norm_summary: Any = "inf"
                else:
                    norm_summary = round(statistics.mean(float(x) for x in norms), 3)
                agg_m["by_family"][fam][dk] = {
                    "layer_calls": rows_d[0]["layer_calls"],
                    "ms_per_puzzle": round(statistics.mean(float(r["ms_per_puzzle"]) for r in rows_d), 4),
                    "solve_rate_pct": _mean_std([float(r["solve_rate_pct"]) for r in rows_d]),
                    "empty_cell_acc_pct": _mean_std([float(r["empty_cell_acc_pct"]) for r in rows_d]),
                    "mean_violations": _mean_std([float(r["mean_violations"]) for r in rows_d]),
                    "final_state_norm": norm_summary,
                }
        agg[name] = agg_m

    # Compute exact matched-inference-time comparisons anchored to `G1_S1_Peer_Stab`'s measured K={16,32,64,96} times!
    anchor_times: Dict[str, float] = {}
    for dk in ("16", "32", "64", "96"):
        anchor_times[f"t_K{dk}"] = agg["G1_S1_Peer_Stab"]["by_family"]["fam2_fresh_hard"][dk]["ms_per_puzzle"]

    time_matched: Dict[str, Any] = {"anchor_ms_per_puzzle": anchor_times, "by_family": {}}
    for fam in EVAL_FAMILIES:
        time_matched["by_family"][fam] = {}
        for t_label, t_budget in anchor_times.items():
            row_t: Dict[str, Any] = {"budget_ms_per_puzzle": t_budget, "models": {}}
            for name, _, kind in specs:
                depths = [str(d) for d in (LOOP_DEPTHS if kind == "loop2x2" else TRM_CYCLES)]
                seed_interp: List[float] = []
                seed_step: List[float] = []
                for s in seeds:
                    pts = [
                        (
                            float(per_seed[str(s)][name]["eval"][fam][dk]["ms_per_puzzle"]),
                            float(per_seed[str(s)][name]["eval"][fam][dk]["solve_rate_pct"]),
                        )
                        for dk in depths
                    ]
                    vi = _interp_at_time(pts, t_budget)
                    vs = _best_under_budget(pts, t_budget)
                    if vi is not None:
                        seed_interp.append(vi)
                    if vs is not None:
                        seed_step.append(vs)
                row_t["models"][name] = {
                    "interp_solve_pct": _mean_std(seed_interp) if seed_interp else None,
                    "best_le_budget_solve_pct": _mean_std(seed_step) if seed_step else None,
                }
            time_matched["by_family"][fam][t_label] = row_t

    # Also compute explicit 2x2 factorial main effects & interaction at `t_K32`, `t_K64`, and `t_K96`!
    factorial_decomp: Dict[str, Any] = {}
    for t_label in ("t_K32", "t_K64", "t_K96"):
        factorial_decomp[t_label] = {}
        for fam in OOD_FAMILIES:
            ms = time_matched["by_family"][fam][t_label]["models"]
            def _val(k: str) -> float:
                x = ms[k]["interp_solve_pct"]
                return float(x["mean"]) if x is not None else float("nan")
            g0s0 = _val("G0_S0_Dense_PreLN")
            g1s0 = _val("G1_S0_Peer_PreLN")
            g0s1 = _val("G0_S1_Dense_Stab")
            g1s1 = _val("G1_S1_Peer_Stab")
            trm_b = _val("TRM_MLP_Base")
            trm_s = _val("TRM_MLP_Stab")
            def _sub(a: float, b: float) -> Optional[float]:
                return None if (math.isnan(a) or math.isnan(b)) else round(a - b, 2)
            factorial_decomp[t_label][fam] = {
                "G0_S0": None if math.isnan(g0s0) else g0s0,
                "G1_S0": None if math.isnan(g1s0) else g1s0,
                "G0_S1": None if math.isnan(g0s1) else g0s1,
                "G1_S1": None if math.isnan(g1s1) else g1s1,
                "TRM_MLP_Base": None if math.isnan(trm_b) else trm_b,
                "TRM_MLP_Stab": None if math.isnan(trm_s) else trm_s,
                "graph_effect_without_stab": _sub(g1s0, g0s0),
                "graph_effect_with_stab": _sub(g1s1, g0s1),
                "stab_effect_without_graph": _sub(g0s1, g0s0),
                "stab_effect_with_graph": _sub(g1s1, g1s0),
                "interaction_graph_x_stab": (
                    None if any(math.isnan(v) for v in (g1s1, g0s1, g1s0, g0s0))
                    else round((g1s1 - g0s1) - (g1s0 - g0s0), 2)
                ),
                "trm_stab_gain": _sub(trm_s, trm_b),
                "peer_stab_minus_trm_stab": _sub(g1s1, trm_s),
            }

    # Standalone Lean 4 Solution Certification (certifies returned grids solve puzzles, NOT dynamics!)
    lean_cert: Dict[str, Any] = {"skipped": bool(args.skip_lean_cert), "scope_note": "Certifies returned grid validity IsSolution clues sol only (union coverage across seeds, NOT single-checkpoint accuracy and NOT learned dynamics contractivity)."}
    if not args.skip_lean_cert:
        total_ood_n = sum(len(splits[f]) for f in OOD_FAMILIES)
        lean_cert["total_ood_puzzles"] = total_ood_n
        lean_cert["pools"] = {}
        for pool_name, pool_dict in cert_union.items():
            items = list(pool_dict.values())
            print(f"[arm4b] Standalone Lean 4 certifying {len(items)}/{total_ood_n} unique union solutions for {pool_name}...", flush=True)
            tot_ok = 0
            axs: set[str] = set()
            passed = True
            chunks = []
            for ci in range(0, len(items), 45):
                cr = certify_solutions_in_lean4(items[ci : ci + 45])
                chunks.append(cr)
                tot_ok += cr["n_certified"]
                axs.update(cr.get("axioms", []))
                if not cr["passed"]:
                    passed = False
            lean_cert["pools"][pool_name] = {
                "passed": passed,
                "n_certified": tot_ok,
                "n_union_solved": len(items),
                "total_ood_puzzles": total_ood_n,
                "union_coverage_pct": round(100.0 * len(items) / max(1, total_ood_n), 2),
                "axioms": sorted(axs),
                "chunks": chunks,
            }
            print(
                f"  -> {pool_name}: {tot_ok}/{len(items)} certified (passed={passed}, "
                f"union_coverage={len(items)}/{total_ood_n}, axioms={sorted(axs)})",
                flush=True,
            )

    summary = {
        "config": {
            "seeds": seeds,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "device": str(device),
            "bf16": use_bf16,
            "param_spread_pct": spread_pct,
            "total_elapsed_s": round(time.perf_counter() - t0_all, 2),
        },
        "param_counts": param_counts,
        "fresh_families": fstats,
        "aggregate_3seed": agg,
        "time_matched_3seed": time_matched,
        "factorial_2x2_decomposition": factorial_decomp,
        "lean4_solution_certification": lean_cert,
        "per_seed": per_seed,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # Clean up temporary progress file once full summary is written
    prog_p = out_dir / "arm4b_progress.json"
    if prog_p.exists():
        prog_p.unlink()
    print(f"\n[arm4b] DONE in {summary['config']['total_elapsed_s']}s -> summary.json", flush=True)


if __name__ == "__main__":
    main()

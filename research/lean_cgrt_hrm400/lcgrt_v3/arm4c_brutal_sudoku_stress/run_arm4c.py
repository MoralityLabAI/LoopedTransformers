"""Arm 4C: Brutal 9x9 Sudoku Monster Stress Benchmark (Zero-Saturation Raw-Clue Extrapolation).

Tests all 6 tightly param-matched (~945k params, 1.00% spread) Arm 4B raw-clue models
across 3 independent seeds (`17, 29, 43`) trained strictly on standard `train_fresh`
(mean MRV backtracks 0.68) and evaluated zero-shot with ZERO search and ZERO extra features
on 4 brutal non-saturating 9x9 Sudoku monster tiers (`10-422` MRV backtracks, 0% prop-solvable):
  - `tier1_mined_deep` (`N=30`):         Deep-backtracking mined minimal monsters (`med 13, max 74`)
  - `tier2_top95_hard` (`N=61`):         Norvig `top95.txt` hard split (`bt < 60, med 30`)
  - `tier3_top95_extreme` (`N=34`):      Norvig `top95.txt` extreme split (`bt >= 60, med 101.5, max 234`)
  - `tier4_world5_and_hardest` (`N=14`): World-Record 5 (`arto_inkala_2012`, `ai_escargot_2006`, `platinum_blonde`, `golden_nugget`, `easter_monster`) + 9 Norvig `hardest.txt`

Sweeps test-time recursion out to 12x training depth:
  - 2x2 Looped models: `K in {16, 32, 64, 96, 128, 192}` (16..192 visits)
  - TRM models:        `T in {4, 8, 16, 24, 32, 48}`     (40..480 effective layers)
with interleaved uncontended GPU latency calibration (`ms/puzzle`, `torch.cuda.synchronize()`)
and standalone Lean 4 solution certification (`SudokuLean/Sudoku.lean`).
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

from lcgrt_v3.arm4_sudoku_cgrt_vs_trm.run_arm4 import GPUSudokuSymmetryAugmentor
from lcgrt_v3.arm4_sudoku_cgrt_vs_trm.sudoku_engine import (
    SudokuPuzzle,
    certify_solutions_in_lean4,
    count_violations,
)
from lcgrt_v3.arm4b_sudoku_2x2_ablation.fresh_families import load_or_build_fresh_families
from lcgrt_v3.arm4b_sudoku_2x2_ablation.models import build_arm4b_models
from lcgrt_v3.arm4b_sudoku_2x2_ablation.run_arm4b import (
    _best_under_budget,
    _interp_at_time,
    _mean_std,
    _train_model,
)
from .brutal_monsters import brutal_suite_stats, load_or_build_brutal_suite


LOOP_DEPTHS_4C: Tuple[int, ...] = (16, 32, 64, 96, 128, 192)
TRM_CYCLES_4C: Tuple[int, ...] = (4, 8, 16, 24, 32, 48)
TIERS_4C: Tuple[str, ...] = (
    "tier1_mined_deep",
    "tier2_top95_hard",
    "tier3_top95_extreme",
    "tier4_world5_and_hardest",
)


@torch.inference_mode()
def _eval_tier_at_depth(
    model: torch.nn.Module,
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
    fin_chunks: List[torch.Tensor] = []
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
        fin_chunks.append(is_fin.cpu())
        if out.get("state_norms"):
            norms_all.append(float(out["state_norms"][-1]))

    preds = torch.cat(preds_chunks, dim=0).numpy()
    fin = torch.cat(fin_chunks, dim=0).numpy()
    clues_np = clues_t.cpu().numpy()
    sols_np = sols_t.cpu().numpy()

    n_solved = 0
    n_near2 = 0
    tot_viol = 0
    emp_ok = 0
    emp_tot = 0
    solved_items: List[Tuple[str, Tuple[int, ...], List[int]]] = []
    solved_ids: List[str] = []

    for idx, p in enumerate(puzzles):
        pr_list = preds[idx].tolist()
        if not fin[idx]:
            tot_viol += 81
        else:
            v = count_violations(p.clues, pr_list)
            tot_viol += v
            if v == 0:
                n_solved += 1
                solved_items.append((p.puzzle_id, p.clues, pr_list))
                solved_ids.append(p.puzzle_id)
            if v <= 2:
                n_near2 += 1
        em = clues_np[idx] == 0
        emp_ok += int(((preds[idx] == sols_np[idx]) & em).sum())
        emp_tot += int(em.sum())

    if any(not np.isfinite(x) for x in norms_all):
        final_norm: Any = "inf"
    else:
        final_norm = round(float(statistics.mean(norms_all)), 3) if norms_all else 0.0

    layer_calls = int(depth_val) if kind == "loop2x2" else int(depth_val * 10)
    n = max(1, len(puzzles))
    return {
        "n": len(puzzles),
        "depth": int(depth_val),
        "layer_calls": layer_calls,
        "solve_rate_pct": round(100.0 * n_solved / n, 2),
        "near_miss_le2_pct": round(100.0 * n_near2 / n, 2),
        "n_solved": n_solved,
        "solved_ids": solved_ids,
        "empty_cell_acc_pct": round(100.0 * emp_ok / max(1, emp_tot), 2),
        "mean_violations": round(tot_viol / n, 2),
        "nonfinite_grids": int((~fin).sum()),
        "final_state_norm": final_norm,
    }, solved_items


@torch.inference_mode()
def _calibrate_interleaved_latency(
    bench_clues: torch.Tensor,
    *,
    device: torch.device,
    use_bf16: bool,
    n_rounds: int = 9,
) -> Dict[str, Dict[str, Any]]:
    specs = build_arm4b_models()
    models = {name: (fn().to(device).eval(), kind) for name, fn, kind in specs}
    B = bench_clues.shape[0]

    for name, (m, kind) in models.items():
        kw = {"K": 16} if kind == "loop2x2" else {"T_cycles": 4}
        for _ in range(4):
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                _ = m(bench_clues, **kw)
    if device.type == "cuda":
        torch.cuda.synchronize()

    samples: Dict[str, Dict[str, List[float]]] = {
        name: {str(d): [] for d in (LOOP_DEPTHS_4C if kind == "loop2x2" else TRM_CYCLES_4C)}
        for name, _, kind in specs
    }
    for _ in range(n_rounds):
        for name, (m, kind) in models.items():
            depths = LOOP_DEPTHS_4C if kind == "loop2x2" else TRM_CYCLES_4C
            for dv in depths:
                kw = {"K": dv} if kind == "loop2x2" else {"T_cycles": dv}
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    _ = m(bench_clues, **kw)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                samples[name][str(dv)].append((time.perf_counter() - t0) * 1000.0)

    out: Dict[str, Dict[str, Any]] = {}
    for name, _, kind in specs:
        depths = LOOP_DEPTHS_4C if kind == "loop2x2" else TRM_CYCLES_4C
        out[name] = {}
        for dv in depths:
            med = float(statistics.median(samples[name][str(dv)]))
            out[name][str(dv)] = {
                "batch_size": int(B),
                "batch_median_ms": round(med, 3),
                "ms_per_puzzle": round(med / max(1, B), 4),
            }
        pts = ", ".join(f"d={dv}:{out[name][str(dv)]['ms_per_puzzle']:.3f}ms" for dv in depths)
        print(f"[arm4c-lat] {name:18s} | {pts}", flush=True)

    del models
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Arm 4C: Brutal 9x9 Sudoku Monster Stress Benchmark")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--steps", type=int, default=2200)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--seeds", type=str, default="17,29,43")
    ap.add_argument("--skip-lean-cert", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--recalibrate-only", action="store_true")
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
    train_splits = load_or_build_fresh_families(
        scratch_cache / "arm4b_fresh_families_v1.json",
        arm4_cache_path=scratch_cache / "sudoku_bench_tr500_id80_h60_e30.json",
    )
    brutal_splits = load_or_build_brutal_suite(
        scratch_cache / "arm4c_brutal_monsters_v1.json",
        exclude_caches=[
            scratch_cache / "sudoku_bench_tr500_id80_h60_e30.json",
            scratch_cache / "arm4b_fresh_families_v1.json",
        ],
    )
    bstats = brutal_suite_stats(brutal_splits)
    specs = build_arm4b_models()
    param_counts = {name: fn().count_params() for name, fn, _ in specs}
    timing_batch = torch.tensor([p.clues for p in brutal_splits["tier2_top95_hard"]], dtype=torch.long, device=device)

    if args.recalibrate_only:
        sum_p = out_dir / "summary.json"
        summary = json.loads(sum_p.read_text(encoding="utf-8"))
        print(f"[arm4c] Recalibrating clean interleaved latency on {device} (B={timing_batch.shape[0]})...", flush=True)
        clean_lat = _calibrate_interleaved_latency(
            timing_batch, device=device, use_bf16=use_bf16, n_rounds=9
        )
        summary["clean_latency_by_model"] = clean_lat
        per_seed = summary["per_seed"]
        seeds_r = summary["config"]["seeds"]
        for s in seeds_r:
            for name, _, kind in specs:
                depths = [str(d) for d in (LOOP_DEPTHS_4C if kind == "loop2x2" else TRM_CYCLES_4C)]
                for tier in TIERS_4C:
                    for dk in depths:
                        per_seed[str(s)][name]["eval"][tier][dk]["ms_per_puzzle"] = clean_lat[name][dk]["ms_per_puzzle"]
                        summary["aggregate_3seed"][name]["by_tier"][tier][dk]["ms_per_puzzle"] = clean_lat[name][dk]["ms_per_puzzle"]
        anchors = {f"t_K{dk}": clean_lat["G1_S1_Peer_Stab"][dk]["ms_per_puzzle"] for dk in ("32", "64", "128", "192")}
        time_matched: Dict[str, Any] = {"anchor_ms_per_puzzle": anchors, "by_tier": {}}
        for tier in TIERS_4C:
            time_matched["by_tier"][tier] = {}
            for tl, tb in anchors.items():
                row_t: Dict[str, Any] = {"budget_ms_per_puzzle": tb, "models": {}}
                for name, _, kind in specs:
                    depths = [str(d) for d in (LOOP_DEPTHS_4C if kind == "loop2x2" else TRM_CYCLES_4C)]
                    s_int: List[float] = []
                    s_stp: List[float] = []
                    for s in seeds_r:
                        pts = [
                            (clean_lat[name][dk]["ms_per_puzzle"], float(per_seed[str(s)][name]["eval"][tier][dk]["solve_rate_pct"]))
                            for dk in depths
                        ]
                        vi = _interp_at_time(pts, tb)
                        vs = _best_under_budget(pts, tb)
                        if vi is not None:
                            s_int.append(vi)
                        if vs is not None:
                            s_stp.append(vs)
                    row_t["models"][name] = {
                        "interp_solve_pct": _mean_std(s_int) if s_int else None,
                        "best_le_budget_solve_pct": _mean_std(s_stp) if s_stp else None,
                    }
                time_matched["by_tier"][tier][tl] = row_t
        summary["time_matched_3seed"] = time_matched
        sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("[arm4c] Clean latency recalibration saved to summary.json", flush=True)
        return

    print(f"[arm4c] Device={device} (bf16={use_bf16}) | seeds={seeds} | steps={args.steps} | B={args.batch_size}", flush=True)
    print(f"[arm4c] Brutal Tiers: {json.dumps(bstats)}", flush=True)

    aug = GPUSudokuSymmetryAugmentor(device)
    train_clues = torch.tensor([p.clues for p in train_splits["train_fresh"]], dtype=torch.long, device=device)
    train_sols = torch.tensor([p.solution for p in train_splits["train_fresh"]], dtype=torch.long, device=device)

    # 1) Clean interleaved latency calibration upfront
    clean_lat = _calibrate_interleaved_latency(
        timing_batch, device=device, use_bf16=use_bf16, n_rounds=(3 if args.fast else 9)
    )

    prog_p = out_dir / "arm4c_progress.json"
    per_seed: Dict[str, Any] = {}
    cert_union: Dict[str, Dict[str, Tuple[str, Tuple[int, ...], List[int]]]] = {
        "G0_S1_Dense_Stab_K192": {},
        "G1_S1_Peer_Stab_K192": {},
        "TRM_MLP_Stab_T48": {},
    }
    if prog_p.exists() and not args.no_resume and not args.fast:
        try:
            saved = json.loads(prog_p.read_text(encoding="utf-8"))
            per_seed = saved.get("per_seed", {})
            for pname, pmap in saved.get("cert_union", {}).items():
                if pname in cert_union:
                    for pid, rec in pmap.items():
                        cert_union[pname][pid] = (rec[0], tuple(rec[1]), list(rec[2]))
            done_pairs = sum(len(v) for v in per_seed.values())
            print(f"[arm4c] Resuming from arm4c_progress.json ({done_pairs} completed seed-model runs)", flush=True)
        except Exception as exc:
            print(f"[arm4c] Ignoring corrupt progress file ({exc})", flush=True)

    t0_all = time.perf_counter()

    for seed in seeds:
        print(f"\n==================== ARM 4C SEED {seed} ====================", flush=True)
        seed_out: Dict[str, Any] = dict(per_seed.get(str(seed), {}))
        for name, factory, kind in specs:
            if name in seed_out:
                print(f"  ==> [{name:18s} s{seed}] SKIP (loaded from arm4c_progress.json)", flush=True)
                continue
            model = factory()
            ema_m, tr_meta = _train_model(
                model, kind, train_clues, train_sols, aug,
                steps=args.steps, batch_size=args.batch_size, lr=args.lr,
                seed=seed, device=device, use_bf16=use_bf16, tag=name,
            )
            depths = LOOP_DEPTHS_4C if kind == "loop2x2" else TRM_CYCLES_4C
            eval_by_tier: Dict[str, Dict[str, Any]] = {t: {} for t in TIERS_4C}

            for dv in depths:
                ms_p = clean_lat[name][str(dv)]["ms_per_puzzle"]
                for tier in TIERS_4C:
                    ev, solved = _eval_tier_at_depth(
                        ema_m, kind, brutal_splits[tier], dv, device=device, use_bf16=use_bf16
                    )
                    ev["ms_per_puzzle"] = ms_p
                    eval_by_tier[tier][str(dv)] = ev
                    if name == "G0_S1_Dense_Stab" and dv == 192:
                        for it in solved:
                            cert_union["G0_S1_Dense_Stab_K192"][it[0]] = it
                    elif name == "G1_S1_Peer_Stab" and dv == 192:
                        for it in solved:
                            cert_union["G1_S1_Peer_Stab_K192"][it[0]] = it
                    elif name == "TRM_MLP_Stab" and dv == 48:
                        for it in solved:
                            cert_union["TRM_MLP_Stab_T48"][it[0]] = it

            spec = ema_m.spectral_audit() if hasattr(ema_m, "spectral_audit") else {"has_adapter": False}
            peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if device.type == "cuda" else 0.0
            seed_out[name] = {
                "params": param_counts[name],
                "kind": kind,
                "train": tr_meta,
                "spectral": spec,
                "peak_vram_mib": peak_mb,
                "eval": eval_by_tier,
            }
            d_mid = "64" if kind == "loop2x2" else "16"
            d_top = "192" if kind == "loop2x2" else "48"
            print(
                f"  ==> [{name:18s} s{seed}] "
                f"@d={d_mid}: T1={eval_by_tier['tier1_mined_deep'][d_mid]['solve_rate_pct']:5.1f}% "
                f"T2={eval_by_tier['tier2_top95_hard'][d_mid]['solve_rate_pct']:5.1f}% "
                f"T3={eval_by_tier['tier3_top95_extreme'][d_mid]['solve_rate_pct']:5.1f}% "
                f"T4={eval_by_tier['tier4_world5_and_hardest'][d_mid]['solve_rate_pct']:5.1f}% | "
                f"@d={d_top}: T1={eval_by_tier['tier1_mined_deep'][d_top]['solve_rate_pct']:5.1f}% "
                f"T2={eval_by_tier['tier2_top95_hard'][d_top]['solve_rate_pct']:5.1f}% "
                f"T3={eval_by_tier['tier3_top95_extreme'][d_top]['solve_rate_pct']:5.1f}% "
                f"T4={eval_by_tier['tier4_world5_and_hardest'][d_top]['solve_rate_pct']:5.1f}% "
                f"norm={eval_by_tier['tier3_top95_extreme'][d_top]['final_state_norm']}",
                flush=True,
            )
            del model, ema_m
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

            per_seed[str(seed)] = seed_out
            if not args.fast:
                ser_cert = {
                    pn: {pid: [it[0], list(it[1]), list(it[2])] for pid, it in pm.items()}
                    for pn, pm in cert_union.items()
                }
                prog_p.write_text(
                    json.dumps({"per_seed": per_seed, "cert_union": ser_cert}, indent=2),
                    encoding="utf-8",
                )

    # Aggregate 3-seed means +/- std
    agg: Dict[str, Any] = {}
    for name, _, kind in specs:
        depths = [str(d) for d in (LOOP_DEPTHS_4C if kind == "loop2x2" else TRM_CYCLES_4C)]
        srows = [per_seed[str(s)][name] for s in seeds]
        agg[name] = {"params": param_counts[name], "kind": kind, "by_tier": {}}
        for tier in TIERS_4C:
            agg[name]["by_tier"][tier] = {}
            for dk in depths:
                rows_d = [r["eval"][tier][dk] for r in srows]
                norms = [r["final_state_norm"] for r in rows_d]
                norm_s: Any = (
                    "inf"
                    if any(x == "inf" or (isinstance(x, (int, float)) and not np.isfinite(x)) for x in norms)
                    else round(statistics.mean(float(x) for x in norms), 3)
                )
                agg[name]["by_tier"][tier][dk] = {
                    "layer_calls": rows_d[0]["layer_calls"],
                    "ms_per_puzzle": clean_lat[name][dk]["ms_per_puzzle"],
                    "solve_rate_pct": _mean_std([float(r["solve_rate_pct"]) for r in rows_d]),
                    "near_miss_le2_pct": _mean_std([float(r["near_miss_le2_pct"]) for r in rows_d]),
                    "empty_cell_acc_pct": _mean_std([float(r["empty_cell_acc_pct"]) for r in rows_d]),
                    "mean_violations": _mean_std([float(r["mean_violations"]) for r in rows_d]),
                    "final_state_norm": norm_s,
                }

    # Matched measured wall-clock time tables anchored to `G1_S1_Peer_Stab` at K={32, 64, 128, 192}
    anchors = {
        f"t_K{dk}": clean_lat["G1_S1_Peer_Stab"][dk]["ms_per_puzzle"]
        for dk in ("32", "64", "128", "192")
    }
    time_matched: Dict[str, Any] = {"anchor_ms_per_puzzle": anchors, "by_tier": {}}
    for tier in TIERS_4C:
        time_matched["by_tier"][tier] = {}
        for tl, tb in anchors.items():
            row_t: Dict[str, Any] = {"budget_ms_per_puzzle": tb, "models": {}}
            for name, _, kind in specs:
                depths = [str(d) for d in (LOOP_DEPTHS_4C if kind == "loop2x2" else TRM_CYCLES_4C)]
                s_int: List[float] = []
                s_stp: List[float] = []
                for s in seeds:
                    pts = [
                        (clean_lat[name][dk]["ms_per_puzzle"], float(per_seed[str(s)][name]["eval"][tier][dk]["solve_rate_pct"]))
                        for dk in depths
                    ]
                    vi = _interp_at_time(pts, tb)
                    vs = _best_under_budget(pts, tb)
                    if vi is not None:
                        s_int.append(vi)
                    if vs is not None:
                        s_stp.append(vs)
                row_t["models"][name] = {
                    "interp_solve_pct": _mean_std(s_int) if s_int else None,
                    "best_le_budget_solve_pct": _mean_std(s_stp) if s_stp else None,
                }
            time_matched["by_tier"][tier][tl] = row_t

    # Classic monster solve frequency ledger (how many of the 3 seeds solved each famous monster at max depth)
    monster_ledger: Dict[str, Dict[str, int]] = {}
    for p in brutal_splits["tier4_world5_and_hardest"]:
        monster_ledger[p.puzzle_id] = {}
        for name, _, kind in specs:
            d_top = "192" if kind == "loop2x2" else "48"
            cnt = sum(1 for s in seeds if p.puzzle_id in per_seed[str(s)][name]["eval"]["tier4_world5_and_hardest"][d_top]["solved_ids"])
            monster_ledger[p.puzzle_id][name] = cnt

    # Standalone Lean 4 certification of unique union solutions across all 4 brutal tiers
    total_monsters = sum(len(brutal_splits[t]) for t in TIERS_4C)
    lean_cert: Dict[str, Any] = {
        "skipped": bool(args.skip_lean_cert),
        "total_brutal_puzzles": total_monsters,
        "scope_note": "Standalone Lean 4 certifies returned grid validity (IsSolution clues sol) only — NOT learned dynamics contractivity. Counts represent 3-seed union coverage, distinct from single-checkpoint means.",
        "pools": {},
    }
    if not args.skip_lean_cert:
        for pname, pdict in cert_union.items():
            items = list(pdict.values())
            print(f"[arm4c] Lean 4 certifying {len(items)}/{total_monsters} unique union brutal solutions for {pname}...", flush=True)
            tot_ok = 0
            axs: set[str] = set()
            passed = True
            for ci in range(0, len(items), 45):
                cr = certify_solutions_in_lean4(items[ci : ci + 45])
                tot_ok += cr["n_certified"]
                axs.update(cr.get("axioms", []))
                if not cr["passed"]:
                    passed = False
            lean_cert["pools"][pname] = {
                "passed": passed,
                "n_certified": tot_ok,
                "n_union_solved": len(items),
                "total_brutal_puzzles": total_monsters,
                "union_coverage_pct": round(100.0 * len(items) / max(1, total_monsters), 2),
                "axioms": sorted(axs),
            }
            print(f"  -> {pname}: {tot_ok}/{len(items)} certified (passed={passed}, axioms={sorted(axs)})", flush=True)

    summary = {
        "config": {
            "seeds": seeds,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "device": str(device),
            "bf16": use_bf16,
            "total_elapsed_s": round(time.perf_counter() - t0_all, 2),
        },
        "param_counts": param_counts,
        "brutal_tiers": bstats,
        "clean_latency_by_model": clean_lat,
        "aggregate_3seed": agg,
        "time_matched_3seed": time_matched,
        "classic_monster_ledger": monster_ledger,
        "lean4_solution_certification": lean_cert,
        "per_seed": per_seed,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    prog_p = out_dir / "arm4c_progress.json"
    if prog_p.exists():
        prog_p.unlink()
    print(f"\n[arm4c] DONE in {summary['config']['total_elapsed_s']}s -> summary.json", flush=True)


if __name__ == "__main__":
    main()

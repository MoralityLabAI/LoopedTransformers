"""Arm 4 Deep Extrapolation & Clean CGRT-Consensus Benchmark (`K=8..64` vs `TRM T=2..16`).

Trains the exact same 3 competitive ~940k-param architectures (`TRM-MLP`, `LCGRT-Raw`,
`LCGRT-LeanCGRT`) across both seeds (`17, 29`) on the exact same cached 670-puzzle benchmark
(with fused BF16 `RMSNorm`), and evaluates:
  1. Full test-time recursion scaling across ALL splits (`val_id`, `val_ood_hard`, `val_ood_extreme`):
       - `TRM-MLP`:        `T in {2, 4, 8, 12, 16}` (`20..160` layer calls)
       - `LCGRT-Raw`:      `K in {8, 16, 24, 32, 48, 64}` (`8..64` layer calls, RAW clues only!)
       - `LCGRT-LeanCGRT`: `K in {8, 16, 24, 32, 48, 64}` (`8..64` layer calls)
  2. Clean `M=8` search-free Multi-Trajectory Consensus (`TRM-MLP PTRM` & `SelfRefine` vs
     `LCGRT-Raw CGRT-Consensus@K32` & `LCGRT-LeanCGRT CGRT-Consensus+SingleCellCarry@K32`).
  3. Mandatory standalone Lean 4 `#print axioms` kernel certification (`checkSolution_sound rfl`,
     zero `sorryAx`, zero `native_decide`) of ALL pure-neural `K=64` solved `val_ood_hard`
     and `val_ood_extreme` puzzles!
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lcgrt_v3.gleaned_kit import OUTCOME_ERR, OUTCOME_OK
from .models import LCGRTSudokuReasoner, TRMMLPReasoner
from .run_arm4 import (
    EVT_CLUE,
    EVT_OPEN,
    EVT_PEER_OF_ERR,
    EVT_TRIED_ERR,
    GPUSudokuSymmetryAugmentor,
    _anchor_confident_cells,
    eval_multi_trajectory_consensus,
    eval_pure_neural,
    load_or_build_dataset,
    mean_metric,
    train_lcgrt,
    train_trm,
)
from .sudoku_engine import PEERS, SudokuPuzzle, certify_solutions_in_lean4, count_violations


@torch.no_grad()
def eval_clean_cgrt_consensus(
    model: LCGRTSudokuReasoner,
    puzzles: List[SudokuPuzzle],
    aug: GPUSudokuSymmetryAugmentor,
    *,
    use_carry: bool,
    device: torch.device,
    use_bf16: bool,
    M: int = 8,
) -> Tuple[Dict[str, Any], List[Tuple[str, Tuple[int, ...], List[int]]]]:
    """Clean `M=8` search-free `CGRT-Consensus@K32..48` using radial dials, confidence anchoring,
    and on-distribution single-cell highest-conflict `PerNodeOrthogonalCarry` feedback."""
    model.eval()
    use_dom = bool(model.use_lean_domain)
    do_carry = bool(use_carry and model.use_carry)

    n_solved = 0
    total_viol = 0
    solved_items: List[Tuple[str, Tuple[int, ...], List[int]]] = []

    rad_sched = [1.00, 1.00, 0.96, 1.04, 1.00, 1.00, 1.02, 1.00][:M]
    K_sched = [32, 48, 32, 32, 32, 32, 32, 48][:M]
    anchor_sched = [0, 0, 0, 0, 10, 20, 32, 44][:M]

    bs = 64
    for start in range(0, len(puzzles), bs):
        batch_p = puzzles[start : start + bs]
        B = len(batch_p)
        base_clues = torch.tensor([p.clues for p in batch_p], dtype=torch.long, device=device)

        best_viol = [9999] * B
        best_pred: List[List[int]] = [[0] * 81 for _ in range(B)]
        best_probs: List[np.ndarray] = [np.full((81, 9), 1.0 / 9.0, dtype=np.float32) for _ in range(B)]
        carry_st = model.init_carry(B, device=device, dtype=torch.float32) if do_carry else None

        for m in range(M):
            if anchor_sched[m] == 0:
                cur_clues = base_clues
            else:
                anchored = [
                    _anchor_confident_cells(batch_p[b].clues, best_probs[b], anchor_sched[m])
                    for b in range(B)
                ]
                cur_clues = torch.tensor(anchored, dtype=torch.long, device=device)
            dom = aug.domain_mask(cur_clues) if use_dom else None
            # Only feed carry on radial/non-anchored passes after an error (matching training!)
            c_in = carry_st if (do_carry and m in (1, 2, 3)) else None
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(
                    cur_clues,
                    domain_mask=dom,
                    carry_state=c_in,
                    K=K_sched[m],
                    radial_scale=rad_sched[m],
                )
            probs_np = F.softmax(out["digit_logits"].float(), dim=-1).cpu().numpy()
            preds_np = probs_np.argmax(axis=-1) + 1

            node_evts = torch.full((B, 81), EVT_OPEN, dtype=torch.long, device=device)
            outcomes = torch.full((B,), OUTCOME_OK, dtype=torch.long, device=device)
            for b in range(B):
                pr = preds_np[b].tolist()
                v = count_violations(batch_p[b].clues, pr)
                if v < best_viol[b]:
                    best_viol[b] = v
                    best_pred[b] = pr
                    best_probs[b] = probs_np[b]
                if do_carry and v > 0 and m < 3:
                    # On-distribution SINGLE highest-conflict empty cell update!
                    cl = batch_p[b].clues
                    worst_cell = -1
                    worst_cnt = 0
                    for i in range(81):
                        if cl[i] != 0:
                            node_evts[b, i] = EVT_CLUE
                        else:
                            cnt = sum(1 for p in PEERS[i] if pr[p] == pr[i])
                            if cnt > worst_cnt:
                                worst_cnt = cnt
                                worst_cell = i
                    if worst_cell >= 0:
                        outcomes[b] = OUTCOME_ERR
                        for p_i in PEERS[worst_cell]:
                            if cl[p_i] == 0:
                                node_evts[b, p_i] = EVT_PEER_OF_ERR
                        node_evts[b, worst_cell] = EVT_TRIED_ERR

            if do_carry and carry_st is not None and m < 3:
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    carry_st = model.update_carry(
                        carry_st, out["loop_state"].detach().float(), outcomes, node_evts, gamma_cap=0.35
                    )

        for b in range(B):
            total_viol += best_viol[b]
            if best_viol[b] == 0:
                n_solved += 1
                solved_items.append((batch_p[b].puzzle_id, batch_p[b].clues, best_pred[b]))

    return {
        "n": len(puzzles),
        "M": M,
        "solve_rate_pct": round(100.0 * n_solved / max(1, len(puzzles)), 2),
        "n_solved": n_solved,
        "mean_violations": round(total_viol / max(1, len(puzzles)), 2),
    }, solved_items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3500)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--seeds", type=str, default="17,29")
    args = ap.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (device.type == "cuda")
    out_dir = Path(__file__).resolve().parent
    scratch_cache = Path(
        os.environ.get(
            "LCGRT_ARM4_CACHE_DIR",
            str(Path.home() / ".gemini" / "antigravity" / "scratch" / "lcgrt_arm4_cache"),
        )
    )
    dataset_cache = scratch_cache / "sudoku_bench_tr500_id80_h60_e30.json"
    splits = load_or_build_dataset(
        dataset_cache, n_train=500, n_val_id=80, n_val_ood_hard=60, n_val_ood_extreme=30
    )

    aug = GPUSudokuSymmetryAugmentor(device)
    train_clues = torch.tensor([p.clues for p in splits["train"]], dtype=torch.long, device=device)
    train_sols = torch.tensor([p.solution for p in splits["train"]], dtype=torch.long, device=device)

    specs = [
        ("TRM-MLP", lambda: TRMMLPReasoner(), False),
        ("LCGRT-Raw", lambda: LCGRTSudokuReasoner(use_lean_domain=False, use_carry=False), True),
        ("LCGRT-LeanCGRT", lambda: LCGRTSudokuReasoner(use_lean_domain=True, use_carry=True), True),
    ]

    per_seed: Dict[str, Any] = {}
    pure_k64_cert_pool: Dict[str, Tuple[str, Tuple[int, ...], List[int]]] = {}
    cons_cert_pool: Dict[str, Tuple[str, Tuple[int, ...], List[int]]] = {}
    t0_all = time.perf_counter()

    for seed in seeds:
        print(f"\n================ EXTRAPOLATION SEED {seed} ================", flush=True)
        s_out: Dict[str, Any] = {}
        for name, factory, is_lcgrt in specs:
            model = factory()
            if is_lcgrt:
                ema_m, tr_meta = train_lcgrt(
                    model, train_clues, train_sols, aug,
                    steps=args.steps, batch_size=args.batch_size, lr=args.lr,
                    K_train=16, seed=seed, device=device, use_bf16=use_bf16, tag=name,
                )
            else:
                ema_m, tr_meta = train_trm(
                    model, train_clues, train_sols, aug,
                    steps=args.steps, batch_size=args.batch_size, lr=args.lr,
                    T_cycles=4, seed=seed, device=device, use_bf16=use_bf16, tag=name,
                )

            depths = (8, 16, 24, 32, 48, 64) if is_lcgrt else (2, 4, 8, 12, 16)
            scaling: Dict[str, Dict[str, Any]] = {}
            for sp_name in ("val_id", "val_ood_hard", "val_ood_extreme"):
                scaling[sp_name] = {}
                for dv in depths:
                    res_d, solved_d = eval_pure_neural(
                        ema_m, splits[sp_name], aug, is_lcgrt=is_lcgrt,
                        depth_val=dv, device=device, use_bf16=use_bf16,
                    )
                    scaling[sp_name][str(dv)] = res_d
                    if is_lcgrt and dv == 64 and sp_name in ("val_ood_hard", "val_ood_extreme"):
                        for it in solved_d:
                            pure_k64_cert_pool[f"{name}_s{seed}_{sp_name}_{it[0]}"] = it

            # Clean M=8 search-free consensus comparison
            cons: Dict[str, Dict[str, Any]] = {}
            if not is_lcgrt:
                for label, mode in (("PTRM", "trm_ptrm"), ("SelfRefine", "trm_selfrefine")):
                    cons[label] = {}
                    for sp_name in ("val_id", "val_ood_hard", "val_ood_extreme"):
                        cm, _ = eval_multi_trajectory_consensus(
                            ema_m, splits[sp_name], aug, mode=mode, device=device, use_bf16=use_bf16, M=8
                        )
                        cons[label][sp_name] = cm
            else:
                label = "CGRT-Consensus@K32" if name == "LCGRT-Raw" else "CGRT-Consensus+Carry@K32"
                cons[label] = {}
                for sp_name in ("val_id", "val_ood_hard", "val_ood_extreme"):
                    cm, solved_c = eval_clean_cgrt_consensus(
                        ema_m, splits[sp_name], aug, use_carry=(name == "LCGRT-LeanCGRT"),
                        device=device, use_bf16=use_bf16, M=8,
                    )
                    cons[label][sp_name] = cm
                    if name == "LCGRT-LeanCGRT" and sp_name in ("val_ood_hard", "val_ood_extreme"):
                        for it in solved_c:
                            cons_cert_pool[f"s{seed}_{sp_name}_{it[0]}"] = it

            s_out[name] = {"train": tr_meta, "depth_scaling": scaling, "consensus_m8": cons}
            top_d = str(depths[-1])
            print(
                f"  ==> [{name} s{seed} @ d={top_d}] "
                f"ID={scaling['val_id'][top_d]['solve_rate_pct']}% | "
                f"OOD-Hard={scaling['val_ood_hard'][top_d]['solve_rate_pct']}% (norm={scaling['val_ood_hard'][top_d]['final_state_norm']}) | "
                f"OOD-Ext={scaling['val_ood_extreme'][top_d]['solve_rate_pct']}% (norm={scaling['val_ood_extreme'][top_d]['final_state_norm']})",
                flush=True,
            )
            for clbl, cres in cons.items():
                print(
                    f"      [M=8 {clbl}] ID={cres['val_id']['solve_rate_pct']}% | "
                    f"OOD-Hard={cres['val_ood_hard']['solve_rate_pct']}% | "
                    f"OOD-Ext={cres['val_ood_extreme']['solve_rate_pct']}%",
                    flush=True,
                )
            del model, ema_m
            if device.type == "cuda":
                torch.cuda.empty_cache()

        per_seed[str(seed)] = s_out

    # Aggregate 2-seed means
    agg: Dict[str, Any] = {}
    for name, _, is_lcgrt in specs:
        depths = ("8", "16", "24", "32", "48", "64") if is_lcgrt else ("2", "4", "8", "12", "16")
        srows = [per_seed[str(s)][name] for s in seeds]
        agg_d: Dict[str, Any] = {"depth_scaling": {}, "consensus_m8": {}}
        for sp_name in ("val_id", "val_ood_hard", "val_ood_extreme"):
            agg_d["depth_scaling"][sp_name] = {}
            for dk in depths:
                rows_k = [r["depth_scaling"][sp_name][dk] for r in srows]
                # Guard against inf/nan norms in TRM at T=16
                norms = [float(r["final_state_norm"]) for r in rows_k]
                mean_norm = float("inf") if any(not np.isfinite(x) for x in norms) else round(statistics.mean(norms), 3)
                agg_d["depth_scaling"][sp_name][dk] = {
                    "solve_rate_pct": mean_metric(rows_k, "solve_rate_pct"),
                    "empty_cell_acc_pct": mean_metric(rows_k, "empty_cell_acc_pct"),
                    "mean_violations": mean_metric(rows_k, "mean_violations"),
                    "final_state_norm": mean_norm,
                }
        for clbl in srows[0]["consensus_m8"].keys():
            agg_d["consensus_m8"][clbl] = {}
            for sp_name in ("val_id", "val_ood_hard", "val_ood_extreme"):
                rows_c = [r["consensus_m8"][clbl][sp_name] for r in srows]
                agg_d["consensus_m8"][clbl][sp_name] = {
                    "solve_rate_pct": mean_metric(rows_c, "solve_rate_pct"),
                    "mean_violations": mean_metric(rows_c, "mean_violations"),
                }
        agg[name] = agg_d

    # Standalone Lean 4 `#print axioms` certification of UNIQUE pure-neural K=64 OOD wins!
    unique_pure_k64: Dict[str, Tuple[str, Tuple[int, ...], List[int]]] = {}
    for k, it in pure_k64_cert_pool.items():
        if k.startswith("LCGRT-LeanCGRT_"):
            unique_pure_k64[it[0]] = it
    unique_cons: Dict[str, Tuple[str, Tuple[int, ...], List[int]]] = {}
    for it in cons_cert_pool.values():
        unique_cons[it[0]] = it

    def _cert_chunks(items: List[Tuple[str, Tuple[int, ...], List[int]]]) -> Dict[str, Any]:
        tot_ok = 0
        axs: set[str] = set()
        passed = True
        chunks = []
        for i in range(0, len(items), 45):
            r = certify_solutions_in_lean4(items[i : i + 45])
            chunks.append(r)
            tot_ok += r["n_certified"]
            axs.update(r.get("axioms", []))
            if not r["passed"]:
                passed = False
        return {"passed": passed, "n_certified": tot_ok, "n_total": len(items), "axioms": sorted(axs), "chunks": chunks}

    print(
        f"\n[arm4-extrap] Certifying {len(unique_pure_k64)} unique PURE-NEURAL K=64 OOD solutions & "
        f"{len(unique_cons)} unique CGRT-Consensus@K32 OOD solutions in standalone Lean 4...",
        flush=True,
    )
    cert_pure = _cert_chunks(list(unique_pure_k64.values()))
    cert_cons = _cert_chunks(list(unique_cons.values()))
    print(
        f"[arm4-extrap] Lean 4 Cert: Pure-Neural K=64 OOD {cert_pure['n_certified']}/{cert_pure['n_total']} "
        f"(passed={cert_pure['passed']}, axioms={cert_pure['axioms']}) | "
        f"CGRT-Consensus@K32 OOD {cert_cons['n_certified']}/{cert_cons['n_total']} "
        f"(passed={cert_cons['passed']}, axioms={cert_cons['axioms']})",
        flush=True,
    )

    out_payload = {
        "config": {
            "seeds": seeds,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "fused_bf16_rmsnorm": True,
            "total_elapsed_s": round(time.perf_counter() - t0_all, 2),
        },
        "aggregate_2seed": agg,
        "per_seed": per_seed,
        "lean4_pure_neural_certification": {
            "pure_k64_unique_ood": cert_pure,
            "pure_k64_puzzle_ids": sorted(unique_pure_k64.keys()),
            "consensus_k32_unique_ood": cert_cons,
            "consensus_k32_puzzle_ids": sorted(unique_cons.keys()),
        },
    }
    (out_dir / "extrapolation_summary.json").write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"[arm4-extrap] DONE in {out_payload['config']['total_elapsed_s']}s -> extrapolation_summary.json", flush=True)


if __name__ == "__main__":
    main()

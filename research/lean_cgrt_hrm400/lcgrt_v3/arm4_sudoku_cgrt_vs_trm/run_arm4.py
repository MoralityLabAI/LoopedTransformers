"""Arm 4: Lean-4-Grounded CGRT vs Param-Matched Authentic TRM on Hard/Extreme 9x9 Sudoku.

Runs a fair, tightly parameter-matched (~940k params, <1.1% spread across raw-input models)
2-seed showdown (`seeds = [17, 29]`) comparing:
  1. `TRM-MLP`       (936,178 params): Authentic Jolicoeur-Martineau (2025) MLP-Mixer `(y, z)`
                     dual-latent recursion, T=4 deep supervision, n_latent=4, ACT halt, EMA.
  2. `TRM-Attn`      (936,202 params): Authentic 2-layer Transformer TRM, same `(y, z)` recursion.
  3. `LCGRT-Raw`     (945,635 params): Strict apples-to-apples raw 81-cell grid input ONLY!
                     Uses Lean-4-derived 4-edge-type peer graph (`SELF, ROW, COL, BOX` from
                     `SudokuLean.noPeerConflict_iff_units`), 4-RMSNorm `SandwichBlock`,
                     identity-centered `ContractiveAdapter` (`||W_s||_2 <= 0.92`), `head_rank=24`
                     dark fiber, PCGrad early-vs-late projection, `UnboundedLyapunovLoss`,
                     `late_angular_coherence_loss`, and EMA.
  4. `LCGRT-LeanCGRT` (974,915 params): Full Lean-4-grounded CGRT adding exact 1-hop Lean
                     `¬ DigitBlocked` candidate domain features + `PerNodeOrthogonalCarry`
                     (`d_carry=32`, exact unitary `Q`) trained on on-policy refuted guesses +
                     `bot_head` trained on `conflict_unsat` dead ends.

Evaluates four strictly separated regimes on `val_id`, `val_ood_hard` (0% prop-solvable),
and `val_ood_extreme` (minimal-clue, 0% prop-solvable):
  - Regime 1: Pure Neural Single-Pass (NO search, NO solver) + Test-Time Recursion Scaling.
  - Regime 2: Multi-Trajectory Consensus (`M=8`, NO search): `PTRM` vs `SelfRefine` vs
              `CGRT-Consensus (+Radial Dial + Carry Contradiction Feedback)`.
  - Regime 3: Lean-4-Model-Grounded Backtracking Search (`max_expansions=16`):
              `Lean-Prop-Only` vs `MRV-Random` vs `TRM-MLP/Attn` vs `LCGRT-Raw` vs
              `LCGRT-LeanCGRT (+Carry +SoftQuarantine)` vs `Carry_Zeroed` ablation.
  - Regime 4: Mandatory Standalone Lean 4 `#print axioms` Kernel Certification of solved
              OOD grids via `SudokuLean/Sudoku.lean` (`checkSolution_sound rfl`, zero
              `sorryAx`, zero `native_decide`).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import math
import os
import random
import statistics
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lcgrt_v3.gleaned_kit import (
    OUTCOME_ERR,
    OUTCOME_OK,
    SoftQuarantineFrontier,
    UnboundedLyapunovLoss,
    backward_with_depth_conflict_projection,
    late_angular_coherence_loss,
)
from .models import LCGRTSudokuReasoner, TRMAttnReasoner, TRMMLPReasoner
from .sudoku_engine import (
    PEER_ADJ_NP,
    PEERS,
    SudokuPuzzle,
    certify_solutions_in_lean4,
    compute_domain_masks_batch_np,
    count_violations,
    generate_sudoku_benchmark,
    is_valid_solution,
    lean_propagate,
)

# Node events for `PerNodeOrthogonalCarry`
EVT_CLUE = 0
EVT_OPEN = 1
EVT_PEER_OF_ERR = 2
EVT_TRIED_ERR = 3


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Fast Vectorized GPU Exact Sudoku Symmetry Group Augmentation (`D_4 x S_3^8 x S_9`)
# ---------------------------------------------------------------------------

def _build_band_row_perms() -> torch.Tensor:
    """Enumerate all `3! * (3!)^3 = 1,296` exact Sudoku band/row (or stack/col) permutations."""
    p3 = list(itertools.permutations([0, 1, 2]))
    perms: List[List[int]] = []
    for bp in p3:
        for r0 in p3:
            for r1 in p3:
                for r2 in p3:
                    rs = (r0, r1, r2)
                    row = []
                    for bi, rp in zip(bp, rs):
                        for r in rp:
                            row.append(bi * 3 + r)
                    perms.append(row)
    return torch.tensor(perms, dtype=torch.long)  # [1296, 9]


class GPUSudokuSymmetryAugmentor:
    """Zero-overhead exact Sudoku symmetry transform + 1-hop Lean `¬ DigitBlocked` domain mask on GPU."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.line_perms = _build_band_row_perms().to(device)  # [1296, 9]
        self.peer_adj = torch.from_numpy(PEER_ADJ_NP.astype(np.float32)).to(device)  # [81, 81]

    @torch.no_grad()
    def augment(self, clues: torch.Tensor, sols: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply independent random exact Sudoku symmetries to `[B, 81]` clues & sols."""
        B = clues.shape[0]
        dev = clues.device
        r_idx = torch.randint(0, 1296, (B,), device=dev)
        c_idx = torch.randint(0, 1296, (B,), device=dev)
        r_perm = self.line_perms[r_idx]  # [B, 9]
        c_perm = self.line_perms[c_idx]  # [B, 9]

        # Build flat [B, 81] index map: pos(r, c) = r_perm[r]*9 + c_perm[c]
        idx_no_tr = r_perm.unsqueeze(2) * 9 + c_perm.unsqueeze(1)   # [B, 9, 9]
        idx_tr = idx_no_tr.transpose(1, 2)                          # [B, 9, 9]
        tr_mask = (torch.rand(B, 1, 1, device=dev) < 0.5)
        flat_idx = torch.where(tr_mask, idx_tr, idx_no_tr).reshape(B, 81)

        c_perm_grid = torch.gather(clues, 1, flat_idx)
        s_perm_grid = torch.gather(sols, 1, flat_idx)

        # Random digit permutation S_9 (0 -> 0, 1..9 -> perm(1..9))
        d_perm = torch.argsort(torch.rand(B, 9, device=dev), dim=1) + 1  # [B, 9] in 1..9
        d_map = torch.cat([torch.zeros(B, 1, dtype=torch.long, device=dev), d_perm], dim=1)  # [B, 10]
        c_out = torch.gather(d_map, 1, c_perm_grid)
        s_out = torch.gather(d_map, 1, s_perm_grid)
        return c_out, s_out

    @torch.no_grad()
    def domain_mask(self, clues: torch.Tensor) -> torch.Tensor:
        """Exact Lean-4 `¬ DigitBlocked clues c d` mask `[B, 81, 9]` float32 directly on GPU."""
        # One-hot digits 1..9: [B, 81, 9]
        oh = F.one_hot(clues.long(), num_classes=10)[..., 1:].float()  # [B, 81, 9]
        # peer_has_d[b, i, d] = sum_j peer_adj[i, j] * oh[b, j, d]
        peer_has_d = torch.einsum("ij,bjd->bid", self.peer_adj, oh)
        legal = (peer_has_d < 0.5).float()
        filled = (clues > 0).unsqueeze(-1)
        return torch.where(filled, oh, legal)


# ---------------------------------------------------------------------------
# EMA Helper (Used identically for ALL 4 models so comparison is 100% fair!)
# ---------------------------------------------------------------------------

class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = decay
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


# ---------------------------------------------------------------------------
# Dataset Load / Cache
# ---------------------------------------------------------------------------

def load_or_build_dataset(
    cache_path: Path,
    *,
    n_train: int,
    n_val_id: int,
    n_val_ood_hard: int,
    n_val_ood_extreme: int,
    seed: int = 20261219,
) -> Dict[str, List[SudokuPuzzle]]:
    if cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        meta = raw.get("meta", {})
        if (
            meta.get("n_train") == n_train
            and meta.get("n_val_id") == n_val_id
            and meta.get("n_val_ood_hard") == n_val_ood_hard
            and meta.get("n_val_ood_extreme") == n_val_ood_extreme
            and meta.get("seed") == seed
        ):
            splits: Dict[str, List[SudokuPuzzle]] = {}
            for sp, rows in raw["splits"].items():
                splits[sp] = [
                    SudokuPuzzle(
                        puzzle_id=r["puzzle_id"],
                        split=r["split"],
                        clues=tuple(r["clues"]),
                        solution=tuple(r["solution"]),
                        n_clues=r["n_clues"],
                        prop_solvable=r["prop_solvable"],
                        prop_remaining=r["prop_remaining"],
                        branch_nodes=r["branch_nodes"],
                        backtracks=r["backtracks"],
                    )
                    for r in rows
                ]
            return splits

    t0 = time.perf_counter()
    splits = generate_sudoku_benchmark(
        n_train=n_train,
        n_val_id=n_val_id,
        n_val_ood_hard=n_val_ood_hard,
        n_val_ood_extreme=n_val_ood_extreme,
        seed=seed,
    )
    elapsed = round(time.perf_counter() - t0, 2)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "n_train": n_train,
            "n_val_id": n_val_id,
            "n_val_ood_hard": n_val_ood_hard,
            "n_val_ood_extreme": n_val_ood_extreme,
            "seed": seed,
            "gen_elapsed_s": elapsed,
        },
        "splits": {sp: [asdict(p) for p in plist] for sp, plist in splits.items()},
    }
    cache_path.write_text(json.dumps(payload), encoding="utf-8")
    print(f"[arm4] Generated & cached Sudoku benchmark in {elapsed}s", flush=True)
    return splits


def dataset_stats(splits: Dict[str, List[SudokuPuzzle]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for sp, plist in splits.items():
        out[sp] = {
            "n": len(plist),
            "mean_clues": round(statistics.mean(p.n_clues for p in plist), 2),
            "min_clues": min(p.n_clues for p in plist),
            "prop_solvable_pct": round(100.0 * sum(1 for p in plist if p.prop_solvable) / max(1, len(plist)), 2),
            "mean_prop_remaining": round(statistics.mean(p.prop_remaining for p in plist), 2),
            "mean_branch_nodes": round(statistics.mean(p.branch_nodes for p in plist), 2),
            "mean_backtracks": round(statistics.mean(p.backtracks for p in plist), 2),
        }
    return out


# ---------------------------------------------------------------------------
# Shared Weighted Cell CE Loss (Identical across all 4 models!)
# ---------------------------------------------------------------------------

def sudoku_weighted_ce(
    logits: torch.Tensor,   # [B, 81, 9]
    sols: torch.Tensor,     # [B, 81] in 1..9
    clues: torch.Tensor,    # [B, 81] in 0..9
    *,
    clue_weight: float = 0.25,
) -> torch.Tensor:
    tgt = sols.long() - 1  # [B, 81] in 0..8
    ce = F.cross_entropy(logits.reshape(-1, 9), tgt.reshape(-1), reduction="none").view_as(clues)
    w = torch.where(clues == 0, torch.ones_like(ce), torch.full_like(ce, clue_weight))
    return (ce * w).sum() / w.sum().clamp_min(1.0)


# ---------------------------------------------------------------------------
# Training Loops: Authentic TRM & Lean-4-Grounded LCGRT
# ---------------------------------------------------------------------------

def train_trm(
    model: nn.Module,
    train_clues: torch.Tensor,
    train_sols: torch.Tensor,
    aug: GPUSudokuSymmetryAugmentor,
    *,
    steps: int,
    batch_size: int,
    lr: float,
    T_cycles: int,
    seed: int,
    device: torch.device,
    use_bf16: bool,
    tag: str,
) -> Tuple[nn.Module, Dict[str, Any]]:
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
    cycle_weights = [0.15, 0.25, 0.30, 0.30] if T_cycles == 4 else [1.0 / T_cycles] * T_cycles
    last_loss = 0.0

    model.train()
    for step in range(1, steps + 1):
        idx = torch.randint(0, N_tr, (batch_size,), device=device)
        cb, sb = aug.augment(train_clues[idx], train_sols[idx])

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(cb, T_cycles=T_cycles, detach_between_cycles=True, return_all_cycles=True)
            loss = torch.zeros((), device=device, dtype=torch.float32)
            for w_c, lg, hl in zip(cycle_weights, out["cycle_logits"], out["cycle_halts"]):
                ce_c = sudoku_weighted_ce(lg, sb, cb)
                exact_ok = ((lg.detach().argmax(dim=-1) + 1) == sb).all(dim=-1).float()
                halt_c = F.binary_cross_entropy_with_logits(hl.float(), exact_ok)
                loss = loss + w_c * (ce_c + 0.10 * halt_c)

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        ema.update(model)
        last_loss = float(loss.item())

        if step % max(1, steps // 5) == 0 or step == steps:
            with torch.no_grad():
                pred = out["digit_logits"].argmax(dim=-1) + 1
                emp = (cb == 0)
                cacc = float(((pred == sb) & emp).float().sum().item() / emp.float().sum().clamp_min(1.0).item())
                exact = float((pred == sb).all(dim=-1).float().mean().item())
            print(
                f"  [{tag} s{seed}] step {step:4d}/{steps} | loss={last_loss:.4f} | "
                f"tr_cell={cacc*100:.1f}% | tr_exact={exact*100:.1f}% | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    return ema.ema, {
        "train_seconds": round(time.perf_counter() - t0, 2),
        "final_loss": round(last_loss, 4),
        "steps": steps,
    }


def train_lcgrt(
    model: LCGRTSudokuReasoner,
    train_clues: torch.Tensor,
    train_sols: torch.Tensor,
    aug: GPUSudokuSymmetryAugmentor,
    *,
    steps: int,
    batch_size: int,
    lr: float,
    K_train: int,
    seed: int,
    device: torch.device,
    use_bf16: bool,
    tag: str,
) -> Tuple[LCGRTSudokuReasoner, Dict[str, Any]]:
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
    lyap_fn = UnboundedLyapunovLoss(desc_margin=0.05, asc_margin=0.25)

    d_early = max(4, K_train // 3)
    d_mid = max(d_early + 2, (2 * K_train) // 3)
    collect_depths = (d_early, d_mid, K_train)
    late_from = max(d_mid + 1, K_train - 3)
    core_params = model.shared_core_params()

    N_tr = train_clues.shape[0]
    t0 = time.perf_counter()
    last_loss = 0.0
    pcgrad_conflicts = 0
    pcgrad_steps = 0

    model.train()
    for step in range(1, steps + 1):
        idx = torch.randint(0, N_tr, (batch_size,), device=device)
        cb, sb = aug.augment(train_clues[idx], train_sols[idx])
        dom = aug.domain_mask(cb) if model.use_lean_domain else None

        opt.zero_grad(set_to_none=True)

        # ---- Main Pass: Multi-depth supervision + PCGrad + Lyapunov + Angular Coherence ----
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(
                cb,
                domain_mask=dom,
                K=K_train,
                collect_depths=collect_depths,
                collect_late_from=late_from,
            )
            do = out["depth_outputs"]
            l_early = 0.25 * sudoku_weighted_ce(do[d_early]["digit_logits"], sb, cb)
            l_mid = 0.30 * sudoku_weighted_ce(do[d_mid]["digit_logits"], sb, cb)
            l_late_ce = 0.70 * sudoku_weighted_ce(do[K_train]["digit_logits"], sb, cb)

            # Unbounded Lyapunov error-energy target (normalized remaining empty-cell errors)
            emp = (cb == 0)
            emp_cnt = emp.float().sum(dim=-1).clamp_min(1.0)
            err_e = (((do[d_early]["digit_logits"].detach().argmax(-1) + 1) != sb) & emp).float().sum(-1) / emp_cnt * 10.0
            err_m = (((do[d_mid]["digit_logits"].detach().argmax(-1) + 1) != sb) & emp).float().sum(-1) / emp_cnt * 10.0
            err_l = (((do[K_train]["digit_logits"].detach().argmax(-1) + 1) != sb) & emp).float().sum(-1) / emp_cnt * 10.0
            pos_em = (err_m < err_e - 0.05).float()
            pos_ml = (err_l < err_m - 0.05).float()
            l_lyap = 0.10 * (
                lyap_fn(do[d_early]["v_pred"].float(), err_e, v_next_pos=do[d_mid]["v_pred"].float(), has_pos_edge=pos_em)
                + lyap_fn(do[d_mid]["v_pred"].float(), err_m, v_next_pos=do[K_train]["v_pred"].float(), has_pos_edge=pos_ml)
                + F.smooth_l1_loss(do[K_train]["v_pred"].float(), err_l)
            )
            l_coh = 0.04 * late_angular_coherence_loss(out["late_states"], coh_floor=0.50)
            l_bot_ok = 0.05 * F.binary_cross_entropy_with_logits(
                do[K_train]["bot_logit"].float(), torch.zeros(batch_size, device=device)
            )
            l_late_total = l_mid + l_late_ce + l_lyap + l_coh + l_bot_ok

        # PCGrad depth-conflict projection between early (K=d_early) and late (K=K_train) windows
        cos_g = backward_with_depth_conflict_projection(l_early, l_late_total, core_params, project=True)
        pcgrad_steps += 1
        if cos_g < 0.0:
            pcgrad_conflicts += 1

        # ---- Auxiliary Lean Contradiction & Carry Self-Correction Pass (`LCGRT-LeanCGRT`) ----
        aux_loss_val = 0.0
        if model.use_carry and (step % 2 == 0 or step == steps):
            half = max(8, batch_size // 2)
            cb_h = cb[:half]
            sb_h = sb[:half]
            dom_h = dom[:half] if dom is not None else None
            s0_h = out["loop_state"][:half].detach()
            lg0_h = do[K_train]["digit_logits"][:half].detach()

            # 1) On-policy refuted-branch cell selection: pick an empty cell where a wrong legal digit
            #    has high model probability (the exact mistake the model would branch on first!)
            with torch.no_grad():
                probs0 = F.softmax(lg0_h.float(), dim=-1)  # [H, 81, 9]
                true_oh = F.one_hot(sb_h.long() - 1, num_classes=9).bool()
                wrong_mask = (~true_oh) & ((dom_h > 0.5) if dom_h is not None else torch.ones_like(true_oh))
                wrong_probs = probs0.masked_fill(~wrong_mask, -1.0)
                top_wrong_val, top_wrong_dig = wrong_probs.max(dim=-1)  # [H, 81]
                # Only empty cells can be branched on
                top_wrong_val = top_wrong_val.masked_fill(cb_h != 0, -1.0)
                err_cell = top_wrong_val.argmax(dim=-1)                 # [H]
                err_dig = top_wrong_dig.gather(1, err_cell.unsqueeze(1)).squeeze(1)  # [H] in 0..8
                has_valid_err = top_wrong_val.gather(1, err_cell.unsqueeze(1)).squeeze(1) > -0.5

                # Build per-node carry events: EVT_CLUE=0, EVT_OPEN=1, EVT_PEER_OF_ERR=2, EVT_TRIED_ERR=3
                node_evt = torch.where(
                    cb_h == 0,
                    torch.full_like(cb_h, EVT_OPEN),
                    torch.full_like(cb_h, EVT_CLUE),
                )
                peer_of_err = aug.peer_adj[err_cell] > 0.5  # [H, 81]
                node_evt = torch.where(peer_of_err & (cb_h == 0), torch.full_like(node_evt, EVT_PEER_OF_ERR), node_evt)
                ar = torch.arange(half, device=device)
                node_evt[ar, err_cell] = EVT_TRIED_ERR
                outcome = torch.full((half,), OUTCOME_ERR, dtype=torch.long, device=device)

                # Build conflict-corrupted grid (`conflict_unsat`) for `bot_head` dead-end detection
                bad_cb = cb_h.clone()
                # Inject a direct peer conflict digit (from a peer clue) or a wrong legal digit
                # Pick a clue digit present among peers of err_cell -> guaranteed `conflict_unsat`!
                peer_blocked = (dom_h[ar, err_cell] < 0.5) if dom_h is not None else torch.ones(half, 9, dtype=torch.bool, device=device)
                conflict_dig = peer_blocked.float().argmax(dim=-1) + 1  # 1..9 guaranteed peer conflict when any blocked
                bad_cb[ar, err_cell] = conflict_dig
                bad_dom = aug.domain_mask(bad_cb) if model.use_lean_domain else None

            # Update PerNodeOrthogonalCarry in FP32 (exact unitary Q via matrix_exp)
            with torch.amp.autocast(device_type=device.type, enabled=False):
                m0 = model.init_carry(half, device=device, dtype=torch.float32)
                m1 = model.update_carry(m0, s0_h.float(), outcome, node_evt, gamma_cap=0.35)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                # Re-run with carry_state=m1 (K=8 for speed): must solve board AND suppress refuted err_dig!
                out_c = model(cb_h, domain_mask=dom_h, carry_state=m1, K=max(8, K_train // 2))
                lg_c = out_c["digit_logits"]
                l_carry_ce = sudoku_weighted_ce(lg_c, sb_h, cb_h)
                # Explicit margin pushing true digit above refuted digit on `err_cell`
                true_dig = sb_h[ar, err_cell] - 1
                z_true = lg_c[ar, err_cell, true_dig].float()
                z_wrong = lg_c[ar, err_cell, err_dig].float()
                l_margin = (F.softplus(2.0 - (z_true - z_wrong)) * has_valid_err.float()).mean()

                # Dead-end detection (`bot_head` target = 1.0 on `conflict_unsat` boards)
                out_bad = model(bad_cb, domain_mask=bad_dom, K=max(6, K_train // 3))
                l_bot_bad = F.binary_cross_entropy_with_logits(
                    out_bad["bot_logit"].float(), torch.ones(half, device=device)
                )
                l_aux = 0.25 * l_carry_ce + 0.30 * l_margin + 0.15 * l_bot_bad

            l_aux.backward()
            aux_loss_val = float(l_aux.item())

        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 4 == 0 or step == steps:
            model.adapter.enforce_ws_cap(max_sigma=0.92)
        sched.step()
        ema.update(model)
        last_loss = float(l_early.item() + l_late_total.item() + aux_loss_val)

        if step % max(1, steps // 5) == 0 or step == steps:
            with torch.no_grad():
                pred = do[K_train]["digit_logits"].argmax(dim=-1) + 1
                cacc = float(((pred == sb) & emp).float().sum().item() / emp.float().sum().clamp_min(1.0).item())
                exact = float((pred == sb).all(dim=-1).float().mean().item())
            print(
                f"  [{tag} s{seed}] step {step:4d}/{steps} | loss={last_loss:.4f} | "
                f"tr_cell={cacc*100:.1f}% | tr_exact={exact*100:.1f}% | "
                f"pcgrad_proj={pcgrad_conflicts}/{pcgrad_steps} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    return ema.ema, {
        "train_seconds": round(time.perf_counter() - t0, 2),
        "final_loss": round(last_loss, 4),
        "steps": steps,
        "pcgrad_conflict_frac": round(pcgrad_conflicts / max(1, pcgrad_steps), 4),
    }


# ---------------------------------------------------------------------------
# Eval Regime 1: Pure Neural Single-Pass + Depth Scaling
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_pure_neural(
    model: nn.Module,
    puzzles: List[SudokuPuzzle],
    aug: GPUSudokuSymmetryAugmentor,
    *,
    is_lcgrt: bool,
    depth_val: int,
    device: torch.device,
    use_bf16: bool,
    radial_scale: float = 1.0,
) -> Tuple[Dict[str, Any], List[Tuple[str, Tuple[int, ...], List[int]]]]:
    model.eval()
    clues_t = torch.tensor([p.clues for p in puzzles], dtype=torch.long, device=device)
    sols_t = torch.tensor([p.solution for p in puzzles], dtype=torch.long, device=device)
    dom_t = aug.domain_mask(clues_t) if (is_lcgrt and getattr(model, "use_lean_domain", False)) else None

    preds_all: List[torch.Tensor] = []
    norms_trace: List[List[float]] = []
    bs = 64
    for i in range(0, len(puzzles), bs):
        cb = clues_t[i : i + bs]
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            if is_lcgrt:
                db = dom_t[i : i + bs] if dom_t is not None else None
                out = model(cb, domain_mask=db, K=depth_val, radial_scale=radial_scale, return_trace=True)
            else:
                out = model(cb, T_cycles=depth_val, return_trace=True)
        preds_all.append((out["digit_logits"].argmax(dim=-1) + 1).cpu())
        norms_trace.append(out["state_norms"])

    preds = torch.cat(preds_all, dim=0).numpy()
    clues_np = clues_t.cpu().numpy()
    sols_np = sols_t.cpu().numpy()

    solved_items: List[Tuple[str, Tuple[int, ...], List[int]]] = []
    n_solved = 0
    total_viol = 0
    emp_correct = 0
    emp_total = 0

    for idx, p in enumerate(puzzles):
        pr = preds[idx].tolist()
        v = count_violations(p.clues, pr)
        total_viol += v
        if v == 0:
            n_solved += 1
            solved_items.append((p.puzzle_id, p.clues, pr))
        emp_mask = clues_np[idx] == 0
        emp_correct += int(((preds[idx] == sols_np[idx]) & emp_mask).sum())
        emp_total += int(emp_mask.sum())

    mean_norm_final = float(statistics.mean(t[-1] for t in norms_trace)) if norms_trace else 0.0
    max_norm = float(max(max(t) for t in norms_trace)) if norms_trace else 0.0
    return {
        "n": len(puzzles),
        "solve_rate_pct": round(100.0 * n_solved / max(1, len(puzzles)), 2),
        "n_solved": n_solved,
        "empty_cell_acc_pct": round(100.0 * emp_correct / max(1, emp_total), 2),
        "mean_violations": round(total_viol / max(1, len(puzzles)), 2),
        "final_state_norm": round(mean_norm_final, 3),
        "max_state_norm": round(max_norm, 3),
    }, solved_items


# ---------------------------------------------------------------------------
# Eval Regime 2: Multi-Trajectory Consensus (`M=8`, NO Backtracking Search!)
# ---------------------------------------------------------------------------

def _anchor_confident_cells(
    clues: Sequence[int],
    probs: np.ndarray,  # [81, 9]
    n_commit: int,
) -> List[int]:
    """Commit up to `n_commit` highest-confidence empty cells without creating any direct peer conflict."""
    board = [int(x) for x in clues]
    cands: List[Tuple[float, int, int]] = []
    for i in range(81):
        if board[i] == 0:
            d = int(np.argmax(probs[i])) + 1
            cands.append((float(probs[i, d - 1]), i, d))
    cands.sort(reverse=True)
    committed = 0
    for _, cell, d in cands:
        if committed >= n_commit:
            break
        if any(board[p] == d for p in PEERS[cell]):
            continue
        board[cell] = d
        committed += 1
    return board


@torch.no_grad()
def eval_multi_trajectory_consensus(
    model: nn.Module,
    puzzles: List[SudokuPuzzle],
    aug: GPUSudokuSymmetryAugmentor,
    *,
    mode: str,   # "trm_ptrm" | "trm_selfrefine" | "cgrt_raw" | "cgrt_carry"
    device: torch.device,
    use_bf16: bool,
    M: int = 8,
) -> Tuple[Dict[str, Any], List[Tuple[str, Tuple[int, ...], List[int]]]]:
    """Evaluate strictly search-free `M=8` test-time trajectories, scored ONLY by formal `count_violations`."""
    model.eval()
    is_lcgrt = mode.startswith("cgrt")
    use_dom = is_lcgrt and getattr(model, "use_lean_domain", False)
    use_carry = (mode == "cgrt_carry") and getattr(model, "use_carry", False)

    n_solved = 0
    total_viol = 0
    solved_items: List[Tuple[str, Tuple[int, ...], List[int]]] = []

    bs = 64
    for start in range(0, len(puzzles), bs):
        batch_p = puzzles[start : start + bs]
        B = len(batch_p)
        base_clues = torch.tensor([p.clues for p in batch_p], dtype=torch.long, device=device)

        best_viol = [9999] * B
        best_pred: List[List[int]] = [[0] * 81 for _ in range(B)]
        best_probs: List[np.ndarray] = [np.full((81, 9), 1.0 / 9.0, dtype=np.float32) for _ in range(B)]
        carry_st = model.init_carry(B, device=device, dtype=torch.float32) if use_carry else None

        # Pre-generate trajectory schedules of exact length M=8
        if mode == "trm_ptrm":
            noise_sched = [0.0, 0.04, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30][:M]
            T_sched = [4, 6, 6, 8, 8, 10, 10, 12][:M]
        elif mode == "trm_selfrefine":
            # Give TRM the EXACT same iterative confidence-anchor schedule as CGRT!
            anchor_sched = [0, 0, 0, 0, 8, 16, 28, 40][:M]
            T_sched = [4, 6, 8, 12, 6, 6, 6, 6][:M]
        else:
            # CGRT-Consensus: 4 radial-dial depths + 4 confidence-anchor/carry self-correction passes
            rad_sched = [1.0, 0.94, 1.08, 1.18, 1.0, 1.05, 1.0, 1.08][:M]
            K_sched = [16, 20, 24, 24, 16, 16, 16, 20][:M]
            anchor_sched = [0, 0, 0, 0, 8, 16, 28, 40][:M]

        for m in range(M):
            if mode == "trm_ptrm":
                cur_clues = base_clues
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    out = model(cur_clues, T_cycles=T_sched[m], ptrm_noise_std=noise_sched[m])
            elif mode == "trm_selfrefine":
                if anchor_sched[m] == 0:
                    cur_clues = base_clues
                else:
                    anchored = [
                        _anchor_confident_cells(batch_p[b].clues, best_probs[b], anchor_sched[m])
                        for b in range(B)
                    ]
                    cur_clues = torch.tensor(anchored, dtype=torch.long, device=device)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    out = model(cur_clues, T_cycles=T_sched[m])
            else:
                if anchor_sched[m] == 0:
                    cur_clues = base_clues
                else:
                    anchored = [
                        _anchor_confident_cells(batch_p[b].clues, best_probs[b], anchor_sched[m])
                        for b in range(B)
                    ]
                    cur_clues = torch.tensor(anchored, dtype=torch.long, device=device)
                dom = aug.domain_mask(cur_clues) if use_dom else None
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    out = model(
                        cur_clues,
                        domain_mask=dom,
                        carry_state=carry_st,
                        K=K_sched[m],
                        radial_scale=rad_sched[m],
                    )

            probs_np = F.softmax(out["digit_logits"].float(), dim=-1).cpu().numpy()
            preds_np = probs_np.argmax(axis=-1) + 1

            # Score formal violations & build carry feedback for conflicting cells
            node_evts = torch.full((B, 81), EVT_OPEN, dtype=torch.long, device=device)
            outcomes = torch.full((B,), OUTCOME_OK, dtype=torch.long, device=device)
            for b in range(B):
                pr = preds_np[b].tolist()
                v = count_violations(batch_p[b].clues, pr)
                if v < best_viol[b]:
                    best_viol[b] = v
                    best_pred[b] = pr
                    best_probs[b] = probs_np[b]
                if use_carry and v > 0:
                    outcomes[b] = OUTCOME_ERR
                    cl = batch_p[b].clues
                    for i in range(81):
                        if cl[i] != 0:
                            node_evts[b, i] = EVT_CLUE
                        elif any(pr[p] == pr[i] for p in PEERS[i]):
                            node_evts[b, i] = EVT_TRIED_ERR

            if use_carry and carry_st is not None:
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


# ---------------------------------------------------------------------------
# Eval Regime 3: Lean-4-Model-Grounded Guided Backtracking Search
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_lean_guided_search(
    model: Optional[nn.Module],
    puzzles: List[SudokuPuzzle],
    aug: GPUSudokuSymmetryAugmentor,
    *,
    kind: str,  # "prop_only" | "mrv_random" | "trm" | "lcgrt_raw" | "lcgrt_carry" | "lcgrt_carry_zeroed"
    max_expansions: int = 16,
    check_direct_snap: bool = True,
    device: torch.device,
    use_bf16: bool,
    seed: int = 17,
) -> Tuple[Dict[str, Any], List[Tuple[str, Tuple[int, ...], List[int]]]]:
    """Lean-4-grounded backtracking search (`lean_propagate` + neural branch ordering / carry / quarantine)."""
    if model is not None:
        model.eval()
    rng = random.Random(seed + 999)
    is_lcgrt = kind.startswith("lcgrt")
    use_dom = is_lcgrt and (model is not None) and getattr(model, "use_lean_domain", False)
    use_carry = (kind == "lcgrt_carry") and (model is not None) and getattr(model, "use_carry", False)
    use_quarantine = kind in ("lcgrt_carry", "lcgrt_carry_zeroed")

    n_solved = 0
    n_zero_bt = 0
    n_snap_solved = 0
    total_exp = 0
    total_bt = 0
    total_fwd = 0
    solved_items: List[Tuple[str, Tuple[int, ...], List[int]]] = []

    for p in puzzles:
        g0, dom0, unsat0, _ = lean_propagate(p.clues)
        if unsat0:
            continue
        if all(x != 0 for x in g0):
            if is_valid_solution(p.clues, g0):
                n_solved += 1
                n_zero_bt += 1
                solved_items.append((p.puzzle_id, p.clues, g0))
            continue
        if kind == "prop_only":
            continue

        expansions = 0
        backtracks = 0
        fwd_calls = 0
        found_sol: Optional[List[int]] = None
        solved_by_snap = False

        init_carry = model.init_carry(1, device=device, dtype=torch.float32) if use_carry else None

        if use_quarantine:
            frontier = SoftQuarantineFrontier(bot_prune_thresh=0.72, allow_rescue=True)
            frontier.push(0.0, (g0, dom0, init_carry, 0), bot_prob=0.0, depth=0)
        else:
            stack: List[Tuple[List[int], List[int], Optional[torch.Tensor], int]] = [(g0, dom0, init_carry, 0)]

        while expansions < max_expansions:
            if use_quarantine:
                popped = frontier.pop_batch(1)
                if not popped:
                    break
                cur_g, cur_dom, cur_carry, depth = popped[0]
            else:
                if not stack:
                    break
                cur_g, cur_dom, cur_carry, depth = stack.pop()

            # Pick MRV cell (`|dom| >= 2`)
            best_c = -1
            best_cnt = 10
            for i in range(81):
                if cur_g[i] == 0:
                    cnt = cur_dom[i].bit_count()
                    if cnt < best_cnt:
                        best_cnt = cnt
                        best_c = i
                        if cnt == 2:
                            break
            if best_c == -1:
                if is_valid_solution(p.clues, cur_g):
                    found_sol = cur_g
                    break
                backtracks += 1
                continue

            expansions += 1
            legal_digits = [d_idx + 1 for d_idx in range(9) if cur_dom[best_c] & (1 << d_idx)]

            if kind == "mrv_random" or model is None:
                rng.shuffle(legal_digits)
                ordered_digits = legal_digits
                s_node = None
                bot_p = 0.0
                probs_cell = [1.0 / len(legal_digits)] * len(legal_digits)
            else:
                fwd_calls += 1
                cb = torch.tensor([cur_g], dtype=torch.long, device=device)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    if is_lcgrt:
                        dom_t = aug.domain_mask(cb) if use_dom else None
                        out = model(cb, domain_mask=dom_t, carry_state=cur_carry, K=16)
                        s_node = out["loop_state"].detach()
                        bot_p = float(torch.sigmoid(out["bot_logit"].float()).item())
                    else:
                        out = model(cb, T_cycles=4)
                        s_node = None
                        bot_p = 0.0

                logits_np = out["digit_logits"][0].float().cpu().numpy()  # [81, 9]
                # Optional 0-extra-FLOP direct neural snap check!
                if check_direct_snap:
                    # Mask illegal digits on empty cells by Lean 4 `cur_dom` before argmax
                    snap = list(cur_g)
                    for i in range(81):
                        if snap[i] == 0:
                            m_i = cur_dom[i]
                            best_d = max((d for d in range(9) if m_i & (1 << d)), key=lambda d: logits_np[i, d]) + 1
                            snap[i] = best_d
                    if is_valid_solution(p.clues, snap):
                        found_sol = snap
                        solved_by_snap = True
                        break

                # Order candidate digits descending by neural probability at `best_c`
                p_vec = np.exp(logits_np[best_c] - logits_np[best_c].max())
                p_vec = p_vec / max(1e-8, float(p_vec.sum()))
                scored = sorted(((float(p_vec[d - 1]), d) for d in legal_digits), reverse=True)
                ordered_digits = [d for _, d in scored]
                probs_cell = [sc for sc, _ in scored]

            # Propagate candidate children using exact Lean 4 theorems (`nakedSingle_sound`, `hiddenSingle_sound`, `conflict_unsat`)
            children_valid: List[Tuple[float, List[int], List[int], Optional[torch.Tensor], int]] = []
            carry_running = cur_carry
            for rank_idx, (d_val, d_prob) in enumerate(zip(ordered_digits, probs_cell)):
                nxt_board = list(cur_g)
                nxt_board[best_c] = d_val
                ng, ndom, nunsat, _ = lean_propagate(nxt_board)
                if nunsat:
                    backtracks += 1
                    # Immediately record refuted cell into `PerNodeOrthogonalCarry` so siblings benefit!
                    if use_carry and carry_running is not None and s_node is not None:
                        nevt = torch.tensor(
                            [[EVT_CLUE if cur_g[i] != 0 else EVT_OPEN for i in range(81)]],
                            dtype=torch.long,
                            device=device,
                        )
                        for peer_i in PEERS[best_c]:
                            if cur_g[peer_i] == 0:
                                nevt[0, peer_i] = EVT_PEER_OF_ERR
                        nevt[0, best_c] = EVT_TRIED_ERR
                        out_id = torch.tensor([OUTCOME_ERR], dtype=torch.long, device=device)
                        with torch.amp.autocast(device_type=device.type, enabled=False):
                            carry_running = model.update_carry(carry_running, s_node.float(), out_id, nevt, gamma_cap=0.35)
                    continue

                if all(x != 0 for x in ng):
                    if is_valid_solution(p.clues, ng):
                        found_sol = ng
                        break
                    backtracks += 1
                    continue

                # Compute priority (lower is better for best-first quarantine frontier):
                # favor deeper progress (fewer remaining empty cells) + high neural confidence
                rem_empty = sum(1 for x in ng if x == 0)
                prio = float(rem_empty) - 4.0 * math.log(max(1e-4, d_prob)) + 2.0 * rank_idx
                # Update carry for valid surviving branch
                child_carry = carry_running
                if use_carry and child_carry is not None and s_node is not None and rank_idx == 0:
                    nevt = torch.tensor(
                        [[EVT_CLUE if cur_g[i] != 0 else EVT_OPEN for i in range(81)]],
                        dtype=torch.long,
                        device=device,
                    )
                    nevt[0, best_c] = EVT_OPEN
                    out_id = torch.tensor([OUTCOME_OK], dtype=torch.long, device=device)
                    with torch.amp.autocast(device_type=device.type, enabled=False):
                        child_carry = model.update_carry(child_carry, s_node.float(), out_id, nevt, gamma_cap=0.25)

                children_valid.append((prio, ng, ndom, child_carry, depth + 1))

            if found_sol is not None:
                break

            if use_quarantine:
                for prio, ng, ndom, ch_c, ch_d in children_valid:
                    # Slight bot_prob penalty on lower-ranked branches when `bot_head` warns of dead-end
                    frontier.push(prio, (ng, ndom, ch_c, ch_d), bot_prob=bot_p, depth=ch_d)
            else:
                # Push in reverse so highest-probability branch pops first (DFS)
                for _, ng, ndom, ch_c, ch_d in reversed(children_valid):
                    stack.append((ng, ndom, ch_c, ch_d))

        total_exp += expansions
        total_bt += backtracks
        total_fwd += fwd_calls
        if found_sol is not None:
            n_solved += 1
            if backtracks == 0:
                n_zero_bt += 1
            if solved_by_snap:
                n_snap_solved += 1
            solved_items.append((p.puzzle_id, p.clues, found_sol))

    n = max(1, len(puzzles))
    return {
        "n": len(puzzles),
        "max_expansions": max_expansions,
        "check_direct_snap": check_direct_snap,
        "solve_rate_pct": round(100.0 * n_solved / n, 2),
        "n_solved": n_solved,
        "zero_backtrack_solve_pct": round(100.0 * n_zero_bt / n, 2),
        "direct_snap_solve_pct": round(100.0 * n_snap_solved / n, 2),
        "mean_expansions": round(total_exp / n, 2),
        "mean_backtracks": round(total_bt / n, 2),
        "mean_fwd_calls": round(total_fwd / n, 2),
    }, solved_items


# ---------------------------------------------------------------------------
# Eval Regime 4: LSA Dark-Fiber & Spectral Audit
# ---------------------------------------------------------------------------

@torch.no_grad()
def audit_lcgrt_geometry(
    model: LCGRTSudokuReasoner,
    sample_puzzles: List[SudokuPuzzle],
    aug: GPUSudokuSymmetryAugmentor,
    device: torch.device,
) -> Dict[str, Any]:
    model.eval()
    cb = torch.tensor([p.clues for p in sample_puzzles[:16]], dtype=torch.long, device=device)
    dom = aug.domain_mask(cb) if model.use_lean_domain else None

    # Exact dark-fiber basis ker(P_head) (`D - head_rank` dimensions) via full SVD of W_eff
    w_eff = model.eff_head_weight().to(device=device, dtype=torch.float32)  # [r, D]
    _, svals, vh = torch.linalg.svd(w_eff, full_matrices=True)
    rank = int((svals > 1e-6).sum().item())
    V_dark = vh[rank:].T.contiguous()  # [D, D_dark]
    d_dark = V_dark.shape[1]
    g = torch.Generator(device=device).manual_seed(42)
    q_rand, _ = torch.linalg.qr(torch.randn(d_dark, d_dark, generator=g, device=device))
    R_dark = V_dark @ (q_rand - torch.eye(d_dark, device=device)) @ V_dark.T  # acts ONLY on ker(P_head)

    out_base = model(cb, domain_mask=dom, K=16)
    out_rot = model(
        cb,
        domain_mask=dom,
        K=16,
        patch_step=16,
        patch_fn=lambda s: s + (s.float() @ R_dark.T).to(s.dtype),
    )
    max_dlogit = float((out_base["digit_logits"].float() - out_rot["digit_logits"].float()).abs().max().item())
    spec = model.adapter.spectral_audit()

    res: Dict[str, Any] = {
        "dark_fiber_dim": int(d_dark),
        "visible_dim": int(rank),
        "dark_fiber_max_dlogit": round(max_dlogit, 8),
        "ws_sigma_max": round(float(spec["ws_sigma1"]), 4),
        "ws_svs_gt_1": int(spec["ws_sv_gt1"]),
    }
    if model.carry is not None:
        Q = model.carry.q_orth.weight.detach().float()
        ortho_err = float((Q.T @ Q - torch.eye(Q.shape[0], device=Q.device)).abs().max().item())
        res["carry_q_ortho_max_err"] = round(ortho_err, 8)
    return res


# ---------------------------------------------------------------------------
# Main Experiment Driver
# ---------------------------------------------------------------------------

def mean_metric(seed_rows: List[Dict[str, Any]], key: str) -> float:
    return round(statistics.mean(float(r[key]) for r in seed_rows), 2)


def main() -> None:
    ap = argparse.ArgumentParser(description="Arm 4: Lean-4-Grounded CGRT vs Param-Matched TRM on 9x9 Sudoku")
    ap.add_argument("--fast", action="store_true", help="Fast smoke run (1 seed, smaller splits & steps)")
    ap.add_argument("--steps", type=int, default=3500, help="Training gradient steps per model per seed")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--seeds", type=str, default="17,29")
    ap.add_argument("--n-train", type=int, default=500)
    ap.add_argument("--n-val-id", type=int, default=80)
    ap.add_argument("--n-val-ood-hard", type=int, default=60)
    ap.add_argument("--n-val-ood-extreme", type=int, default=30)
    ap.add_argument("--max-expansions", type=int, default=16)
    ap.add_argument("--tight-expansions", type=int, default=3)
    ap.add_argument("--skip-lean-cert", action="store_true")
    args = ap.parse_args()

    if args.fast:
        args.steps = 150
        args.n_train = 80
        args.n_val_id = 16
        args.n_val_ood_hard = 12
        args.n_val_ood_extreme = 6
        args.seeds = "17"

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
    dataset_cache = scratch_cache / f"sudoku_bench_tr{args.n_train}_id{args.n_val_id}_h{args.n_val_ood_hard}_e{args.n_val_ood_extreme}.json"

    print(
        f"[arm4] Device={device} (bf16={use_bf16}) | seeds={seeds} | steps={args.steps} | "
        f"B={args.batch_size} | lr={args.lr}",
        flush=True,
    )

    splits = load_or_build_dataset(
        dataset_cache,
        n_train=args.n_train,
        n_val_id=args.n_val_id,
        n_val_ood_hard=args.n_val_ood_hard,
        n_val_ood_extreme=args.n_val_ood_extreme,
    )
    dstats = dataset_stats(splits)
    print(f"[arm4] Dataset stats: {json.dumps(dstats)}", flush=True)

    aug = GPUSudokuSymmetryAugmentor(device)
    train_clues = torch.tensor([p.clues for p in splits["train"]], dtype=torch.long, device=device)
    train_sols = torch.tensor([p.solution for p in splits["train"]], dtype=torch.long, device=device)

    model_specs = [
        ("TRM-MLP", lambda: TRMMLPReasoner(), False),
        ("TRM-Attn", lambda: TRMAttnReasoner(), False),
        ("LCGRT-Raw", lambda: LCGRTSudokuReasoner(use_lean_domain=False, use_carry=False), True),
        ("LCGRT-LeanCGRT", lambda: LCGRTSudokuReasoner(use_lean_domain=True, use_carry=True), True),
    ]
    param_counts = {name: fn().count_params() for name, fn, _ in model_specs}
    print(f"[arm4] Param counts: {param_counts}", flush=True)

    # Symbolic baselines (deterministic across seeds)
    sym_baselines: Dict[str, Dict[str, Any]] = {}
    for sp_name in ("val_id", "val_ood_hard", "val_ood_extreme"):
        po_m, _ = eval_lean_guided_search(
            None, splits[sp_name], aug, kind="prop_only", max_expansions=args.max_expansions,
            check_direct_snap=False, device=device, use_bf16=use_bf16, seed=17,
        )
        mrv_t, _ = eval_lean_guided_search(
            None, splits[sp_name], aug, kind="mrv_random", max_expansions=args.tight_expansions,
            check_direct_snap=False, device=device, use_bf16=use_bf16, seed=17,
        )
        mrv_m, _ = eval_lean_guided_search(
            None, splits[sp_name], aug, kind="mrv_random", max_expansions=args.max_expansions,
            check_direct_snap=False, device=device, use_bf16=use_bf16, seed=17,
        )
        sym_baselines[sp_name] = {
            "Lean-Prop-Only": po_m,
            f"MRV-Random@{args.tight_expansions}": mrv_t,
            f"MRV-Random@{args.max_expansions}": mrv_m,
        }
    print(f"[arm4] Symbolic baselines (OOD Hard): {json.dumps(sym_baselines['val_ood_hard'])}", flush=True)
    print(f"[arm4] Symbolic baselines (OOD Extreme): {json.dumps(sym_baselines['val_ood_extreme'])}", flush=True)

    per_seed_results: Dict[str, Any] = {}
    cert_pool: Dict[str, Tuple[str, Tuple[int, ...], List[int]]] = {}  # dedup by (tag, puzzle_id)
    cert_by_tag: Dict[str, List[Tuple[str, Tuple[int, ...], List[int]]]] = {}

    t_global = time.perf_counter()
    for seed in seeds:
        print(f"\n==================== SEED {seed} ====================", flush=True)
        seed_out: Dict[str, Any] = {}
        for name, factory, is_lcgrt in model_specs:
            print(f"\n[arm4] Training {name} (seed {seed}, {param_counts[name]:,d} params)...", flush=True)
            model = factory()
            if is_lcgrt:
                ema_model, tr_meta = train_lcgrt(
                    model, train_clues, train_sols, aug,
                    steps=args.steps, batch_size=args.batch_size, lr=args.lr,
                    K_train=16, seed=seed, device=device, use_bf16=use_bf16, tag=name,
                )
            else:
                ema_model, tr_meta = train_trm(
                    model, train_clues, train_sols, aug,
                    steps=args.steps, batch_size=args.batch_size, lr=args.lr,
                    T_cycles=4, seed=seed, device=device, use_bf16=use_bf16, tag=name,
                )

            m_res: Dict[str, Any] = {
                "params": param_counts[name],
                "train": tr_meta,
                "pure_neural": {},
                "depth_scaling_ood_hard": {},
                "consensus_m8": {},
                "lean_search_tight_order": {},
                "lean_search_tight_snap": {},
                "lean_search_order_only": {},
                "lean_search_hybrid_snap": {},
            }

            # 1) Pure Neural Single-Pass (default depth: T=4 for TRM, K=16 for LCGRT)
            base_depth = 16 if is_lcgrt else 4
            for sp_name in ("val_id", "val_ood_hard", "val_ood_extreme"):
                pm, solved_p = eval_pure_neural(
                    ema_model, splits[sp_name], aug, is_lcgrt=is_lcgrt,
                    depth_val=base_depth, device=device, use_bf16=use_bf16,
                )
                m_res["pure_neural"][sp_name] = pm
                if sp_name in ("val_ood_hard", "val_ood_extreme") and is_lcgrt and solved_p:
                    key_tag = f"{name}_pure_s{seed}_{sp_name}"
                    cert_by_tag[key_tag] = solved_p

            # 2) Test-Time Recursion Scaling on `val_ood_hard`
            depths = (8, 16, 24, 32) if is_lcgrt else (2, 4, 8, 12)
            for dv in depths:
                dm, _ = eval_pure_neural(
                    ema_model, splits["val_ood_hard"], aug, is_lcgrt=is_lcgrt,
                    depth_val=dv, device=device, use_bf16=use_bf16,
                )
                m_res["depth_scaling_ood_hard"][str(dv)] = dm

            # 3) Multi-Trajectory Consensus (`M=8`, NO Search!)
            cons_modes = (
                [("PTRM", "trm_ptrm"), ("SelfRefine", "trm_selfrefine")]
                if not is_lcgrt
                else ([("CGRT-Consensus", "cgrt_raw")] if name == "LCGRT-Raw" else [("CGRT-Consensus+Carry", "cgrt_carry")])
            )
            for cm_label, cm_code in cons_modes:
                m_res["consensus_m8"][cm_label] = {}
                for sp_name in ("val_id", "val_ood_hard", "val_ood_extreme"):
                    cm, solved_c = eval_multi_trajectory_consensus(
                        ema_model, splits[sp_name], aug, mode=cm_code, device=device, use_bf16=use_bf16, M=8,
                    )
                    m_res["consensus_m8"][cm_label][sp_name] = cm
                    if sp_name in ("val_ood_hard", "val_ood_extreme") and is_lcgrt and solved_c:
                        key_tag = f"{name}_{cm_label}_s{seed}_{sp_name}"
                        cert_by_tag[key_tag] = solved_c

            # 4) Lean-4-Guided Backtracking Search (`val_ood_hard` & `val_ood_extreme`)
            search_kind = "trm" if not is_lcgrt else ("lcgrt_raw" if name == "LCGRT-Raw" else "lcgrt_carry")
            for sp_name in ("val_ood_hard", "val_ood_extreme"):
                sto, _ = eval_lean_guided_search(
                    ema_model, splits[sp_name], aug, kind=search_kind,
                    max_expansions=args.tight_expansions, check_direct_snap=False,
                    device=device, use_bf16=use_bf16, seed=seed,
                )
                sth, _ = eval_lean_guided_search(
                    ema_model, splits[sp_name], aug, kind=search_kind,
                    max_expansions=args.tight_expansions, check_direct_snap=True,
                    device=device, use_bf16=use_bf16, seed=seed,
                )
                so, solved_o = eval_lean_guided_search(
                    ema_model, splits[sp_name], aug, kind=search_kind,
                    max_expansions=args.max_expansions, check_direct_snap=False,
                    device=device, use_bf16=use_bf16, seed=seed,
                )
                sh, solved_h = eval_lean_guided_search(
                    ema_model, splits[sp_name], aug, kind=search_kind,
                    max_expansions=args.max_expansions, check_direct_snap=True,
                    device=device, use_bf16=use_bf16, seed=seed,
                )
                m_res["lean_search_tight_order"][sp_name] = sto
                m_res["lean_search_tight_snap"][sp_name] = sth
                m_res["lean_search_order_only"][sp_name] = so
                m_res["lean_search_hybrid_snap"][sp_name] = sh
                if name == "LCGRT-LeanCGRT" and solved_h:
                    cert_by_tag[f"{name}_search_s{seed}_{sp_name}"] = solved_h
                    for item in solved_h:
                        cert_pool[f"{sp_name}_{item[0]}"] = item

            # Carry-Zeroed causal ablation for `LCGRT-LeanCGRT`
            if name == "LCGRT-LeanCGRT":
                m_res["carry_zeroed_ablation"] = {}
                for sp_name in ("val_ood_hard", "val_ood_extreme"):
                    cz_to, _ = eval_lean_guided_search(
                        ema_model, splits[sp_name], aug, kind="lcgrt_carry_zeroed",
                        max_expansions=args.tight_expansions, check_direct_snap=False,
                        device=device, use_bf16=use_bf16, seed=seed,
                    )
                    cz_o, _ = eval_lean_guided_search(
                        ema_model, splits[sp_name], aug, kind="lcgrt_carry_zeroed",
                        max_expansions=args.max_expansions, check_direct_snap=False,
                        device=device, use_bf16=use_bf16, seed=seed,
                    )
                    cz_h, _ = eval_lean_guided_search(
                        ema_model, splits[sp_name], aug, kind="lcgrt_carry_zeroed",
                        max_expansions=args.max_expansions, check_direct_snap=True,
                        device=device, use_bf16=use_bf16, seed=seed,
                    )
                    m_res["carry_zeroed_ablation"][sp_name] = {
                        "tight_order": cz_to,
                        "order_only": cz_o,
                        "hybrid_snap": cz_h,
                    }

            # 5) LSA Dark-Fiber & Spectral Geometry Audit (for LCGRT models)
            if is_lcgrt:
                m_res["lsa_geometry"] = audit_lcgrt_geometry(ema_model, splits["val_ood_hard"], aug, device)

            peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if device.type == "cuda" else 0.0
            m_res["peak_vram_mib"] = peak_mb
            seed_out[name] = m_res
            print(
                f"  ==> [{name} s{seed}] Pure OOD-Hard={m_res['pure_neural']['val_ood_hard']['solve_rate_pct']}% "
                f"(cell {m_res['pure_neural']['val_ood_hard']['empty_cell_acc_pct']}%) | "
                f"Pure OOD-Ext={m_res['pure_neural']['val_ood_extreme']['solve_rate_pct']}% | "
                f"Tight@{args.tight_expansions} Order OOD-Ext={m_res['lean_search_tight_order']['val_ood_extreme']['solve_rate_pct']}% "
                f"Snap={m_res['lean_search_tight_snap']['val_ood_extreme']['solve_rate_pct']}% | "
                f"Full-Order OOD-Ext zero-bt={m_res['lean_search_order_only']['val_ood_extreme']['zero_backtrack_solve_pct']}% "
                f"(bt={m_res['lean_search_order_only']['val_ood_extreme']['mean_backtracks']}) | peak_vram={peak_mb} MiB",
                flush=True,
            )
            del model, ema_model
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

        per_seed_results[str(seed)] = seed_out

    # Aggregate 2-seed means cleanly
    aggregate: Dict[str, Any] = {}
    for name, _, is_lcgrt in model_specs:
        srows = [per_seed_results[str(s)][name] for s in seeds]
        agg: Dict[str, Any] = {
            "params": param_counts[name],
            "pure_neural": {},
            "consensus_m8": {},
            "lean_search_tight_order": {},
            "lean_search_tight_snap": {},
            "lean_search_order_only": {},
            "lean_search_hybrid_snap": {},
        }
        for sp_name in ("val_id", "val_ood_hard", "val_ood_extreme"):
            agg["pure_neural"][sp_name] = {
                "solve_rate_pct": mean_metric([r["pure_neural"][sp_name] for r in srows], "solve_rate_pct"),
                "empty_cell_acc_pct": mean_metric([r["pure_neural"][sp_name] for r in srows], "empty_cell_acc_pct"),
                "mean_violations": mean_metric([r["pure_neural"][sp_name] for r in srows], "mean_violations"),
            }
        for cm_label in srows[0]["consensus_m8"].keys():
            agg["consensus_m8"][cm_label] = {}
            for sp_name in ("val_id", "val_ood_hard", "val_ood_extreme"):
                agg["consensus_m8"][cm_label][sp_name] = {
                    "solve_rate_pct": mean_metric([r["consensus_m8"][cm_label][sp_name] for r in srows], "solve_rate_pct"),
                    "mean_violations": mean_metric([r["consensus_m8"][cm_label][sp_name] for r in srows], "mean_violations"),
                }
        for sp_name in ("val_ood_hard", "val_ood_extreme"):
            for k_s in ("lean_search_tight_order", "lean_search_tight_snap", "lean_search_order_only", "lean_search_hybrid_snap"):
                agg[k_s][sp_name] = {
                    "solve_rate_pct": mean_metric([r[k_s][sp_name] for r in srows], "solve_rate_pct"),
                    "zero_backtrack_solve_pct": mean_metric([r[k_s][sp_name] for r in srows], "zero_backtrack_solve_pct"),
                    "direct_snap_solve_pct": mean_metric([r[k_s][sp_name] for r in srows], "direct_snap_solve_pct"),
                    "mean_expansions": mean_metric([r[k_s][sp_name] for r in srows], "mean_expansions"),
                    "mean_backtracks": mean_metric([r[k_s][sp_name] for r in srows], "mean_backtracks"),
                }
        if name == "LCGRT-LeanCGRT":
            agg["carry_zeroed_ablation"] = {}
            for sp_name in ("val_ood_hard", "val_ood_extreme"):
                agg["carry_zeroed_ablation"][sp_name] = {
                    "tight_order_solve_pct": mean_metric([r["carry_zeroed_ablation"][sp_name]["tight_order"] for r in srows], "solve_rate_pct"),
                    "order_only_solve_pct": mean_metric([r["carry_zeroed_ablation"][sp_name]["order_only"] for r in srows], "solve_rate_pct"),
                    "order_only_zero_bt_pct": mean_metric([r["carry_zeroed_ablation"][sp_name]["order_only"] for r in srows], "zero_backtrack_solve_pct"),
                    "order_only_mean_bt": mean_metric([r["carry_zeroed_ablation"][sp_name]["order_only"] for r in srows], "mean_backtracks"),
                    "hybrid_snap_solve_pct": mean_metric([r["carry_zeroed_ablation"][sp_name]["hybrid_snap"] for r in srows], "solve_rate_pct"),
                }
        if is_lcgrt:
            agg["lsa_geometry"] = {
                "dark_fiber_dim": srows[0]["lsa_geometry"]["dark_fiber_dim"],
                "max_dark_fiber_dlogit": max(r["lsa_geometry"]["dark_fiber_max_dlogit"] for r in srows),
                "max_ws_sigma": max(r["lsa_geometry"]["ws_sigma_max"] for r in srows),
                "max_ws_svs_gt_1": max(r["lsa_geometry"]["ws_svs_gt_1"] for r in srows),
            }
            if "carry_q_ortho_max_err" in srows[0]["lsa_geometry"]:
                agg["lsa_geometry"]["carry_q_ortho_max_err"] = max(r["lsa_geometry"]["carry_q_ortho_max_err"] for r in srows)
        aggregate[name] = agg

    # 6) Mandatory Standalone Lean 4 `#print axioms` Certification of ALL solved OOD grids!
    lean_cert_summary: Dict[str, Any] = {"skipped": bool(args.skip_lean_cert)}
    if not args.skip_lean_cert:
        cert_items = list(cert_pool.values())
        # Also include pure-neural solved OOD puzzles from LCGRT-Raw / LCGRT-LeanCGRT!
        pure_ood_items: Dict[str, Tuple[str, Tuple[int, ...], List[int]]] = {}
        for ktag, plist in cert_by_tag.items():
            if "_pure_" in ktag or "CGRT-Consensus" in ktag:
                for it in plist:
                    pure_ood_items[f"{ktag}_{it[0]}"] = it
        print(
            f"\n[arm4] Running standalone Lean 4 kernel certification (`SudokuLean/Sudoku.lean`, "
            f"`checkSolution_sound rfl`, zero `native_decide`) on {len(cert_items)} solved OOD puzzles "
            f"(+ {len(pure_ood_items)} pure/consensus OOD wins)...",
            flush=True,
        )
        # Certify in chunks of 45 so each Lean invocation finishes cleanly in ~8s
        all_to_cert = list(cert_items)
        chunk_sz = 45
        chunks_res = []
        total_cert = 0
        all_axioms: set[str] = set()
        all_passed = True
        for ci in range(0, len(all_to_cert), chunk_sz):
            sub = all_to_cert[ci : ci + chunk_sz]
            cres = certify_solutions_in_lean4(sub)
            chunks_res.append(cres)
            total_cert += cres["n_certified"]
            all_axioms.update(cres.get("axioms", []))
            if not cres["passed"]:
                all_passed = False

        # Separately certify pure-neural / consensus OOD sample (up to 45 grids)
        pure_list = list(pure_ood_items.values())[:45]
        pure_cert = certify_solutions_in_lean4(pure_list) if pure_list else {"passed": True, "n_certified": 0, "n_total": 0, "axioms": []}

        lean_cert_summary = {
            "skipped": False,
            "search_ood_passed": all_passed,
            "search_ood_certified": total_cert,
            "search_ood_total": len(all_to_cert),
            "search_ood_axioms": sorted(all_axioms),
            "search_ood_chunks": chunks_res,
            "pure_or_consensus_ood_cert": pure_cert,
        }
        print(
            f"[arm4] Lean 4 Certification: OOD Search {total_cert}/{len(all_to_cert)} "
            f"(passed={all_passed}, axioms={sorted(all_axioms)}) | "
            f"Pure/Consensus OOD {pure_cert['n_certified']}/{pure_cert['n_total']} "
            f"(passed={pure_cert['passed']})",
            flush=True,
        )
        receipts_path = out_dir / "lean_cert_receipts.json"
        receipts_path.write_text(
            json.dumps(
                {
                    "lean_cert_summary": lean_cert_summary,
                    "certified_puzzle_ids": [it[0] for it in all_to_cert],
                    "certified_pure_consensus_ids": [it[0] for it in pure_list],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    summary = {
        "config": {
            "seeds": seeds,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "max_expansions": args.max_expansions,
            "device": str(device),
            "bf16": use_bf16,
            "total_elapsed_s": round(time.perf_counter() - t_global, 2),
        },
        "dataset": dstats,
        "param_counts": param_counts,
        "symbolic_baselines": sym_baselines,
        "aggregate_2seed": aggregate,
        "per_seed": per_seed_results,
        "lean4_certification": lean_cert_summary,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[arm4] DONE in {summary['config']['total_elapsed_s']}s. Saved summary to summary.json.", flush=True)


if __name__ == "__main__":
    main()

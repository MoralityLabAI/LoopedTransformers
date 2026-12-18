"""Arm 3C Training, Ablation, Diagnostics, and Live Pantograph Multi-Step Search Runner.

Runs 100% CPU FP32 (`0 MiB` GPU VRAM) across 2 seeds (`17`, `29`):
  Phase 1: Train 4 architectures on `TwinGoldFqt` + Bhatt-Kollar `Resolutions` `dev_train`
           (63 modules, 594 theorems, 2,886 causal proof steps):
             1. `Flat-4L`         (4 untied SandwichBlocks, standard CE+BCE+SmoothL1)
             2. `LCGRT-v3B-Loop`  (identity-centered W_s<=0.92, K=6, standard CE+BCE+SmoothL1)
             3. `LCGRT-v4-Core`   (+ NonNegativePUPolicyLoss + PCGrad depth-conflict projection
                                   + late_angular_coherence_loss + UnboundedLyapunovLoss)
             4. `LCGRT-v4-Full`   (+ PerNodeOrthogonalCarry trained via multi-step trajectory BPTT
                                   with realistic failed-attempt decoy transitions)
  Phase 2: Evaluate all models on held-out `dev_val` (22 unseen modules, 254 theorems, 1,155 steps):
             - Premise R@1/R@3/MRR (Overall, INFILE, CROSS_MOD, TwinGoldFqt vs Resolutions, Shallow vs Deep)
             - Tactic Family Acc@1/Acc@2, Unbounded Lyapunov MAE & Monotone Descent Rate
             - Depth extrapolation (K=3, 6, 10), PCGrad conflict-rate & `ws_sigma1` audit
             - Adaptive-K (`run_adaptive_loop`) FLOP reduction vs parity
             - Causal Carry Ablation (`LCGRT-v4-Full` vs `Carry_Zeroed` + failed-decoy suppression test)
             - Exact 80D LSA dark-fiber (`ker(P_head)`) invariance & mid-loop rotation audit
  Phase 3: Live Windows->WSL2 Pantograph v4.35.0 & v4.33.1 verification:
             - Live `SafeKernelNegativeMiner` on `TwinGoldFqt` `dev_train` (0 val contact)
               + 1 round of mined-nnPU fine-tuning (`LCGRT-v4-Mined`)
             - Head-to-head live `SoftQuarantineFrontier` multi-step BFS + mandatory standalone
               `#print axioms` certification on held-out `dev_val` theorems across unseen
               `TwinGoldFqt` (Lean v4.35.0) and `Resolutions` (Lean v4.33.1) modules!
"""
from __future__ import annotations

import copy
import json
import math
import os
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lcgrt_v3.common import fiber_preserving_dark_patch, sphere_preserving_patch
from lcgrt_v3.gleaned_kit import (
    OUTCOME_ERR,
    OUTCOME_OK,
    AdaptiveStopConfig,
    NonNegativePUPolicyLoss,
    SoftQuarantineFrontier,
    UnboundedLyapunovLoss,
    backward_with_depth_conflict_projection,
    late_angular_coherence_loss,
)
from lcgrt_v3.leandojo_gym.bridge import LeanDojoPantographGym, PantographConfig, ProofState
from lcgrt_v3.leandojo_gym.resolutions_slice import (
    _extract_open_namespaces,
    _wrap_tactic_with_opens,
    load_resolutions_leaf_slice,
)
from lcgrt_v3.leandojo_gym.twingold_slice import (
    DEFAULT_TWINGOLD_WSL_PROJECT,
    DEFAULT_V435_WSL_PYTHON,
    load_twingold_dag_slice,
)
from .data_dag import (
    CAND_SRC_CROSS,
    CAND_SRC_INFILE,
    EVT_TRIED_ERR,
    EVT_UNTOUCHED,
    EVT_USED_PREV,
    MAX_NODES,
    NODE_TYPE_PAD,
    DeclRecord,
    ProofTrajectory,
    StepGraphSample,
    _parse_module_decls,
    build_arm3c_dataset,
    build_live_pantograph_graph,
)
from .models import FlatDAGReasoner, LCGRTv4DAGReasoner
from .tactic_synth_v4 import synthesize_multistep_tactics


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _collate_steps(samples: Sequence[StepGraphSample]) -> Dict[str, torch.Tensor]:
    return {
        "node_feats": torch.from_numpy(np.stack([s.node_feats for s in samples])),
        "node_types": torch.from_numpy(np.stack([s.node_types for s in samples])),
        "edge_types": torch.from_numpy(np.stack([s.edge_types for s in samples])),
        "cand_mask": torch.from_numpy(np.stack([s.cand_mask for s in samples])),
        "cand_source": torch.from_numpy(np.stack([s.cand_source for s in samples])),
        "y_fam": torch.tensor([s.y_fam for s in samples], dtype=torch.long),
        "y_pos": torch.from_numpy(np.stack([s.y_prem_pos for s in samples])),
        "y_fut": torch.from_numpy(np.stack([s.y_prem_future for s in samples])),
        "y_neg": torch.from_numpy(np.stack([s.y_prem_neg for s in samples])),
        "v_target": torch.tensor([s.v_target for s in samples], dtype=torch.float32),
        "node_event": torch.from_numpy(np.stack([s.node_event for s in samples])),
    }


def _bce_masked_premise_loss(
    prem_logits: torch.Tensor,
    y_pos: torch.Tensor,
    cand_mask: torch.Tensor,
    pos_weight: float = 4.0,
) -> torch.Tensor:
    """Standard BCE baseline (treats ALL non-pos candidates — including future-step ones — as negatives)."""
    m = cand_mask.float()
    pw = torch.tensor(pos_weight, dtype=prem_logits.dtype, device=prem_logits.device)
    loss_mat = F.binary_cross_entropy_with_logits(prem_logits, y_pos.float(), pos_weight=pw, reduction="none")
    has_pos = (y_pos & cand_mask).any(dim=-1).float().unsqueeze(-1)
    w = m * has_pos
    return (loss_mat * w).sum() / w.sum().clamp_min(1.0)


def _compute_ranking_metrics(
    prem_logits: np.ndarray,
    cand_mask: np.ndarray,
    cand_source: np.ndarray,
    y_pos: np.ndarray,
    *,
    source_filter: Optional[int] = None,
) -> Dict[str, float]:
    """Compute R@1, R@3, and MRR strictly over samples that have >=1 positive matching `source_filter`."""
    r1_hits = 0
    r3_hits = 0
    mrr_sum = 0.0
    n_eval = 0
    for i in range(len(prem_logits)):
        mask = cand_mask[i].copy()
        pos = y_pos[i].copy()
        if source_filter is not None:
            src_m = cand_source[i] == source_filter
            mask = mask & src_m
            pos = pos & src_m
        if not pos.any():
            continue
        valid_idx = np.where(mask)[0]
        if len(valid_idx) == 0:
            continue
        scores = prem_logits[i, valid_idx]
        order = valid_idx[np.argsort(-scores)]
        pos_ranks = [rank + 1 for rank, idx in enumerate(order) if pos[idx]]
        best_rank = min(pos_ranks)
        n_eval += 1
        if best_rank <= 1:
            r1_hits += 1
        if best_rank <= 3:
            r3_hits += 1
        mrr_sum += 1.0 / float(best_rank)
    return {
        "n": n_eval,
        "r1": round(r1_hits / max(1, n_eval), 4),
        "r3": round(r3_hits / max(1, n_eval), 4),
        "mrr": round(mrr_sum / max(1, n_eval), 4),
    }


def _train_step_model(
    model_name: str,
    train_steps: List[StepGraphSample],
    train_trajs: List[ProofTrajectory],
    seed: int,
    *,
    epochs: int = 10,
    batch_size: int = 128,
    lr: float = 2.5e-3,
    K_train: int = 6,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Train Flat-4L, LCGRT-v3B-Loop, or LCGRT-v4-Core cleanly on CPU FP32."""
    _set_seed(seed)
    t0 = time.perf_counter()

    if model_name == "Flat-4L":
        model: nn.Module = FlatDAGReasoner(d=64, heads=4, n_layers=4, head_rank=16)
    elif model_name == "LCGRT-v3B-Loop":
        model = LCGRTv4DAGReasoner(d=96, heads=4, head_rank=16, exec_depth=16, init_mode="identity", use_carry=False)
    elif model_name == "LCGRT-v4-Core":
        model = LCGRTv4DAGReasoner(d=96, heads=4, head_rank=16, exec_depth=16, init_mode="identity", use_carry=False)
    else:
        raise ValueError(f"Unknown step model: {model_name}")

    use_v4_losses = model_name == "LCGRT-v4-Core"
    nnpu_loss = NonNegativePUPolicyLoss(pi_prior=0.06, beta_neg=1.6, beta_u=0.25, lam_rank=0.6, rank_margin=1.0)
    lyap_loss = UnboundedLyapunovLoss(desc_margin=0.25, asc_margin=0.25)

    # Index consecutive step pairs (k -> k+1) for UnboundedLyapunovLoss descent supervision
    next_step_map: Dict[str, StepGraphSample] = {}
    for tr in train_trajs:
        for idx_s in range(len(tr.steps) - 1):
            next_step_map[tr.steps[idx_s].sample_id] = tr.steps[idx_s + 1]

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    cos_grads: List[float] = []
    n_conflicts = 0
    n_total_steps = 0
    order = list(range(len(train_steps)))

    model.train()
    for ep in range(epochs):
        random.shuffle(order)
        for bi in range(0, len(order), batch_size):
            b_idx = order[bi : bi + batch_size]
            if len(b_idx) < 4:
                continue
            b_samples = [train_steps[j] for j in b_idx]
            batch = _collate_steps(b_samples)
            opt.zero_grad(set_to_none=True)

            if not use_v4_losses:
                out = model(batch["node_feats"], batch["node_types"], batch["edge_types"], K=K_train)
                l_fam = F.cross_entropy(out["fam_logits"], batch["y_fam"])
                l_prem = _bce_masked_premise_loss(out["prem_logits"], batch["y_pos"], batch["cand_mask"])
                l_lyap = F.smooth_l1_loss(out["v_pred"], batch["v_target"])
                loss = l_fam + 1.4 * l_prem + 0.20 * l_lyap
                loss.backward()
            else:
                assert isinstance(model, LCGRTv4DAGReasoner)
                out = model(
                    batch["node_feats"],
                    batch["node_types"],
                    batch["edge_types"],
                    K=K_train,
                    collect_depths=(3,),
                    collect_late_from=4,
                )
                # Early-depth (K=3) loss
                d3 = out["depth_outputs"][3]
                l_early = (
                    F.cross_entropy(d3["fam_logits"], batch["y_fam"])
                    + 1.3 * nnpu_loss(d3["prem_logits"], batch["y_pos"], batch["y_neg"], valid_mask=batch["cand_mask"])
                ) * 0.45

                # Late-depth (K=6) loss: nnPU + angular coherence + UnboundedLyapunov (with real descent!)
                l_fam = F.cross_entropy(out["fam_logits"], batch["y_fam"])
                l_prem = nnpu_loss(out["prem_logits"], batch["y_pos"], batch["y_neg"], valid_mask=batch["cand_mask"])
                l_coh = late_angular_coherence_loss(out["late_states"], coh_floor=0.35)

                # Consecutive-step next-state Lyapunov descent on a fast subset (no_grad target or lightweight K=4)
                has_nxt = torch.tensor([s.sample_id in next_step_map for s in b_samples], dtype=torch.bool)
                if has_nxt.any():
                    nxt_list = [next_step_map.get(s.sample_id, s) for s in b_samples]
                    nb = _collate_steps(nxt_list)
                    with torch.no_grad():
                        v_nxt = model(nb["node_feats"], nb["node_types"], nb["edge_types"], K=4)["v_pred"]
                    l_lyap = lyap_loss(out["v_pred"], batch["v_target"], v_next_pos=v_nxt, has_pos_edge=has_nxt)
                else:
                    l_lyap = lyap_loss(out["v_pred"], batch["v_target"])

                l_late = l_fam + 1.5 * l_prem + 0.20 * l_lyap + 0.15 * l_coh
                cg = backward_with_depth_conflict_projection(
                    l_early, l_late, model.shared_core_params(), project=True
                )
                cos_grads.append(cg)
                n_total_steps += 1
                if cg < 0.0:
                    n_conflicts += 1

            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if isinstance(model, LCGRTv4DAGReasoner):
                model.adapter.enforce_ws_cap(0.92)
        sched.step()

    elapsed = round(time.perf_counter() - t0, 2)
    meta: Dict[str, Any] = {
        "model_name": model_name,
        "seed": seed,
        "params": model.count_params(),
        "train_elapsed_s": elapsed,
        "epochs": epochs,
    }
    if isinstance(model, LCGRTv4DAGReasoner):
        meta["spectral"] = model.adapter.spectral_audit()
    if cos_grads:
        meta["pcgrad_mean_cos"] = round(float(np.mean(cos_grads)), 4)
        meta["pcgrad_conflict_rate"] = round(n_conflicts / max(1, n_total_steps), 4)
        meta["pcgrad_n_steps"] = n_total_steps
    return model, meta


def _train_carry_v4_model(
    train_trajs: List[ProofTrajectory],
    seed: int,
    *,
    epochs: int = 10,
    traj_batch_size: int = 48,
    max_unroll_steps: int = 4,
    lr: float = 2.5e-3,
    K_train: int = 6,
) -> Tuple[LCGRTv4DAGReasoner, Dict[str, Any]]:
    """Train `LCGRT-v4-Full (+Carry)` via sequential multi-step trajectory BPTT through `PerNodeOrthogonalCarry`.

    At every trajectory step t:
      - Advances `m_t -> m_{t+1}` via `PerNodeOrthogonalCarry` with real per-node usage events.
      - Injects an on-trajectory failed-attempt decoy branch (`OUTCOME_ERR`, `EVT_TRIED_ERR` on a
        non-positive candidate) so `PerNodeOrthogonalCarry` learns per-node retry suppression AND
        `bot_head` + `UnboundedLyapunovLoss` learn real dead-end detection & ascent margins!
      - Applies PCGrad depth-conflict projection (early K=3 vs late K=6) + `late_angular_coherence_loss`
        + `NonNegativePUPolicyLoss`.
    """
    _set_seed(seed)
    t0 = time.perf_counter()
    model = LCGRTv4DAGReasoner(
        d=96, heads=4, head_rank=16, exec_depth=16, init_mode="identity", use_carry=True, d_carry=32
    )
    nnpu_loss = NonNegativePUPolicyLoss(pi_prior=0.06, beta_neg=1.6, beta_u=0.25, lam_rank=0.6, rank_margin=1.0)
    lyap_loss = UnboundedLyapunovLoss(desc_margin=0.25, asc_margin=0.25)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    order = list(range(len(train_trajs)))
    cos_grads: List[float] = []
    n_conflicts = 0
    n_pcgrad = 0

    model.train()
    for ep in range(epochs):
        random.shuffle(order)
        for bi in range(0, len(order), traj_batch_size):
            b_idx = order[bi : bi + traj_batch_size]
            if len(b_idx) < 4:
                continue
            trajs = [train_trajs[j] for j in b_idx]
            B = len(trajs)
            max_T = min(max_unroll_steps, max(len(tr.steps) for tr in trajs))
            m_carry = model.init_carry(B, MAX_NODES, torch.device("cpu"))
            assert m_carry is not None

            opt.zero_grad(set_to_none=True)
            total_early = torch.zeros(())
            total_late = torch.zeros(())
            prev_v_pred: Optional[torch.Tensor] = None
            prev_active: Optional[torch.Tensor] = None
            n_active_steps = 0

            for t in range(max_T):
                active_mask = torch.tensor([t < len(tr.steps) for tr in trajs], dtype=torch.bool)
                if not active_mask.any():
                    break
                step_objs = [tr.steps[min(t, len(tr.steps) - 1)] for tr in trajs]
                batch = _collate_steps(step_objs)
                act_f = active_mask.float()
                denom = act_f.sum().clamp_min(1.0)

                out = model(
                    batch["node_feats"],
                    batch["node_types"],
                    batch["edge_types"],
                    K=K_train,
                    carry_state=m_carry,
                    collect_depths=(3,),
                    collect_late_from=4,
                )

                # Early K=3 loss (masked to active rows)
                d3 = out["depth_outputs"][3]
                l_fam_e = (F.cross_entropy(d3["fam_logits"], batch["y_fam"], reduction="none") * act_f).sum() / denom
                l_prem_e = nnpu_loss(
                    d3["prem_logits"], batch["y_pos"], batch["y_neg"],
                    valid_mask=batch["cand_mask"], solvable=act_f,
                )
                total_early = total_early + 0.40 * (l_fam_e + 1.3 * l_prem_e)

                # Late K=6 loss: fam + nnPU + Lyapunov + bot(solvable=0) + angular coherence
                l_fam_l = (F.cross_entropy(out["fam_logits"], batch["y_fam"], reduction="none") * act_f).sum() / denom
                l_prem_l = nnpu_loss(
                    out["prem_logits"], batch["y_pos"], batch["y_neg"],
                    valid_mask=batch["cand_mask"], solvable=act_f,
                )
                l_bot_ok = (F.binary_cross_entropy_with_logits(
                    out["bot_logit"], torch.zeros(B), reduction="none"
                ) * act_f).sum() / denom
                l_coh = late_angular_coherence_loss(out["late_states"], coh_floor=0.35)

                # True multi-step Lyapunov descent across consecutive steps (t-1 -> t)
                if prev_v_pred is not None and prev_active is not None:
                    both_act = active_mask & prev_active
                    l_lyap_t = lyap_loss(
                        prev_v_pred,
                        batch["v_target"] + 1.0,
                        v_next_pos=out["v_pred"],
                        has_pos_edge=both_act,
                    )
                else:
                    l_lyap_t = lyap_loss(out["v_pred"], batch["v_target"])

                total_late = total_late + (l_fam_l + 1.55 * l_prem_l + 0.18 * l_lyap_t + 0.18 * l_bot_ok + 0.12 * l_coh)
                n_active_steps += 1

                # On step t==0 (or t==1): inject a failed-attempt decoy carry branch so carry learns
                # per-node retry avoidance (`EVT_TRIED_ERR`) + dead-end `bot_head` + Lyapunov ascent!
                if t == 0:
                    decoy_evt = torch.zeros((B, MAX_NODES), dtype=torch.long)
                    decoy_mask = torch.zeros((B, MAX_NODES), dtype=torch.bool)
                    has_decoy = torch.zeros(B, dtype=torch.bool)
                    for i_b in range(B):
                        neg_slots = torch.where(batch["y_neg"][i_b])[0]
                        if neg_slots.numel() > 0:
                            # Pick highest-scoring false candidate as the realistic hard decoy!
                            scores_neg = out["prem_logits"][i_b, neg_slots].detach()
                            pick = int(neg_slots[int(scores_neg.argmax().item())].item())
                            decoy_evt[i_b, pick] = EVT_TRIED_ERR
                            decoy_mask[i_b, pick] = True
                            has_decoy[i_b] = True

                    if has_decoy.any():
                        err_out = torch.full((B,), OUTCOME_ERR, dtype=torch.long)
                        valid_nodes = batch["node_types"] != NODE_TYPE_PAD
                        m_err = model.update_carry(
                            m_carry, out["loop_state"], err_out, decoy_evt, node_mask=valid_nodes
                        )
                        out_err = model(
                            batch["node_feats"],
                            batch["node_types"],
                            batch["edge_types"],
                            K=4,
                            carry_state=m_err,
                        )
                        # After failed decoy attempt, model MUST suppress the decoy node (strong negative)
                        # and still recover the true positives!
                        l_retry = nnpu_loss(
                            out_err["prem_logits"],
                            batch["y_pos"],
                            batch["y_neg"] | decoy_mask,
                            valid_mask=batch["cand_mask"],
                            solvable=has_decoy.float(),
                        )
                        # Explicit extra margin pushing failed decoy logit strictly below true positives
                        decoy_pen = (F.softplus(out_err["prem_logits"] + 1.0) * decoy_mask.float()).sum() / decoy_mask.float().sum().clamp_min(1.0)
                        # Also synthesize a dead-end state where ALL remaining valid candidates failed (bot=1, v ascent)
                        all_fail_evt = torch.where(batch["cand_mask"], torch.full_like(decoy_evt, EVT_TRIED_ERR), decoy_evt)
                        m_dead = model.update_carry(
                            m_err, out_err["loop_state"], err_out, all_fail_evt, node_mask=valid_nodes
                        )
                        out_dead = model(
                            batch["node_feats"],
                            batch["node_types"],
                            batch["edge_types"],
                            K=4,
                            carry_state=m_dead,
                        )
                        l_bot_dead = (F.binary_cross_entropy_with_logits(
                            out_dead["bot_logit"], torch.ones(B), reduction="none"
                        ) * has_decoy.float()).sum() / has_decoy.float().sum().clamp_min(1.0)
                        l_asc = lyap_loss(
                            out["v_pred"].detach(),
                            batch["v_target"],
                            v_next_neg=out_dead["v_pred"],
                            has_neg_edge=has_decoy,
                        )
                        total_late = total_late + 0.55 * l_retry + 0.45 * decoy_pen + 0.25 * l_bot_dead + 0.15 * l_asc

                # Advance carry state along true proof trajectory to step t+1
                ok_out = torch.full((B,), OUTCOME_OK, dtype=torch.long)
                step_evt = torch.where(batch["y_pos"], torch.full((B, MAX_NODES), EVT_USED_PREV, dtype=torch.long), torch.zeros((B, MAX_NODES), dtype=torch.long))
                valid_nodes = batch["node_types"] != NODE_TYPE_PAD
                m_next = model.update_carry(m_carry, out["loop_state"], ok_out, step_evt, node_mask=valid_nodes)
                m_carry = torch.where(active_mask[:, None, None], m_next, m_carry)
                prev_v_pred = out["v_pred"]
                prev_active = active_mask

            scale = 1.0 / max(1, n_active_steps)
            cg = backward_with_depth_conflict_projection(
                total_early * scale, total_late * scale, model.shared_core_params(), project=True
            )
            cos_grads.append(cg)
            n_pcgrad += 1
            if cg < 0.0:
                n_conflicts += 1
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            model.adapter.enforce_ws_cap(0.92)
        sched.step()

    elapsed = round(time.perf_counter() - t0, 2)
    meta = {
        "model_name": "LCGRT-v4-Full",
        "seed": seed,
        "params": model.count_params(),
        "train_elapsed_s": elapsed,
        "epochs": epochs,
        "spectral": model.adapter.spectral_audit(),
        "pcgrad_mean_cos": round(float(np.mean(cos_grads)), 4) if cos_grads else 0.0,
        "pcgrad_conflict_rate": round(n_conflicts / max(1, n_pcgrad), 4),
        "pcgrad_n_steps": n_pcgrad,
    }
    return model, meta


@torch.no_grad()
def evaluate_model_val(
    model: nn.Module,
    val_steps: List[StepGraphSample],
    val_trajs: List[ProofTrajectory],
    *,
    K_eval: int = 6,
    zero_carry: bool = False,
) -> Dict[str, Any]:
    """Comprehensive held-out `dev_val` evaluation (step-level + sequential carry rollout)."""
    model.eval()
    is_loop = isinstance(model, LCGRTv4DAGReasoner)
    use_carry = is_loop and model.use_carry and (not zero_carry)

    # Evaluate along trajectories so carry models roll out authentically step-by-step
    ordered_samples: List[StepGraphSample] = []
    fam_logits_all: List[np.ndarray] = []
    prem_logits_all: List[np.ndarray] = []
    v_preds_all: List[float] = []
    descent_hits = 0
    descent_total = 0

    # Also measure failed-decoy suppression for carry models
    decoy_delta_logits: List[float] = []
    decoy_demoted = 0
    decoy_total = 0
    deadend_bot_probs: List[float] = []
    normal_bot_probs: List[float] = []

    for tr in val_trajs:
        m_carry = model.init_carry(1, MAX_NODES, torch.device("cpu")) if use_carry else None
        prev_v: Optional[float] = None
        for t_idx, s in enumerate(tr.steps):
            b = _collate_steps([s])
            if is_loop:
                out = model(
                    b["node_feats"], b["node_types"], b["edge_types"],
                    K=K_eval, carry_state=m_carry,
                )
            else:
                out = model(b["node_feats"], b["node_types"], b["edge_types"], K=K_eval)

            fl = out["fam_logits"][0].numpy()
            pl = out["prem_logits"][0].numpy()
            vp = float(out["v_pred"][0].item())
            bp = float(torch.sigmoid(out["bot_logit"][0]).item())
            normal_bot_probs.append(bp)

            ordered_samples.append(s)
            fam_logits_all.append(fl)
            prem_logits_all.append(pl)
            v_preds_all.append(vp)
            if prev_v is not None:
                descent_total += 1
                if vp < prev_v:
                    descent_hits += 1
            prev_v = vp

            # Failed-decoy retry-avoidance test at step 0
            if is_loop and model.use_carry and t_idx == 0:
                neg_slots = np.where(s.y_prem_neg)[0]
                if len(neg_slots) > 0:
                    # Pick highest-scoring non-positive candidate as failed decoy
                    decoy_slot = int(neg_slots[int(np.argmax(pl[neg_slots]))])
                    before_logit = float(pl[decoy_slot])
                    before_rank = int((pl[s.cand_mask] > before_logit).sum()) + 1
                    if not zero_carry and m_carry is not None:
                        decoy_evt = torch.zeros((1, MAX_NODES), dtype=torch.long)
                        decoy_evt[0, decoy_slot] = EVT_TRIED_ERR
                        m_err = model.update_carry(
                            m_carry, out["loop_state"],
                            torch.tensor([OUTCOME_ERR], dtype=torch.long),
                            decoy_evt,
                            node_mask=(b["node_types"] != NODE_TYPE_PAD),
                        )
                        out_err = model(b["node_feats"], b["node_types"], b["edge_types"], K=K_eval, carry_state=m_err)
                        pl_err = out_err["prem_logits"][0].numpy()
                        after_logit = float(pl_err[decoy_slot])
                        after_rank = int((pl_err[s.cand_mask] > after_logit).sum()) + 1
                        # Dead-end bot prob
                        all_fail = torch.where(b["cand_mask"], torch.full((1, MAX_NODES), EVT_TRIED_ERR, dtype=torch.long), decoy_evt)
                        m_dead = model.update_carry(
                            m_err, out_err["loop_state"],
                            torch.tensor([OUTCOME_ERR], dtype=torch.long),
                            all_fail,
                            node_mask=(b["node_types"] != NODE_TYPE_PAD),
                        )
                        out_dead = model(b["node_feats"], b["node_types"], b["edge_types"], K=4, carry_state=m_dead)
                        deadend_bot_probs.append(float(torch.sigmoid(out_dead["bot_logit"][0]).item()))
                    else:
                        after_logit = before_logit
                        after_rank = before_rank
                    decoy_delta_logits.append(after_logit - before_logit)
                    decoy_total += 1
                    if after_rank > before_rank:
                        decoy_demoted += 1

            # Advance carry to step t+1 using strictly causal ground-truth usage at step t
            if use_carry and m_carry is not None:
                step_evt = torch.where(
                    b["y_pos"],
                    torch.full((1, MAX_NODES), EVT_USED_PREV, dtype=torch.long),
                    torch.zeros((1, MAX_NODES), dtype=torch.long),
                )
                m_carry = model.update_carry(
                    m_carry,
                    out["loop_state"],
                    torch.tensor([OUTCOME_OK], dtype=torch.long),
                    step_evt,
                    node_mask=(b["node_types"] != NODE_TYPE_PAD),
                )

    fam_arr = np.stack(fam_logits_all)
    prem_arr = np.stack(prem_logits_all)
    v_arr = np.array(v_preds_all, dtype=np.float32)
    y_fam = np.array([s.y_fam for s in ordered_samples], dtype=np.int64)
    v_tgt = np.array([s.v_target for s in ordered_samples], dtype=np.float32)
    cmask = np.stack([s.cand_mask for s in ordered_samples])
    csrc = np.stack([s.cand_source for s in ordered_samples])
    ypos = np.stack([s.y_prem_pos for s in ordered_samples])
    yfut = np.stack([s.y_prem_future for s in ordered_samples])

    fam_top1 = float((fam_arr.argmax(axis=-1) == y_fam).mean())
    fam_top2 = float(np.mean([y_fam[i] in np.argsort(-fam_arr[i])[:2] for i in range(len(y_fam))]))
    lyap_mae = float(np.abs(v_arr - v_tgt).mean())

    overall_prem = _compute_ranking_metrics(prem_arr, cmask, csrc, ypos)
    infile_prem = _compute_ranking_metrics(prem_arr, cmask, csrc, ypos, source_filter=CAND_SRC_INFILE)
    cross_prem = _compute_ranking_metrics(prem_arr, cmask, csrc, ypos, source_filter=CAND_SRC_CROSS)
    # Also check future-step premise recall (measures whether nnPU avoided over-suppressing future premises!)
    fut_prob_mean = float(1.0 / (1.0 + np.exp(-prem_arr[yfut])).mean()) if yfut.any() else 0.0
    neg_mask = cmask & (~ypos) & (~yfut)
    neg_prob_mean = float(1.0 / (1.0 + np.exp(-prem_arr[neg_mask])).mean()) if neg_mask.any() else 0.0

    # Corpus & DAG depth slices
    tg_idx = np.array([i for i, s in enumerate(ordered_samples) if s.corpus == "twingold"], dtype=np.int64)
    rs_idx = np.array([i for i, s in enumerate(ordered_samples) if s.corpus == "resolutions"], dtype=np.int64)
    deep_idx = np.array([i for i, s in enumerate(ordered_samples) if s.corpus == "twingold" and s.dag_layer >= 16], dtype=np.int64)
    late_idx = np.array([i for i, s in enumerate(ordered_samples) if s.step_idx >= 1], dtype=np.int64)

    def _slice_prem(idxs: np.ndarray) -> Dict[str, float]:
        if len(idxs) == 0:
            return {"n": 0, "r1": 0.0, "r3": 0.0, "mrr": 0.0}
        return _compute_ranking_metrics(prem_arr[idxs], cmask[idxs], csrc[idxs], ypos[idxs])

    res: Dict[str, Any] = {
        "K_eval": K_eval,
        "zero_carry": zero_carry,
        "fam_acc1": round(fam_top1, 4),
        "fam_acc2": round(fam_top2, 4),
        "prem_overall": overall_prem,
        "prem_infile": infile_prem,
        "prem_cross": cross_prem,
        "prem_twingold": _slice_prem(tg_idx),
        "prem_resolutions": _slice_prem(rs_idx),
        "prem_deep_L16plus": _slice_prem(deep_idx),
        "prem_late_steps_k1plus": _slice_prem(late_idx),
        "future_unlabeled_prob_gap": round(fut_prob_mean - neg_prob_mean, 4),
        "lyap_mae": round(lyap_mae, 4),
        "lyap_descent_rate": round(descent_hits / max(1, descent_total), 4),
    }
    if decoy_total > 0:
        res["carry_decoy_delta_logit"] = round(float(np.mean(decoy_delta_logits)), 4)
        res["carry_decoy_demote_rate"] = round(decoy_demoted / max(1, decoy_total), 4)
        res["bot_prob_normal_mean"] = round(float(np.mean(normal_bot_probs)), 4)
        if deadend_bot_probs:
            res["bot_prob_deadend_mean"] = round(float(np.mean(deadend_bot_probs)), 4)
    return res


@torch.no_grad()
def run_adaptive_and_dark_fiber_audits(
    model: LCGRTv4DAGReasoner,
    val_steps: List[StepGraphSample],
) -> Dict[str, Any]:
    """Run (a) active-row `run_adaptive_loop` FLOP/parity audit and (b) exact 80D `ker(P_head)` dark-fiber audit."""
    model.eval()
    sub = val_steps[:192]
    b = _collate_steps(sub)

    # 1. Adaptive-K vs Fixed K=10 audit
    cfg = AdaptiveStopConfig(k_min=3, k_max=10, cos_stop_thresh=0.985, dv_stop_thresh=0.04, margin_stop_thresh=1.2)
    t_fix = time.perf_counter()
    out_k10 = model(b["node_feats"], b["node_types"], b["edge_types"], K=10, return_trace=True)
    dt_fix = time.perf_counter() - t_fix

    t_ad = time.perf_counter()
    ad_res, ad_ro = model.forward_adaptive(b["node_feats"], b["node_types"], b["edge_types"], cfg)
    dt_ad = time.perf_counter() - t_ad

    k_mean = float(ad_res.k_used.float().mean().item())
    mrr_k10 = _compute_ranking_metrics(
        out_k10["prem_logits"].numpy(), b["cand_mask"].numpy(), b["cand_source"].numpy(), b["y_pos"].numpy()
    )["mrr"]
    mrr_ad = _compute_ranking_metrics(
        ad_ro["prem_logits"].numpy(), b["cand_mask"].numpy(), b["cand_source"].numpy(), b["y_pos"].numpy()
    )["mrr"]
    fam_k10 = float((out_k10["fam_logits"].argmax(-1) == b["y_fam"]).float().mean().item())
    fam_ad = float((ad_ro["fam_logits"].argmax(-1) == b["y_fam"]).float().mean().item())

    # 2. Exact 80D `ker(P_head)` Dark-Fiber audit (final-loop invariance vs mid-loop rotation)
    sub_df = val_steps[:64]
    bdf = _collate_steps(sub_df)
    base_out = model(bdf["node_feats"], bdf["node_types"], bdf["edge_types"], K=6)
    s_mid = base_out["mid_state"]
    s_fin = base_out["loop_state"]
    W_head = model.eff_head_weight()  # [16, 96]

    # Build a structured direction from difference between TwinGold deep vs shallow states
    tg_m = torch.tensor([s.corpus == "twingold" for s in sub_df], dtype=torch.bool)
    if tg_m.any() and (~tg_m).any():
        raw_dir = (s_mid[tg_m].mean(dim=(0, 1)) - s_mid[~tg_m].mean(dim=(0, 1))).view(1, 1, -1)
    else:
        raw_dir = torch.randn(1, 1, model.d)

    # Final-loop (r=6) exact dark-fiber patch: MUST produce ~0 direct logit delta!
    patched_fin, fin_info = fiber_preserving_dark_patch(s_fin, raw_dir, W_head, chord_frac=0.25)
    ro_fin_patched = model.readout(patched_fin, bdf["node_types"])
    final_loop_delta = float((ro_fin_patched["fam_logits"] - base_out["fam_logits"]).abs().max().item())

    # Mid-loop (r=3) exact dark-fiber patch: rotates out of ker(P_head) into im(P_head) over loops 4..6!
    def _mid_patch(s_r: torch.Tensor) -> torch.Tensor:
        p, _ = fiber_preserving_dark_patch(s_r, raw_dir, W_head, chord_frac=0.25)
        return p

    out_mid_df = model(bdf["node_feats"], bdf["node_types"], bdf["edge_types"], K=6, patch_fn=_mid_patch, patch_step=3)
    mid_df_fam_delta = float((out_mid_df["fam_logits"] - base_out["fam_logits"]).abs().mean().item())
    mid_df_prem_delta = float((out_mid_df["prem_logits"] - base_out["prem_logits"]).abs().mean().item())

    # Random orthogonal dark-fiber sham (dose-matched chord=0.25)
    g = torch.Generator().manual_seed(2026)
    sham_dir = torch.randn(1, 1, model.d, generator=g)

    def _mid_sham(s_r: torch.Tensor) -> torch.Tensor:
        p, _ = fiber_preserving_dark_patch(s_r, sham_dir, W_head, chord_frac=0.25)
        return p

    out_mid_sham = model(bdf["node_feats"], bdf["node_types"], bdf["edge_types"], K=6, patch_fn=_mid_sham, patch_step=3)
    sham_fam_delta = float((out_mid_sham["fam_logits"] - base_out["fam_logits"]).abs().mean().item())
    sham_prem_delta = float((out_mid_sham["prem_logits"] - base_out["prem_logits"]).abs().mean().item())

    return {
        "adaptive_k": {
            "k_max": cfg.k_max,
            "mean_k_used": round(k_mean, 2),
            "flop_reduction_pct": round(100.0 * (1.0 - k_mean / float(cfg.k_max)), 1),
            "fixed_k10_mrr": round(mrr_k10, 4),
            "adaptive_mrr": round(mrr_ad, 4),
            "fixed_k10_fam_acc": round(fam_k10, 4),
            "adaptive_fam_acc": round(fam_ad, 4),
            "wall_s_fixed": round(dt_fix, 3),
            "wall_s_adaptive": round(dt_ad, 3),
        },
        "dark_fiber_80d": {
            "final_loop_max_abs_logit_delta": round(final_loop_delta, 8),
            "radius_rel_err": round(float(fin_info.get("radius_rel_err", 0.0)), 8),
            "head_rel_err": round(float(fin_info.get("head_rel_err", 0.0)), 8),
            "mid_loop_fam_delta": round(mid_df_fam_delta, 5),
            "mid_loop_prem_delta": round(mid_df_prem_delta, 5),
            "sham_fam_delta": round(sham_fam_delta, 5),
            "sham_prem_delta": round(sham_prem_delta, 5),
            "rotation_ratio_fam": round(mid_df_fam_delta / max(1e-7, sham_fam_delta), 2),
            "rotation_ratio_prem": round(mid_df_prem_delta / max(1e-7, sham_prem_delta), 2),
        },
        "trace_k10": {
            "state_norms": [round(x, 3) for x in out_k10["state_norms"]],
            "cos_adjacent": out_k10["cos_adjacent"],
        },
    }


# ---------------------------------------------------------------------------
# Phase 3: Live Pantograph Mining (dev_train) + Held-Out dev_val Multi-Step BFS
# ---------------------------------------------------------------------------

def _index_corpus_decls(slice_json: Path) -> Tuple[Dict[str, List[DeclRecord]], Dict[str, Tuple[str, ...]], Dict[str, int]]:
    payload = json.loads(slice_json.read_text(encoding="utf-8"))
    mod_layer = {m["module"]: int(m.get("dag_layer", 0)) for m in payload.get("modules", [])}
    local_deps = {m["module"]: tuple(m.get("local_imports", ())) for m in payload.get("modules", [])}
    decls: Dict[str, List[DeclRecord]] = {}
    for rel, txt in (payload.get("module_sources") or {}).items():
        mod = rel[:-5].replace("/", ".")
        decls[mod] = _parse_module_decls(mod, txt, mod_layer.get(mod, 0))
    return decls, local_deps, mod_layer


def _upstream_decls_for_module(
    mod: str,
    mod_decls: Dict[str, List[DeclRecord]],
    local_deps: Dict[str, Tuple[str, ...]],
) -> List[DeclRecord]:
    seen: Set[str] = set()
    out: List[DeclRecord] = []

    def dfs(cur: str) -> None:
        for dep in local_deps.get(cur, ()):
            if dep in local_deps and dep not in seen:
                seen.add(dep)
                dfs(dep)
                out.extend(mod_decls.get(dep, []))

    dfs(mod)
    return out


def _live_mine_and_finetune_v4(
    model: LCGRTv4DAGReasoner,
    twingold_json: Path,
    train_steps: List[StepGraphSample],
    *,
    max_mine_theorems: int = 8,
    probe_top_m: int = 4,
    ft_epochs: int = 4,
) -> Tuple[LCGRTv4DAGReasoner, Dict[str, Any]]:
    """Run live `SafeKernelNegativeMiner` strictly on `TwinGoldFqt` `dev_train` theorems in
    Pantograph v4.35.0, then perform 1 round of kernel-mined nnPU fine-tuning (0 val contact!)."""
    all_tg = load_twingold_dag_slice(twingold_json, split="dev_train")
    mod_decls, local_deps, _ = _index_corpus_decls(twingold_json)

    # Select clean shallow-to-mid `dev_train` theorems across 3 modules for fast live mining
    mine_mods = ["TwinGoldFqt.Pole", "TwinGoldFqt.Bounds", "TwinGoldFqt.PrimePairs"]
    picked = []
    for mod in mine_mods:
        cands = [t for t in all_tg if t.module == mod and len(t.ground_truth_tactics) <= 6]
        cands.sort(key=lambda t: (len(t.ground_truth_tactics), t.line))
        picked.extend(cands[:3])
    picked = picked[:max_mine_theorems]

    mined_graphs: List[Dict[str, Any]] = []
    counts_total = {"solved": 0, "err": 0, "cycle": 0, "dead_end": 0, "ok_unlabeled": 0}
    n_states_mined = 0

    cfg = PantographConfig(
        wsl_python=DEFAULT_V435_WSL_PYTHON,
        imports=picked[0].imports or ("Mathlib",),
        project_path=DEFAULT_TWINGOLD_WSL_PROJECT,
        timeout_s=150,
    )
    active_imports = cfg.imports
    model.eval()
    with LeanDojoPantographGym(cfg) as gym:
        for task in picked:
            needed = task.imports or ("Mathlib",)
            if needed != active_imports:
                gym.reset_server(imports=needed, project_path=DEFAULT_TWINGOLD_WSL_PROJECT, timeout_s=150)
                active_imports = needed
            print(f"  [mine] probing {task.module.split('.')[-1]}.{task.decl_name} ...", flush=True)
            gym.drop_states()
            try:
                units = gym.load_sorry(task.sorry_snippet, file_path=task.rel_path)
            except Exception:
                continue
            if not units:
                continue
            st = units[-1]
            if not st.goals:
                continue
            plain_opens, scoped_opens = _extract_open_namespaces(task.prefix_code, task.namespace)
            if "Classical.propDecidable" in task.prefix_code and "Classical" not in scoped_opens:
                scoped_opens = list(scoped_opens) + ["Classical"]

            infile_d = mod_decls.get(task.module, [])
            cross_d = _upstream_decls_for_module(task.module, mod_decls, local_deps)
            gdict = build_live_pantograph_graph(
                goal_target=st.goals[0].target,
                goal_vars=st.goals[0].variables,
                infile_decls=infile_d,
                cross_decls=cross_d,
                prev_tactics=[],
                used_at_step={},
                tried_err_names=set(),
                dag_layer=task.dag_layer,
                line_num=task.line,
                corpus_name="twingold",
                step_idx=0,
            )
            with torch.no_grad():
                nf = torch.from_numpy(gdict["node_feats"][None])
                nt = torch.from_numpy(gdict["node_types"][None])
                et = torch.from_numpy(gdict["edge_types"][None])
                out = model(nf, nt, et, K=6)
                fam_p = F.softmax(out["fam_logits"][0], dim=-1).numpy()
                prem_p = torch.sigmoid(out["prem_logits"][0]).numpy()

            proposals = synthesize_multistep_tactics(
                fam_p, prem_p, gdict["cand_mask"], gdict["cand_names"],
                gdict["cand_source"], gdict["cand_is_def"],
                goal_target=st.goals[0].target, beam=probe_top_m + 2,
            )
            wrapped_props = [_wrap_tactic_with_opens(tac, plain_opens, scoped_opens) for tac, _ in proposals]
            raw_by_wrapped = {w: tac for w, (tac, _) in zip(wrapped_props, proposals)}

            def _child_cands(child_st: ProofState) -> List[str]:
                base_closers = ["rfl", "simp", "omega", "positivity", "ring"]
                return [_wrap_tactic_with_opens(c, plain_opens, scoped_opens) for c in base_closers]

            miner = gym.make_negative_miner(_child_cands, probe_top_m=probe_top_m, deadend_probe_k=3)
            mined = miner.mine_state(
                state_id=st.state_id,
                state_hash=st.state_hash,
                visited={st.state_hash},
                ranked_unlabeled_actions=wrapped_props,
            )
            n_states_mined += 1
            for k_c, v_c in mined["counts"].items():
                counts_total[k_c] = counts_total.get(k_c, 0) + int(v_c)

            # Map mined err/cycle/dead_end and surprise_pos tactics back to candidate premise slots
            neg_slots = np.zeros(MAX_NODES, dtype=bool)
            pos_slots = np.zeros(MAX_NODES, dtype=bool)
            for w_act in mined["confirmed_neg"]:
                raw_t = raw_by_wrapped.get(w_act, w_act)
                for idx_n in range(1, 29):
                    nm = gdict["cand_names"][idx_n]
                    if nm and nm in raw_t:
                        neg_slots[idx_n] = True
            for w_act in mined["surprise_pos"]:
                raw_t = raw_by_wrapped.get(w_act, w_act)
                for idx_n in range(1, 29):
                    nm = gdict["cand_names"][idx_n]
                    if nm and nm in raw_t:
                        pos_slots[idx_n] = True
            if neg_slots.any() or pos_slots.any():
                mined_graphs.append({
                    "node_feats": gdict["node_feats"],
                    "node_types": gdict["node_types"],
                    "edge_types": gdict["edge_types"],
                    "cand_mask": gdict["cand_mask"],
                    "y_pos": pos_slots,
                    "y_neg": neg_slots & (~pos_slots),
                })

    # Clone model & apply 1 lightweight mined-nnPU fine-tuning round mixing mined negatives + dev_train replay
    ft_model = copy.deepcopy(model)
    ft_model.train()
    nnpu = NonNegativePUPolicyLoss(pi_prior=0.06, beta_neg=2.0, beta_u=0.25, lam_rank=0.6, rank_margin=1.0)
    opt = torch.optim.AdamW(ft_model.parameters(), lr=3e-4, weight_decay=1e-2)
    rng = random.Random(2026)

    if mined_graphs:
        for _ in range(ft_epochs):
            # Mix mined kernel-negative batch with dev_train anchor replay (prevents drift)
            rep_samples = rng.sample(train_steps, min(64, len(train_steps)))
            rb = _collate_steps(rep_samples)
            opt.zero_grad(set_to_none=True)

            out_r = ft_model(rb["node_feats"], rb["node_types"], rb["edge_types"], K=6)
            l_rep = (
                F.cross_entropy(out_r["fam_logits"], rb["y_fam"])
                + 1.4 * nnpu(out_r["prem_logits"], rb["y_pos"], rb["y_neg"], valid_mask=rb["cand_mask"])
            )

            mf = torch.from_numpy(np.stack([g["node_feats"] for g in mined_graphs]))
            mt = torch.from_numpy(np.stack([g["node_types"] for g in mined_graphs]))
            me = torch.from_numpy(np.stack([g["edge_types"] for g in mined_graphs]))
            mm = torch.from_numpy(np.stack([g["cand_mask"] for g in mined_graphs]))
            mp = torch.from_numpy(np.stack([g["y_pos"] for g in mined_graphs]))
            mn = torch.from_numpy(np.stack([g["y_neg"] for g in mined_graphs]))
            out_m = ft_model(mf, mt, me, K=6)
            l_mine = nnpu(out_m["prem_logits"], mp, mn, valid_mask=mm)

            (l_rep + 0.75 * l_mine).backward()
            nn.utils.clip_grad_norm_(ft_model.parameters(), 1.0)
            opt.step()
            ft_model.adapter.enforce_ws_cap(0.92)

    ft_model.eval()
    report = {
        "n_train_theorems_probed": len(picked),
        "n_states_mined": n_states_mined,
        "mined_counts": counts_total,
        "n_mined_premise_graphs": len(mined_graphs),
        "ft_epochs": ft_epochs,
    }
    return ft_model, report


def _run_live_bfs_on_task(
    gym: LeanDojoPantographGym,
    *,
    task: Any,
    corpus_name: str,
    infile_decls: List[DeclRecord],
    cross_decls: List[DeclRecord],
    policy_kind: str,
    model: Optional[nn.Module] = None,
    max_expansions: int = 12,
    beam: int = 8,
    certify: bool = True,
) -> Dict[str, Any]:
    """Run live multi-step `SoftQuarantineFrontier` BFS on a single held-out `dev_val` theorem."""
    gym.drop_states()
    try:
        units = gym.load_sorry(task.sorry_snippet, file_path=task.rel_path)
    except Exception as e:
        return {"loaded": False, "solved": False, "certified": False, "error": str(e)[:180], "expansions": 0}
    if not units or not units[-1].goals:
        return {"loaded": False, "solved": False, "certified": False, "error": "no goal state", "expansions": 0}

    root: ProofState = units[-1]
    plain_opens, scoped_opens = _extract_open_namespaces(task.prefix_code, task.namespace)
    if "Classical.propDecidable" in task.prefix_code and "Classical" not in scoped_opens:
        scoped_opens = list(scoped_opens) + ["Classical"]

    auto_tactics = [
        ("simp", 0.1), ("rfl", 0.2), ("omega", 0.3), ("linarith", 0.4),
        ("ring", 0.5), ("positivity", 0.6), ("norm_num", 0.7), ("split_ifs", 0.8),
        ("split_ifs <;> positivity", 0.9), ("constructor", 1.0), ("ext", 1.1), ("tauto", 1.2),
    ]

    is_loop = isinstance(model, LCGRTv4DAGReasoner)
    use_carry = is_loop and model.use_carry
    init_m = model.init_carry(1, MAX_NODES, torch.device("cpu")) if use_carry else None

    frontier = SoftQuarantineFrontier(bot_prune_thresh=0.78, allow_rescue=True)
    # Node tuple: (ProofState, depth, raw_tactics_trace, carry_state, used_at_step, tried_err_names)
    frontier.push(0.0, (root, 0, [], init_m, {}, set()), bot_prob=0.0, depth=0)
    visited: Set[str] = {root.state_hash}
    expansions = 0

    while len(frontier) > 0 and expansions < max_expansions:
        batch = frontier.pop_batch(1)
        if not batch:
            break
        st, depth, raw_trace, m_cur, used_map, err_names = batch[0]
        if not st.goals:
            continue
        expansions += 1
        goal0 = st.goals[0]

        if policy_kind == "Auto-Baseline":
            proposals = [(tac, cost) for tac, cost in auto_tactics[:beam]]
            bot_p = 0.0
            gdict = None
            loop_state = None
        else:
            assert model is not None
            gdict = build_live_pantograph_graph(
                goal_target=goal0.target,
                goal_vars=goal0.variables,
                infile_decls=infile_decls,
                cross_decls=cross_decls,
                prev_tactics=raw_trace,
                used_at_step=used_map,
                tried_err_names=err_names,
                dag_layer=getattr(task, "dag_layer", 0),
                line_num=task.line,
                corpus_name=corpus_name,
                step_idx=depth,
            )
            with torch.no_grad():
                nf = torch.from_numpy(gdict["node_feats"][None])
                nt = torch.from_numpy(gdict["node_types"][None])
                et = torch.from_numpy(gdict["edge_types"][None])
                if is_loop:
                    out = model(nf, nt, et, K=6, carry_state=m_cur)
                else:
                    out = model(nf, nt, et, K=4)
                fam_p = F.softmax(out["fam_logits"][0], dim=-1).numpy()
                prem_p = torch.sigmoid(out["prem_logits"][0]).numpy()
                bot_p = float(torch.sigmoid(out["bot_logit"][0]).item())
                loop_state = out["loop_state"]

            proposals = synthesize_multistep_tactics(
                fam_p, prem_p, gdict["cand_mask"], gdict["cand_names"],
                gdict["cand_source"], gdict["cand_is_def"],
                goal_target=goal0.target, beam=beam,
                exclude_tactics=set(raw_trace[-2:]),
            )

        # Track per-state failed premise names to feed live `PerNodeOrthogonalCarry`
        cur_m = m_cur
        cur_err_names = set(err_names)

        for raw_tac, step_cost in proposals:
            wrapped = _wrap_tactic_with_opens(raw_tac, plain_opens, scoped_opens)
            res = gym.step(st.state_id, wrapped, goal_id=0)
            if res.status == "err" and wrapped != raw_tac:
                res = gym.step(st.state_id, raw_tac, goal_id=0)

            if res.status == "solved":
                full_tacs = raw_trace + [raw_tac]
                # Prepend `classical` in standalone `.lean` if scoped Classical was activated
                cert_tacs = (["classical"] + full_tacs) if ("Classical" in scoped_opens and "Classical.propDecidable" not in task.prefix_code) else full_tacs
                cert_res = None
                certified = True
                if certify:
                    cert = gym.certify_proof(
                        statement="",
                        prefix_code=task.prefix_code,
                        tactics=cert_tacs,
                        theorem_name=task.decl_name,
                        imports=task.imports,
                        timeout_s=90.0,
                    )
                    certified = cert.passed
                    cert_res = {
                        "passed": cert.passed,
                        "reason": cert.reason,
                        "axioms": list(cert.axioms),
                        "source_sha256": cert.source_sha256[:16],
                        "elapsed_s": cert.elapsed_s,
                    }
                if certified:
                    return {
                        "loaded": True,
                        "solved": True,
                        "certified": True,
                        "tactics": full_tacs,
                        "n_steps": len(full_tacs),
                        "expansions": expansions,
                        "visited": len(visited),
                        "quarantined": frontier.pruned_count,
                        "rescued": frontier.rescued_count,
                        "cert": cert_res,
                    }
            elif res.status == "ok" and isinstance(res.next_raw_state, ProofState):
                nxt_st = res.next_raw_state
                if nxt_st.state_hash not in visited and depth + 1 <= 4:
                    visited.add(nxt_st.state_hash)
                    nxt_used = dict(used_map)
                    nxt_m = cur_m
                    if gdict is not None:
                        evt = torch.zeros((1, MAX_NODES), dtype=torch.long)
                        for idx_n in range(1, 29):
                            nm = gdict["cand_names"][idx_n]
                            if nm and nm in raw_tac:
                                nxt_used[nm] = depth
                                evt[0, idx_n] = EVT_USED_PREV
                        if use_carry and cur_m is not None and loop_state is not None:
                            with torch.no_grad():
                                nt_t = torch.from_numpy(gdict["node_types"][None])
                                nxt_m = model.update_carry(
                                    cur_m, loop_state,
                                    torch.tensor([OUTCOME_OK], dtype=torch.long),
                                    evt,
                                    node_mask=(nt_t != NODE_TYPE_PAD),
                                )
                    prio = float(depth + 1) * 0.65 + float(step_cost) + 0.35 * float(nxt_st.n_goals)
                    frontier.push(
                        prio,
                        (nxt_st, depth + 1, raw_trace + [raw_tac], nxt_m, nxt_used, set(cur_err_names)),
                        bot_prob=bot_p,
                        depth=depth + 1,
                    )
            else:
                # Failed tactic -> update live per-node carry with `OUTCOME_ERR` + `EVT_TRIED_ERR`!
                if gdict is not None:
                    evt_err = torch.zeros((1, MAX_NODES), dtype=torch.long)
                    any_hit = False
                    for idx_n in range(1, 29):
                        nm = gdict["cand_names"][idx_n]
                        if nm and nm in raw_tac:
                            cur_err_names.add(nm)
                            evt_err[0, idx_n] = EVT_TRIED_ERR
                            any_hit = True
                    if any_hit and use_carry and cur_m is not None and loop_state is not None:
                        with torch.no_grad():
                            nt_t = torch.from_numpy(gdict["node_types"][None])
                            cur_m = model.update_carry(
                                cur_m, loop_state,
                                torch.tensor([OUTCOME_ERR], dtype=torch.long),
                                evt_err,
                                node_mask=(nt_t != NODE_TYPE_PAD),
                            )

    return {
        "loaded": True,
        "solved": False,
        "certified": False,
        "tactics": [],
        "n_steps": 0,
        "expansions": expansions,
        "visited": len(visited),
        "quarantined": frontier.pruned_count,
        "rescued": frontier.rescued_count,
        "cert": None,
    }


def run_live_heldout_bfs_benchmark(
    models: Dict[str, nn.Module],
    twingold_json: Path,
    resolutions_json: Path,
) -> Dict[str, Any]:
    """Head-to-head live Pantograph multi-step BFS + standalone `#print axioms` on unseen `dev_val` modules."""
    tg_val = load_twingold_dag_slice(twingold_json, split="dev_val")
    rs_val = load_resolutions_leaf_slice(resolutions_json, split="dev_val")
    tg_decls, tg_deps, _ = _index_corpus_decls(twingold_json)
    rs_decls, _, _ = _index_corpus_decls(resolutions_json)

    # Select 12 diverse unseen TwinGoldFqt dev_val theorems spanning L16 -> L36 (6 unseen modules!)
    tg_target_mods = [
        "TwinGoldFqt.LocalMeans",
        "TwinGoldFqt.ResidueCharacters",
        "TwinGoldFqt.ProgressionRange",
        "TwinGoldFqt.SingularConvergence",
        "TwinGoldFqt.GateDeletion",
        "TwinGoldFqt.OddSupport",
    ]
    tg_picked = []
    for mod in tg_target_mods:
        cands = [t for t in tg_val if t.module == mod and len(t.ground_truth_tactics) <= 3]
        cands.sort(key=lambda t: (len(t.ground_truth_tactics), t.line))
        tg_picked.extend(cands[:2])

    # Select 6 unseen Resolutions dev_val theorems from BigCellCharts + ChartIsomorphism (Lean v4.33.1)
    rs_target_mods = [
        "Desingularization.FunctorialResolution.BigCellCharts.BigCellCharts",
        "Desingularization.FunctorialResolution.JetTubes.DilatedCoordinateChange.ChartIsomorphism",
    ]
    rs_picked = []
    for mod in rs_target_mods:
        cands = [t for t in rs_val if t.module == mod and len(t.ground_truth_tactics) <= 2]
        cands.sort(key=lambda t: (len(t.ground_truth_tactics), t.line))
        rs_picked.extend(cands[:3])

    policies: List[Tuple[str, Optional[nn.Module]]] = [
        ("Auto-Baseline", None),
        ("Flat-4L", models["Flat-4L"]),
        ("LCGRT-v3B-Loop", models["LCGRT-v3B-Loop"]),
        ("LCGRT-v4-Core", models["LCGRT-v4-Core"]),
        ("LCGRT-v4-Full", models["LCGRT-v4-Full"]),
        ("LCGRT-v4-Mined", models["LCGRT-v4-Mined"]),
    ]

    all_receipts: Dict[str, List[Dict[str, Any]]] = {name: [] for name, _ in policies}

    # 1. TwinGoldFqt live v4.35.0 evaluation (grouped by module so Server resets minimally)
    cfg_tg = PantographConfig(
        wsl_python=DEFAULT_V435_WSL_PYTHON,
        imports=tg_picked[0].imports or ("Mathlib",),
        project_path=DEFAULT_TWINGOLD_WSL_PROJECT,
        timeout_s=150,
    )
    active_imp = cfg_tg.imports
    with LeanDojoPantographGym(cfg_tg) as gym:
        for task in tg_picked:
            needed = task.imports or ("Mathlib",)
            if needed != active_imp:
                gym.reset_server(imports=needed, project_path=DEFAULT_TWINGOLD_WSL_PROJECT, timeout_s=150)
                active_imp = needed
            inf_d = tg_decls.get(task.module, [])
            crs_d = _upstream_decls_for_module(task.module, tg_decls, tg_deps)
            row_log = []
            for pname, mdl in policies:
                r = _run_live_bfs_on_task(
                    gym, task=task, corpus_name="twingold",
                    infile_decls=inf_d, cross_decls=crs_d,
                    policy_kind=pname, model=mdl,
                    max_expansions=8, beam=6, certify=True,
                )
                r.update({
                    "corpus": "twingold",
                    "module": task.module,
                    "dag_layer": task.dag_layer,
                    "full_name": task.full_name,
                    "gt_steps": len(task.ground_truth_tactics),
                })
                all_receipts[pname].append(r)
                row_log.append(f"{pname}={'CERT' if r['certified'] else '-'}")
            print(f"  [BFS TG L{task.dag_layer:02d} {task.module.split('.')[-1]}.{task.decl_name}] " + " ".join(row_log), flush=True)

    # 2. Resolutions live v4.33.1 evaluation
    cfg_rs = PantographConfig(
        imports=("Mathlib",),
        project_path="~/lcgrt-leandojo-gym/Resolution",
        core_options=("autoImplicit=false", "maxSynthPendingDepth=3"),
        timeout_s=150,
    )
    with LeanDojoPantographGym(cfg_rs) as gym:
        for task in rs_picked:
            inf_d = rs_decls.get(task.module, [])
            row_log = []
            for pname, mdl in policies:
                r = _run_live_bfs_on_task(
                    gym, task=task, corpus_name="resolutions",
                    infile_decls=inf_d, cross_decls=[],
                    policy_kind=pname, model=mdl,
                    max_expansions=8, beam=6, certify=True,
                )
                r.update({
                    "corpus": "resolutions",
                    "module": task.module,
                    "dag_layer": 0,
                    "full_name": task.full_name,
                    "gt_steps": len(task.ground_truth_tactics),
                })
                all_receipts[pname].append(r)
                row_log.append(f"{pname}={'CERT' if r['certified'] else '-'}")
            print(f"  [BFS RS {task.module.split('.')[-1]}.{task.decl_name}] " + " ".join(row_log), flush=True)

    summary_table = {}
    for pname, rows in all_receipts.items():
        tg_rows = [x for x in rows if x["corpus"] == "twingold"]
        rs_rows = [x for x in rows if x["corpus"] == "resolutions"]
        n_loaded = sum(1 for x in rows if x["loaded"])
        n_cert = sum(1 for x in rows if x["certified"])
        n_tg_cert = sum(1 for x in tg_rows if x["certified"])
        n_rs_cert = sum(1 for x in rs_rows if x["certified"])
        solved_names = [x["full_name"].split(".")[-1] for x in rows if x["certified"]]
        summary_table[pname] = {
            "n_total": len(rows),
            "n_loaded": n_loaded,
            "n_certified": n_cert,
            "cert_rate": round(n_cert / max(1, n_loaded), 4),
            "twingold_certified": f"{n_tg_cert}/{sum(1 for x in tg_rows if x['loaded'])}",
            "resolutions_certified": f"{n_rs_cert}/{sum(1 for x in rs_rows if x['loaded'])}",
            "mean_expansions_solved": round(
                float(np.mean([x["expansions"] for x in rows if x["certified"]])) if n_cert else 0.0, 2
            ),
            "certified_theorems": solved_names,
        }

    return {
        "n_twingold_val_tasks": len(tg_picked),
        "n_resolutions_val_tasks": len(rs_picked),
        "summary": summary_table,
        "receipts": all_receipts,
    }


def _instantiate_model(model_name: str) -> nn.Module:
    if model_name == "Flat-4L":
        return FlatDAGReasoner(d=64, heads=4, n_layers=4, head_rank=16)
    if model_name in ("LCGRT-v3B-Loop", "LCGRT-v4-Core"):
        return LCGRTv4DAGReasoner(d=96, heads=4, head_rank=16, exec_depth=16, init_mode="identity", use_carry=False)
    if model_name == "LCGRT-v4-Full":
        return LCGRTv4DAGReasoner(d=96, heads=4, head_rank=16, exec_depth=16, init_mode="identity", use_carry=True, d_carry=32)
    raise ValueError(f"Unknown model_name: {model_name}")


def _aggregate_two_seed_means(per_seed_results: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    agg_means: Dict[str, Any] = {}
    for mname, recs in per_seed_results.items():
        if not recs:
            continue

        def _mean(fn) -> float:
            return round(float(np.mean([fn(r) for r in recs])), 4)

        row: Dict[str, Any] = {
            "params": recs[0]["meta"]["params"],
            "fam_acc1": _mean(lambda r: r["val_K6"]["fam_acc1"]),
            "fam_acc2": _mean(lambda r: r["val_K6"]["fam_acc2"]),
            "prem_r1": _mean(lambda r: r["val_K6"]["prem_overall"]["r1"]),
            "prem_r3": _mean(lambda r: r["val_K6"]["prem_overall"]["r3"]),
            "prem_mrr": _mean(lambda r: r["val_K6"]["prem_overall"]["mrr"]),
            "infile_mrr": _mean(lambda r: r["val_K6"]["prem_infile"]["mrr"]),
            "cross_mrr": _mean(lambda r: r["val_K6"]["prem_cross"]["mrr"]),
            "deep_L16plus_mrr": _mean(lambda r: r["val_K6"]["prem_deep_L16plus"]["mrr"]),
            "late_steps_mrr": _mean(lambda r: r["val_K6"]["prem_late_steps_k1plus"]["mrr"]),
            "twingold_mrr": _mean(lambda r: r["val_K6"]["prem_twingold"]["mrr"]),
            "resolutions_mrr": _mean(lambda r: r["val_K6"]["prem_resolutions"]["mrr"]),
            "future_unlabeled_prob_gap": _mean(lambda r: r["val_K6"]["future_unlabeled_prob_gap"]),
            "lyap_mae": _mean(lambda r: r["val_K6"]["lyap_mae"]),
            "lyap_descent_rate": _mean(lambda r: r["val_K6"]["lyap_descent_rate"]),
        }
        if "val_K3" in recs[0]:
            row["K3_mrr"] = _mean(lambda r: r["val_K3"]["prem_overall"]["mrr"])
            row["K10_mrr"] = _mean(lambda r: r["val_K10"]["prem_overall"]["mrr"])
            row["ws_sigma1_max"] = round(max(r["meta"]["spectral"]["ws_sigma1"] for r in recs), 4)
            row["ws_sv_gt1_max"] = max(r["meta"]["spectral"]["ws_sv_gt1"] for r in recs)
        if "pcgrad_conflict_rate" in recs[0]["meta"]:
            row["pcgrad_mean_cos"] = _mean(lambda r: r["meta"]["pcgrad_mean_cos"])
            row["pcgrad_conflict_rate"] = _mean(lambda r: r["meta"]["pcgrad_conflict_rate"])
        if "val_K6_carry_zeroed" in recs[0]:
            row["carry_zeroed_mrr"] = _mean(lambda r: r["val_K6_carry_zeroed"]["prem_overall"]["mrr"])
            row["carry_zeroed_late_mrr"] = _mean(lambda r: r["val_K6_carry_zeroed"]["prem_late_steps_k1plus"]["mrr"])
            row["carry_decoy_delta_logit"] = _mean(lambda r: r["val_K6"]["carry_decoy_delta_logit"])
            row["carry_decoy_demote_rate"] = _mean(lambda r: r["val_K6"]["carry_decoy_demote_rate"])
            row["bot_prob_normal_mean"] = _mean(lambda r: r["val_K6"]["bot_prob_normal_mean"])
            row["bot_prob_deadend_mean"] = _mean(lambda r: r["val_K6"]["bot_prob_deadend_mean"])
        agg_means[mname] = row
    return agg_means


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Arm 3C LCGRT-v4 training & live Pantograph BFS runner.")
    ap.add_argument("--models", nargs="*", default=["Flat-4L", "LCGRT-v3B-Loop", "LCGRT-v4-Core", "LCGRT-v4-Full"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[17, 29])
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--ckpt-dir", default=None, help="Directory for saving/loading per-model checkpoints & JSON shards.")
    ap.add_argument("--skip-live", action="store_true", help="Run training & offline eval only (write shards to ckpt-dir).")
    ap.add_argument("--live-only", action="store_true", help="Load trained checkpoints/shards from ckpt-dir and run Phase 3 live Pantograph + merge summary.json.")
    args = ap.parse_args()

    torch.set_num_threads(max(1, int(args.threads)))
    t_start = time.perf_counter()

    pkg_dir = Path(__file__).resolve().parent
    gym_dir = pkg_dir.parent / "leandojo_gym"
    tg_json = gym_dir / "twingold_fqt_slice.json"
    rs_json = gym_dir / "resolutions_leaf_slice.json"
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else None
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    print("=== [Phase 0] Building Arm 3C Strictly Causal Proof-DAG Dataset ===", flush=True)
    ds = build_arm3c_dataset(tg_json, rs_json, max_steps_per_thm=10)
    print(json.dumps(ds["stats"], indent=2), flush=True)

    all_model_names = ["Flat-4L", "LCGRT-v3B-Loop", "LCGRT-v4-Core", "LCGRT-v4-Full"]
    per_seed_results: Dict[str, List[Dict[str, Any]]] = {m: [] for m in all_model_names}
    seed17_models: Dict[str, nn.Module] = {}

    if not args.live_only:
        print(f"\n=== [Phase 1 & 2] Training {args.models} x seeds={args.seeds} (threads={args.threads}, CPU FP32) ===", flush=True)
        for seed in args.seeds:
            for mname in args.models:
                print(f"\n--- Training {mname} (seed={seed}) ---", flush=True)
                if mname == "LCGRT-v4-Full":
                    model, meta = _train_carry_v4_model(ds["train_trajs"], seed=seed, epochs=10, traj_batch_size=48, max_unroll_steps=4)
                else:
                    model, meta = _train_step_model(mname, ds["train_steps"], ds["train_trajs"], seed=seed, epochs=10, batch_size=128)

                eval_k6 = evaluate_model_val(model, ds["val_steps"], ds["val_trajs"], K_eval=6, zero_carry=False)
                rec: Dict[str, Any] = {"meta": meta, "val_K6": eval_k6}

                if isinstance(model, LCGRTv4DAGReasoner):
                    rec["val_K3"] = evaluate_model_val(model, ds["val_steps"], ds["val_trajs"], K_eval=3, zero_carry=False)
                    rec["val_K10"] = evaluate_model_val(model, ds["val_steps"], ds["val_trajs"], K_eval=10, zero_carry=False)
                    if model.use_carry:
                        rec["val_K6_carry_zeroed"] = evaluate_model_val(model, ds["val_steps"], ds["val_trajs"], K_eval=6, zero_carry=True)
                    if seed == 17:
                        rec["audits"] = run_adaptive_and_dark_fiber_audits(model, ds["val_steps"])

                per_seed_results[mname].append(rec)
                if seed == 17:
                    seed17_models[mname] = model

                if ckpt_dir is not None:
                    safe_m = mname.replace("-", "_")
                    torch.save(model.state_dict(), ckpt_dir / f"{safe_m}_s{seed}.pt")
                    (ckpt_dir / f"{safe_m}_s{seed}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")

                print(
                    f"  [{mname} s{seed}] params={meta['params']} time={meta['train_elapsed_s']}s | "
                    f"Fam={eval_k6['fam_acc1']:.4f} Prem_MRR={eval_k6['prem_overall']['mrr']:.4f} "
                    f"INFILE={eval_k6['prem_infile']['mrr']:.4f} CROSS={eval_k6['prem_cross']['mrr']:.4f} "
                    f"DeepL16+={eval_k6['prem_deep_L16plus']['mrr']:.4f} LyapDesc={eval_k6['lyap_descent_rate']:.4f}",
                    flush=True,
                )

        if args.skip_live:
            print(f"\nShard training complete in {time.perf_counter() - t_start:.1f}s.", flush=True)
            return
    else:
        assert ckpt_dir is not None, "--live-only requires --ckpt-dir"
        for mname in all_model_names:
            safe_m = mname.replace("-", "_")
            for seed in args.seeds:
                shard_p = ckpt_dir / f"{safe_m}_s{seed}.json"
                if not shard_p.exists():
                    raise FileNotFoundError(f"Missing trained shard: {shard_p}")
                per_seed_results[mname].append(json.loads(shard_p.read_text(encoding="utf-8")))
            mdl = _instantiate_model(mname)
            mdl.load_state_dict(torch.load(ckpt_dir / f"{safe_m}_s17.pt", map_location="cpu", weights_only=True))
            mdl.eval()
            seed17_models[mname] = mdl

    agg_means = _aggregate_two_seed_means(per_seed_results)

    print("\n=== [Phase 3A] Live SafeKernelNegativeMiner on TwinGoldFqt dev_train (Lean v4.35.0) ===", flush=True)
    v4_full_s17 = seed17_models["LCGRT-v4-Full"]
    assert isinstance(v4_full_s17, LCGRTv4DAGReasoner)
    v4_mined, mine_report = _live_mine_and_finetune_v4(v4_full_s17, tg_json, ds["train_steps"])
    seed17_models["LCGRT-v4-Mined"] = v4_mined
    mined_val_k6 = evaluate_model_val(v4_mined, ds["val_steps"], ds["val_trajs"], K_eval=6, zero_carry=False)
    mine_report["post_mining_val_K6_mrr"] = mined_val_k6["prem_overall"]["mrr"]
    mine_report["post_mining_val_K6_fam_acc1"] = mined_val_k6["fam_acc1"]
    print(json.dumps(mine_report, indent=2), flush=True)

    print("\n=== [Phase 3B] Live Multi-Step Pantograph BFS + Standalone #print axioms on Held-Out dev_val ===", flush=True)
    live_bfs = run_live_heldout_bfs_benchmark(seed17_models, tg_json, rs_json)
    print(json.dumps(live_bfs["summary"], indent=2), flush=True)

    full_summary = {
        "schema": "lcgrt_v3.arm3c_twingold_v4.summary.v1",
        "evidence_tier": "development_only",
        "device": "cpu_fp32_0MiB_vram",
        "seeds": args.seeds,
        "total_elapsed_s": round(time.perf_counter() - t_start, 2),
        "dataset_stats": ds["stats"],
        "two_seed_means": agg_means,
        "per_seed_results": per_seed_results,
        "live_kernel_mining": mine_report,
        "live_heldout_bfs_summary": live_bfs["summary"],
    }

    (pkg_dir / "summary.json").write_text(json.dumps(full_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (pkg_dir / "live_bfs_receipts.json").write_text(json.dumps(live_bfs, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved summary.json & live_bfs_receipts.json (total_elapsed={full_summary['total_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()

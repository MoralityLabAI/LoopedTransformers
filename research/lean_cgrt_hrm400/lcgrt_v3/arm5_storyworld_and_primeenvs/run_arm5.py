"""Arm 5: Beyond Sudoku — Storyworld Gallery & PrimeEnvs Variable-Topology Benchmark Runner.

Evaluates all 6 tightly param-matched (~483k params, <1% spread) 2x2 + TRM models
across 3 independent seeds (`17, 29, 43`) on 5 genuinely non-Sudoku variable-topology arenas:
  1. `sw_tshg03_hypergame`     — GPTStoryworld TS-HG-03 7-Agent Epistemic Pointer-Graph Hypergame
                                 (R1..R5 `1..12` hops -> OOD `16, 24` hops + R4 `do_intervention` vs `matched_sham`)
  2. `sw_top20_gallery`        — GPTStoryworld Top-20 Visual Suite (14 Train Worlds -> 6 UNSEEN Held-Out Worlds)
  3. `prime_graph_pathfinding` — Prime `reasoning-core-env` Weighted Shortest Path (`N=6..8` -> OOD `N=12, 16` + full path rollout)
  4. `prime_rule_switching`    — Prime `reasoning-core-env` Mode-Switched Register DAG (`steps=6..8` -> OOD `14, 20`)
  5. `prime_belief_tracking`   — Prime `reasoning-core-env` Multi-Agent ToM w/ Traps (`modal=1` -> OOD `modal=2`)

Sweeps test-time depth out to 8x training depth:
  - 2x2 Looped models: `K in {8, 16, 32, 64}` (trained at `K=8`)
  - TRM-MLP models:    `T in {2, 4, 8, 16}`   (trained at `T=2`, `n_latent=4`, 10 layer calls/cycle)
with upfront clean interleaved GPU latency calibration (`ms/instance`), per-run resumable
`arm5_progress.json`, 2x2 factorial (`Graph x Stab`) decomposition, and direct contrast against
Arm 4B static-topology Sudoku.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from lcgrt_v3.arm4b_sudoku_2x2_ablation.run_arm4b import _best_under_budget, _interp_at_time, _mean_std
from .graph_encoders import (
    E_TYPES,
    F_NODE,
    L_MAX,
    encode_prime_belief_tracking,
    encode_prime_graph_pathfinding,
    encode_prime_rule_switching,
    encode_storyworld_gallery_instance,
    encode_tshg03_episode,
)
from .models import build_arm5_models


LOOP_DEPTHS_5: Tuple[int, ...] = (8, 16, 32, 64)
TRM_CYCLES_5: Tuple[int, ...] = (2, 4, 8, 16)

ARENA_SPECS: List[Dict[str, Any]] = [
    {
        "name": "sw_tshg03_hypergame",
        "family": "Storyworld Gallery",
        "readout_mode": "cls",
        "num_classes": 3,
        "id_split": "dev_r1_r5",
        "ood_splits": ["ood_16hop", "ood_24hop"],
        "primary_ood": "ood_24hop",
    },
    {
        "name": "sw_top20_gallery",
        "family": "Storyworld Gallery",
        "readout_mode": "cand",
        "num_classes": 1,
        "id_split": "id_val",
        "ood_splits": ["ood_unseen_shallow", "ood_unseen_deep", "ood_unseen_all"],
        "primary_ood": "ood_unseen_all",
    },
    {
        "name": "prime_graph_pathfinding",
        "family": "PrimeEnvs",
        "readout_mode": "cand",
        "num_classes": 1,
        "id_split": "id_val",
        "ood_splits": ["ood_n12", "ood_n16"],
        "primary_ood": "ood_n16",
    },
    {
        "name": "prime_rule_switching",
        "family": "PrimeEnvs",
        "readout_mode": "cls",
        "num_classes": 6,
        "id_split": "id_val",
        "ood_splits": ["ood_s14", "ood_s20"],
        "primary_ood": "ood_s20",
    },
    {
        "name": "prime_belief_tracking",
        "family": "PrimeEnvs",
        "readout_mode": "cand",
        "num_classes": 1,
        "id_split": "id_val",
        "ood_splits": ["ood_tom2"],
        "primary_ood": "ood_tom2",
    },
]


def _pack_split_tensors(encoded: List[Dict[str, Any]], readout_mode: str) -> Dict[str, Any]:
    x = torch.from_numpy(np.stack([e["x"] for e in encoded], axis=0))
    nm = torch.from_numpy(np.stack([e["node_mask"] for e in encoded], axis=0))
    eo = torch.from_numpy(np.stack([e["edge_onehot"] for e in encoded], axis=0))
    ne = torch.from_numpy(np.stack([e["edge_nonedge"] for e in encoded], axis=0))
    out: Dict[str, Any] = {
        "x": x,
        "node_mask": nm,
        "edge_onehot": eo,
        "edge_nonedge": ne,
        "n": len(encoded),
    }
    if readout_mode == "cls":
        out["readout_idx"] = torch.tensor([int(e["readout_idx"]) for e in encoded], dtype=torch.long)
        out["target"] = torch.tensor([int(e["target"]) for e in encoded], dtype=torch.long)
        if "rung" in encoded[0]:
            out["rungs"] = [e["rung"] for e in encoded]
    else:
        out["cand_mask"] = torch.from_numpy(np.stack([e["cand_mask"] for e in encoded], axis=0))
        out["target_dist"] = torch.from_numpy(np.stack([e["target_dist_vec"] for e in encoded], axis=0))
        if "reach_mask" in encoded[0]:
            out["reach_mask"] = torch.from_numpy(np.stack([e["reach_mask"] for e in encoded], axis=0))
    return out


def load_all_arenas(cache_dir: Path) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    tshg_raw = json.loads((cache_dir / "tshg03_hypergame_v1.json").read_text(encoding="utf-8"))
    gal_raw = json.loads((cache_dir / "storyworld_gallery_v1.json").read_text(encoding="utf-8"))
    prime_raw = json.loads((cache_dir / "primeenvs_v1.json").read_text(encoding="utf-8"))

    arenas: Dict[str, Dict[str, Any]] = {}

    # 1. TS-HG-03
    t_splits = {}
    for sk in ("train", "dev_r1_r5", "ood_16hop", "ood_24hop"):
        enc = [encode_tshg03_episode(r) for r in tshg_raw["splits"][sk]]
        t_splits[sk] = _pack_split_tensors(enc, "cls")
    # Causal triplets
    c_nom = _pack_split_tensors([encode_tshg03_episode(r["nominal"]) for r in tshg_raw["splits"]["dev_causal_r4"]], "cls")
    c_do = _pack_split_tensors([encode_tshg03_episode(r["do_intervention"]) for r in tshg_raw["splits"]["dev_causal_r4"]], "cls")
    c_sh = _pack_split_tensors([encode_tshg03_episode(r["matched_sham"]) for r in tshg_raw["splits"]["dev_causal_r4"]], "cls")
    t_splits["_causal_triplets"] = {"nominal": c_nom, "do_intervention": c_do, "matched_sham": c_sh}
    arenas["sw_tshg03_hypergame"] = t_splits

    # 2. Top-20 Storyworld Gallery
    g_splits = {}
    for sk in ("train", "id_val", "ood_unseen_shallow", "ood_unseen_deep", "ood_unseen_all"):
        enc = [encode_storyworld_gallery_instance(r) for r in gal_raw["splits"][sk]]
        g_splits[sk] = _pack_split_tensors(enc, "cand")
    arenas["sw_top20_gallery"] = g_splits

    # 3. PrimeEnv: graph_pathfinding
    gp_raw = prime_raw["arenas"]["prime_graph_pathfinding"]
    gp_splits: Dict[str, Any] = {}
    for sk in ("train", "id_val", "ood_n12", "ood_n16"):
        enc = [encode_prime_graph_pathfinding(r) for r in gp_raw[sk]]
        gp_splits[sk] = _pack_split_tensors(enc, "cand")
    gp_splits["_raw_eval"] = {sk: gp_raw[sk] for sk in ("id_val", "ood_n12", "ood_n16")}
    arenas["prime_graph_pathfinding"] = gp_splits

    # 4. PrimeEnv: rule_switching
    rs_raw = prime_raw["arenas"]["prime_rule_switching"]
    rs_splits = {}
    for sk in ("train", "id_val", "ood_s14", "ood_s20"):
        enc = [encode_prime_rule_switching(r) for r in rs_raw[sk]]
        rs_splits[sk] = _pack_split_tensors(enc, "cls")
    arenas["prime_rule_switching"] = rs_splits

    # 5. PrimeEnv: belief_tracking
    bt_raw = prime_raw["arenas"]["prime_belief_tracking"]
    bt_splits = {}
    for sk in ("train", "id_val", "ood_tom2"):
        enc = [encode_prime_belief_tracking(r) for r in bt_raw[sk]]
        bt_splits[sk] = _pack_split_tensors(enc, "cand")
    arenas["prime_belief_tracking"] = bt_splits

    meta = {
        "tshg03_shortcuts_pct": tshg_raw["shortcut_baselines_pct"],
        "gallery_train_worlds": gal_raw["train_worlds"],
        "gallery_held_out_worlds": gal_raw["held_out_worlds"],
        "gallery_per_world_counts": gal_raw["per_world_counts"],
        "primeenvs_source": prime_raw["source"],
        "split_sizes": {
            aname: {sk: sv["n"] for sk, sv in sp.items() if not sk.startswith("_")}
            for aname, sp in arenas.items()
        },
    }
    return arenas, meta


def _compute_loss(
    logits: torch.Tensor,
    readout_mode: str,
    batch: Dict[str, torch.Tensor],
) -> torch.Tensor:
    if readout_mode == "cls":
        return F.cross_entropy(logits.float(), batch["target"])
    # Masked candidate distribution cross-entropy
    cm = batch["cand_mask"]
    masked_lg = logits.float().masked_fill(~cm, -1e9)
    log_p = F.log_softmax(masked_lg, dim=-1)
    tgt = batch["target_dist"].float()
    loss = -(tgt * log_p.clamp(min=-50.0)).sum(dim=-1)
    return loss.mean()


def _train_arm5_model(
    model: torch.nn.Module,
    kind: str,
    readout_mode: str,
    train_pack: Dict[str, Any],
    *,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
    use_bf16: bool,
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.to(device)
    ema_m = copy.deepcopy(model).eval()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, betas=(0.9, 0.95))
    n_tr = train_pack["n"]
    # Move entire compact split (~1800 rows) to GPU once for max throughput (< 40 MB!)
    gpu_tr = {
        k: v.to(device)
        for k, v in train_pack.items()
        if isinstance(v, torch.Tensor)
    }

    t0 = time.perf_counter()
    last_loss = 0.0
    model.train()
    for step in range(1, steps + 1):
        # Cosine schedule w/ 8% warmup
        if step <= max(1, int(0.08 * steps)):
            cur_lr = lr * step / max(1, int(0.08 * steps))
        else:
            prog = (step - int(0.08 * steps)) / max(1, steps - int(0.08 * steps))
            cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        idx = torch.randint(0, n_tr, (batch_size,), device=device)
        bx = gpu_tr["x"][idx]
        bnm = gpu_tr["node_mask"][idx]
        beo = gpu_tr["edge_onehot"][idx]
        bne = gpu_tr["edge_nonedge"][idx]
        bridx = gpu_tr["readout_idx"][idx] if readout_mode == "cls" else None
        batch_t = {
            k: gpu_tr[k][idx]
            for k in (("target",) if readout_mode == "cls" else ("cand_mask", "target_dist"))
        }

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            if kind == "loop2x2":
                out = model(bx, bnm, beo, bne, bridx, K=8, collect_depths=(4, 8))
                loss = 0.3 * _compute_loss(out["depth_logits"][4], readout_mode, batch_t) + 0.7 * _compute_loss(
                    out["depth_logits"][8], readout_mode, batch_t
                )
            else:
                out = model(bx, bnm, beo, bne, bridx, T_cycles=2, collect_cycles=(1, 2))
                loss = 0.3 * _compute_loss(out["cycle_logits"][1], readout_mode, batch_t) + 0.7 * _compute_loss(
                    out["cycle_logits"][2], readout_mode, batch_t
                )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if hasattr(model, "enforce_stability"):
            model.enforce_stability(max_sigma=0.92)

        with torch.no_grad():
            decay = min(0.99, (1.0 + step) / (10.0 + step))
            for ep, mp in zip(ema_m.parameters(), model.parameters()):
                ep.mul_(decay).add_(mp, alpha=1.0 - decay)
        last_loss = float(loss.item())

    return ema_m, {"train_s": round(time.perf_counter() - t0, 2), "final_loss": round(last_loss, 4)}


@torch.inference_mode()
def _eval_split(
    model: torch.nn.Module,
    kind: str,
    readout_mode: str,
    split_pack: Dict[str, Any],
    depth_val: int,
    *,
    device: torch.device,
    use_bf16: bool,
) -> Dict[str, Any]:
    model.eval()
    n = split_pack["n"]
    bs = 128
    kw = {"K": depth_val, "return_trace": True} if kind == "loop2x2" else {"T_cycles": depth_val, "return_trace": True}

    preds_all: List[torch.Tensor] = []
    fin_all: List[torch.Tensor] = []
    norms: List[float] = []

    for i in range(0, n, bs):
        bx = split_pack["x"][i : i + bs].to(device)
        bnm = split_pack["node_mask"][i : i + bs].to(device)
        beo = split_pack["edge_onehot"][i : i + bs].to(device)
        bne = split_pack["edge_nonedge"][i : i + bs].to(device)
        bridx = split_pack["readout_idx"][i : i + bs].to(device) if readout_mode == "cls" else None

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(bx, bnm, beo, bne, bridx, **kw)
        lg = out["logits"].float()
        if readout_mode == "cls":
            is_fin = torch.isfinite(lg).all(dim=-1)
            pr = lg.argmax(dim=-1)
        else:
            cm = split_pack["cand_mask"][i : i + bs].to(device)
            is_fin = torch.isfinite(lg).all(dim=-1)
            pr = lg.masked_fill(~cm, -1e9).argmax(dim=-1)
        preds_all.append(pr.cpu())
        fin_all.append(is_fin.cpu())
        if out.get("state_norms"):
            norms.append(float(out["state_norms"][-1]))

    preds = torch.cat(preds_all, dim=0)
    fin = torch.cat(fin_all, dim=0)

    res: Dict[str, Any] = {
        "n": n,
        "depth": int(depth_val),
        "layer_calls": int(depth_val) if kind == "loop2x2" else int(depth_val * 10),
        "nonfinite_n": int((~fin).sum().item()),
        "final_state_norm": (
            "inf"
            if any(not math.isfinite(v) for v in norms)
            else round(float(statistics.mean(norms)), 3)
        ),
    }

    if readout_mode == "cls":
        tgt = split_pack["target"]
        ok = (preds == tgt) & fin
        res["acc_pct"] = round(100.0 * ok.float().mean().item(), 2)
        if "rungs" in split_pack:
            rungs = split_pack["rungs"]
            r5_idx = [i for i, rg in enumerate(rungs) if rg == "R5_multihop_hyperedge_cascade"]
            if r5_idx:
                r5_ok = ok[r5_idx]
                res["r5_acc_pct"] = round(100.0 * r5_ok.float().mean().item(), 2)
                # Abstention F1 / recall on class 2
                r5_t = tgt[r5_idx]
                r5_p = preds[r5_idx]
                ab_t = r5_t == 2
                ab_p = r5_p == 2
                tp = int((ab_t & ab_p).sum().item())
                res["r5_abstain_recall_pct"] = round(100.0 * tp / max(1, int(ab_t.sum().item())), 2)
    else:
        tgt_d = split_pack["target_dist"]
        b_idx = torch.arange(n)
        ok = (tgt_d[b_idx, preds] > 0.0) & fin
        res["acc_pct"] = round(100.0 * ok.float().mean().item(), 2)
        if "reach_mask" in split_pack:
            rm = split_pack["reach_mask"]
            rch = rm[b_idx, preds] & fin
            res["reach_target_pct"] = round(100.0 * rch.float().mean().item(), 2)

    return res


@torch.inference_mode()
def _eval_tshg03_causal(
    model: torch.nn.Module,
    kind: str,
    triplets: Dict[str, Any],
    depth_val: int,
    *,
    device: torch.device,
    use_bf16: bool,
) -> Dict[str, float]:
    """Measure true R4 `do_intervention` causal flip rate vs `matched_sham` invariance."""
    model.eval()
    kw = {"K": depth_val} if kind == "loop2x2" else {"T_cycles": depth_val}

    def _preds(pk: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            lg = model(
                pk["x"].to(device),
                pk["node_mask"].to(device),
                pk["edge_onehot"].to(device),
                pk["edge_nonedge"].to(device),
                pk["readout_idx"].to(device),
                **kw,
            )["logits"].float()
        return lg.argmax(dim=-1).cpu(), torch.isfinite(lg).all(dim=-1).cpu()

    p_nom, f_nom = _preds(triplets["nominal"])
    p_do, f_do = _preds(triplets["do_intervention"])
    p_sh, f_sh = _preds(triplets["matched_sham"])
    t_nom = triplets["nominal"]["target"]
    t_do = triplets["do_intervention"]["target"]
    fin_all = f_nom & f_do & f_sh

    # Episodes where oracle action genuinely flips under do_intervention
    oracle_flips = (t_nom != t_do)
    do_flipped = ((p_nom != p_do) & fin_all)[oracle_flips]
    sham_inv = ((p_nom == p_sh) & fin_all)
    do_flip_pct = round(100.0 * do_flipped.float().mean().item(), 2) if oracle_flips.any() else 0.0
    sham_inv_pct = round(100.0 * sham_inv.float().mean().item(), 2)
    return {
        "do_flip_pct": do_flip_pct,
        "sham_invariance_pct": sham_inv_pct,
        "causal_selectivity_pp": round(do_flip_pct - (100.0 - sham_inv_pct), 2),
    }


@torch.inference_mode()
def _eval_graph_pathfinding_rollout(
    model: torch.nn.Module,
    kind: str,
    raw_rows: List[Dict[str, Any]],
    depth_val: int,
    *,
    device: torch.device,
    use_bf16: bool,
    max_eval: int = 120,
) -> Dict[str, float]:
    """Autoregressive full start->end shortest-path rollout verified against exact optimal cost."""
    model.eval()
    kw = {"K": depth_val} if kind == "loop2x2" else {"T_cycles": depth_val}
    subset = raw_rows[:max_eval]
    n_reach = 0
    n_opt = 0

    for row in subset:
        edge_cost = {(int(u), int(v)): int(w) for u, v, w in row["edges"]}
        cur = int(row["start_node"])
        end = int(row["end_node"])
        visited = {cur}
        tot_cost = 0
        ok_reach = False

        for _ in range(int(row["num_nodes"])):
            if cur == end:
                ok_reach = True
                break
            enc = encode_prime_graph_pathfinding(row, cur_node=cur)
            if not enc["slot_to_node"]:
                break
            bx = torch.from_numpy(enc["x"]).unsqueeze(0).to(device)
            bnm = torch.from_numpy(enc["node_mask"]).unsqueeze(0).to(device)
            beo = torch.from_numpy(enc["edge_onehot"]).unsqueeze(0).to(device)
            bne = torch.from_numpy(enc["edge_nonedge"]).unsqueeze(0).to(device)
            cm = torch.from_numpy(enc["cand_mask"]).unsqueeze(0).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                lg = model(bx, bnm, beo, bne, None, **kw)["logits"].float()
            if not torch.isfinite(lg).all():
                break
            slot = int(lg.masked_fill(~cm, -1e9).argmax(dim=-1).item())
            nxt = enc["slot_to_node"].get(slot)
            if nxt is None or nxt in visited or (cur, nxt) not in edge_cost:
                break
            tot_cost += edge_cost[(cur, nxt)]
            cur = nxt
            visited.add(cur)

        if cur == end:
            ok_reach = True
        if ok_reach:
            n_reach += 1
            if tot_cost == int(row["optimal_cost"]):
                n_opt += 1

    denom = max(1, len(subset))
    return {
        "n_rollout": len(subset),
        "full_path_reach_pct": round(100.0 * n_reach / denom, 2),
        "full_path_optimal_pct": round(100.0 * n_opt / denom, 2),
    }


@torch.inference_mode()
def _calibrate_interleaved_latency(
    bench_pack: Dict[str, Any],
    *,
    device: torch.device,
    use_bf16: bool,
    n_rounds: int = 9,
) -> Dict[str, Dict[str, Any]]:
    specs = build_arm5_models(readout_mode="cls", num_classes=6)
    models = {name: (fn().to(device).eval(), kind) for name, fn, kind in specs}
    B = min(64, bench_pack["n"])
    bx = bench_pack["x"][:B].to(device)
    bnm = bench_pack["node_mask"][:B].to(device)
    beo = bench_pack["edge_onehot"][:B].to(device)
    bne = bench_pack["edge_nonedge"][:B].to(device)
    bridx = bench_pack["readout_idx"][:B].to(device)

    for _, (m, kind) in models.items():
        kw = {"K": 8} if kind == "loop2x2" else {"T_cycles": 2}
        for _ in range(4):
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                _ = m(bx, bnm, beo, bne, bridx, **kw)
    if device.type == "cuda":
        torch.cuda.synchronize()

    samples: Dict[str, Dict[str, List[float]]] = {
        name: {str(d): [] for d in (LOOP_DEPTHS_5 if kind == "loop2x2" else TRM_CYCLES_5)}
        for name, _, kind in specs
    }
    for _ in range(n_rounds):
        for name, (m, kind) in models.items():
            depths = LOOP_DEPTHS_5 if kind == "loop2x2" else TRM_CYCLES_5
            for dv in depths:
                kw = {"K": dv} if kind == "loop2x2" else {"T_cycles": dv}
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    _ = m(bx, bnm, beo, bne, bridx, **kw)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                samples[name][str(dv)].append((time.perf_counter() - t0) * 1000.0)

    out: Dict[str, Dict[str, Any]] = {}
    for name, _, kind in specs:
        depths = LOOP_DEPTHS_5 if kind == "loop2x2" else TRM_CYCLES_5
        out[name] = {}
        for dv in depths:
            med = float(statistics.median(samples[name][str(dv)]))
            out[name][str(dv)] = {
                "batch_size": int(B),
                "batch_median_ms": round(med, 3),
                "ms_per_instance": round(med / max(1, B), 4),
            }
        pts = ", ".join(f"d={dv}:{out[name][str(dv)]['ms_per_instance']:.3f}ms" for dv in depths)
        print(f"[arm5-lat] {name:18s} | {pts}", flush=True)

    del models
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def _compute_2x2_factorial(
    agg_arena: Dict[str, Any], split_name: str, loop_depth: str = "64", trm_depth: str = "16"
) -> Dict[str, float]:
    def _v(mname: str, dk: str) -> float:
        return float(agg_arena[mname]["by_split"][split_name][dk]["acc_pct"]["mean"])

    g0s0 = _v("G0_S0_Dense_PreLN", loop_depth)
    g1s0 = _v("G1_S0_Graph_PreLN", loop_depth)
    g0s1 = _v("G0_S1_Dense_Stab", loop_depth)
    g1s1 = _v("G1_S1_Graph_Stab", loop_depth)
    trm_b = _v("TRM_MLP_Base", trm_depth)
    trm_s = _v("TRM_MLP_Stab", trm_depth)

    dg_s0 = g1s0 - g0s0
    dg_s1 = g1s1 - g0s1
    ds_g0 = g0s1 - g0s0
    ds_g1 = g1s1 - g1s0
    return {
        "G0_S0": round(g0s0, 2),
        "G1_S0": round(g1s0, 2),
        "G0_S1": round(g0s1, 2),
        "G1_S1": round(g1s1, 2),
        "TRM_Base": round(trm_b, 2),
        "TRM_Stab": round(trm_s, 2),
        "delta_graph_at_S0_pp": round(dg_s0, 2),
        "delta_graph_at_S1_pp": round(dg_s1, 2),
        "delta_stab_at_G0_pp": round(ds_g0, 2),
        "delta_stab_at_G1_pp": round(ds_g1, 2),
        "delta_stab_TRM_pp": round(trm_s - trm_b, 2),
        "interaction_graph_x_stab_pp": round(dg_s1 - dg_s0, 2),
        "G1_S1_minus_TRM_Stab_pp": round(g1s1 - trm_s, 2),
        "G0_S1_minus_TRM_Stab_pp": round(g0s1 - trm_s, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Arm 5: Storyworld Gallery & PrimeEnvs Variable-Topology Benchmark")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seeds", type=str, default="17,29,43")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--recalibrate-only", action="store_true")
    args = ap.parse_args()

    if args.fast:
        args.steps = 40
        args.batch_size = 32
        args.seeds = "17"

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    out_dir = Path(__file__).resolve().parent
    cache_dir = Path(
        os.environ.get(
            "LCGRT_ARM5_CACHE_DIR",
            str(Path.home() / ".gemini" / "antigravity" / "scratch" / "lcgrt_arm5_cache"),
        )
    )
    arenas, data_meta = load_all_arenas(cache_dir)

    if args.recalibrate_only:
        sum_p = out_dir / "summary.json"
        summary = json.loads(sum_p.read_text(encoding="utf-8"))
        clean_lat = _calibrate_interleaved_latency(
            arenas["prime_rule_switching"]["id_val"], device=device, use_bf16=use_bf16, n_rounds=9
        )
        summary["clean_latency_by_model"] = clean_lat
        for an_rec in summary["aggregate_3seed"].values():
            for mn, m_rec in an_rec.items():
                for sp_rec in m_rec["by_split"].values():
                    for dk, d_rec in sp_rec.items():
                        d_rec["ms_per_instance"] = clean_lat[mn][dk]["ms_per_instance"]
        anchors = {f"t_K{dk}": clean_lat["G1_S1_Graph_Stab"][dk]["ms_per_instance"] for dk in ("16", "32", "64")}
        tm_all: Dict[str, Any] = {"anchor_ms_per_instance": anchors, "by_arena": {}}
        seeds_r = summary["config"]["seeds"]
        for spec in ARENA_SPECS:
            an = spec["name"]
            sp_ood = spec["primary_ood"]
            tm_all["by_arena"][an] = {}
            for tl, tb in anchors.items():
                row_t: Dict[str, Any] = {"budget_ms_per_instance": tb, "models": {}}
                for mname, _, kind in build_arm5_models(readout_mode=spec["readout_mode"], num_classes=spec["num_classes"]):
                    depths = [str(d) for d in (LOOP_DEPTHS_5 if kind == "loop2x2" else TRM_CYCLES_5)]
                    si: List[float] = []
                    ss: List[float] = []
                    for s in seeds_r:
                        pts = [
                            (
                                clean_lat[mname][dk]["ms_per_instance"],
                                float(summary["per_arena"][an]["per_seed"][str(s)][mname]["eval"][sp_ood][dk]["acc_pct"]),
                            )
                            for dk in depths
                        ]
                        vi = _interp_at_time(pts, tb)
                        vs = _best_under_budget(pts, tb)
                        if vi is not None:
                            si.append(vi)
                        if vs is not None:
                            ss.append(vs)
                    row_t["models"][mname] = {
                        "interp_acc_pct": _mean_std(si) if si else None,
                        "best_le_budget_acc_pct": _mean_std(ss) if ss else None,
                    }
                tm_all["by_arena"][an][tl] = row_t
        summary["time_matched_primary_ood"] = tm_all
        sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("[arm5] Clean latency recalibrated -> summary.json", flush=True)
        return

    print(
        f"[arm5] Device={device} (bf16={use_bf16}) | seeds={seeds} | steps={args.steps} | B={args.batch_size}",
        flush=True,
    )
    print(f"[arm5] Split sizes: {json.dumps(data_meta['split_sizes'])}", flush=True)

    clean_lat = _calibrate_interleaved_latency(
        arenas["prime_rule_switching"]["id_val"],
        device=device,
        use_bf16=use_bf16,
        n_rounds=(3 if args.fast else 9),
    )

    prog_p = out_dir / "arm5_progress.json"
    per_arena: Dict[str, Any] = {}
    if prog_p.exists() and not args.no_resume and not args.fast:
        try:
            per_arena = json.loads(prog_p.read_text(encoding="utf-8")).get("per_arena", {})
            done = sum(len(m) for a in per_arena.values() for m in a.get("per_seed", {}).values())
            print(f"[arm5] Resuming from arm5_progress.json ({done} completed runs)", flush=True)
        except Exception as exc:
            print(f"[arm5] Ignoring corrupt progress file ({exc})", flush=True)

    t0_all = time.perf_counter()
    param_counts_by_mode: Dict[str, Dict[str, int]] = {}
    for rm, nc in [("cls", 3), ("cls", 6), ("cand", 1)]:
        param_counts_by_mode[f"{rm}_{nc}"] = {
            nm: fn().count_params() for nm, fn, _ in build_arm5_models(readout_mode=rm, num_classes=nc)
        }

    for spec in ARENA_SPECS:
        aname = spec["name"]
        rm = spec["readout_mode"]
        nc = spec["num_classes"]
        eval_splits = [spec["id_split"]] + list(spec["ood_splits"])
        m_specs = build_arm5_models(readout_mode=rm, num_classes=nc)

        arena_rec = per_arena.setdefault(aname, {"per_seed": {}})
        print(f"\n==================== ARM 5 ARENA: {aname} ({spec['family']}) ====================", flush=True)

        for seed in seeds:
            skey = str(seed)
            seed_rec = arena_rec["per_seed"].setdefault(skey, {})
            for mname, factory, kind in m_specs:
                if mname in seed_rec:
                    print(f"  ==> [{aname:24s} | {mname:18s} s{seed}] SKIP (cached)", flush=True)
                    continue
                model = factory()
                ema_m, tr_meta = _train_arm5_model(
                    model,
                    kind,
                    rm,
                    arenas[aname]["train"],
                    steps=args.steps,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    seed=seed,
                    device=device,
                    use_bf16=use_bf16,
                )
                depths = LOOP_DEPTHS_5 if kind == "loop2x2" else TRM_CYCLES_5
                eval_out: Dict[str, Dict[str, Any]] = {sk: {} for sk in eval_splits}
                for dv in depths:
                    ms_i = clean_lat[mname][str(dv)]["ms_per_instance"]
                    for sk in eval_splits:
                        ev = _eval_split(
                            ema_m, kind, rm, arenas[aname][sk], dv, device=device, use_bf16=use_bf16
                        )
                        ev["ms_per_instance"] = ms_i
                        eval_out[sk][str(dv)] = ev

                extra_eval: Dict[str, Any] = {}
                d_top = 64 if kind == "loop2x2" else 16
                if aname == "sw_tshg03_hypergame":
                    extra_eval["causal_r4_top_depth"] = _eval_tshg03_causal(
                        ema_m, kind, arenas[aname]["_causal_triplets"], d_top, device=device, use_bf16=use_bf16
                    )
                elif aname == "prime_graph_pathfinding":
                    extra_eval["full_path_rollout_top_depth"] = {
                        sk: _eval_graph_pathfinding_rollout(
                            ema_m,
                            kind,
                            arenas[aname]["_raw_eval"][sk],
                            d_top,
                            device=device,
                            use_bf16=use_bf16,
                            max_eval=(25 if args.fast else 120),
                        )
                        for sk in ("id_val", "ood_n12", "ood_n16")
                    }

                spec_aud = ema_m.spectral_audit() if hasattr(ema_m, "spectral_audit") else {"has_adapter": False}
                seed_rec[mname] = {
                    "params": model.count_params(),
                    "kind": kind,
                    "train": tr_meta,
                    "spectral": spec_aud,
                    "eval": eval_out,
                    "extra": extra_eval,
                }
                dk_tr = "8" if kind == "loop2x2" else "2"
                dk_top = str(d_top)
                sp_id = spec["id_split"]
                sp_ood = spec["primary_ood"]
                print(
                    f"  ==> [{aname:24s} | {mname:18s} s{seed}] "
                    f"ID@tr={eval_out[sp_id][dk_tr]['acc_pct']:5.1f}% "
                    f"ID@8x={eval_out[sp_id][dk_top]['acc_pct']:5.1f}% | "
                    f"OOD({sp_ood})@tr={eval_out[sp_ood][dk_tr]['acc_pct']:5.1f}% "
                    f"@8x={eval_out[sp_ood][dk_top]['acc_pct']:5.1f}% "
                    f"norm={eval_out[sp_ood][dk_top]['final_state_norm']} ({tr_meta['train_s']:.1f}s)",
                    flush=True,
                )
                del model, ema_m
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                if not args.fast:
                    prog_p.write_text(json.dumps({"per_arena": per_arena}, indent=2), encoding="utf-8")

    # Aggregate 3-seed means +/- std + 2x2 factorial + time-matched primary OOD
    agg_all: Dict[str, Any] = {}
    factorial_all: Dict[str, Any] = {}
    anchors = {f"t_K{dk}": clean_lat["G1_S1_Graph_Stab"][dk]["ms_per_instance"] for dk in ("16", "32", "64")}
    tm_all: Dict[str, Any] = {"anchor_ms_per_instance": anchors, "by_arena": {}}

    for spec in ARENA_SPECS:
        aname = spec["name"]
        eval_splits = [spec["id_split"]] + list(spec["ood_splits"])
        m_specs = build_arm5_models(readout_mode=spec["readout_mode"], num_classes=spec["num_classes"])
        agg_a: Dict[str, Any] = {}

        for mname, _, kind in m_specs:
            depths = [str(d) for d in (LOOP_DEPTHS_5 if kind == "loop2x2" else TRM_CYCLES_5)]
            srows = [per_arena[aname]["per_seed"][str(s)][mname] for s in seeds]
            agg_a[mname] = {"params": srows[0]["params"], "kind": kind, "by_split": {}, "extra": {}}
            for sk in eval_splits:
                agg_a[mname]["by_split"][sk] = {}
                for dk in depths:
                    rd = [r["eval"][sk][dk] for r in srows]
                    norms = [r["final_state_norm"] for r in rd]
                    norm_s: Any = (
                        "inf"
                        if any(x == "inf" or (isinstance(x, (int, float)) and not math.isfinite(x)) for x in norms)
                        else round(statistics.mean(float(x) for x in norms), 3)
                    )
                    entry: Dict[str, Any] = {
                        "layer_calls": rd[0]["layer_calls"],
                        "ms_per_instance": clean_lat[mname][dk]["ms_per_instance"],
                        "acc_pct": _mean_std([float(r["acc_pct"]) for r in rd]),
                        "final_state_norm": norm_s,
                    }
                    if "r5_acc_pct" in rd[0]:
                        entry["r5_acc_pct"] = _mean_std([float(r["r5_acc_pct"]) for r in rd])
                        entry["r5_abstain_recall_pct"] = _mean_std([float(r["r5_abstain_recall_pct"]) for r in rd])
                    if "reach_target_pct" in rd[0]:
                        entry["reach_target_pct"] = _mean_std([float(r["reach_target_pct"]) for r in rd])
                    agg_a[mname]["by_split"][sk][dk] = entry

            if aname == "sw_tshg03_hypergame":
                agg_a[mname]["extra"]["causal_r4_top_depth"] = {
                    k: _mean_std([float(r["extra"]["causal_r4_top_depth"][k]) for r in srows])
                    for k in ("do_flip_pct", "sham_invariance_pct", "causal_selectivity_pp")
                }
            elif aname == "prime_graph_pathfinding":
                agg_a[mname]["extra"]["full_path_rollout_top_depth"] = {
                    sk: {
                        k: _mean_std([float(r["extra"]["full_path_rollout_top_depth"][sk][k]) for r in srows])
                        for k in ("full_path_reach_pct", "full_path_optimal_pct")
                    }
                    for sk in ("id_val", "ood_n12", "ood_n16")
                }

        agg_all[aname] = agg_a
        factorial_all[aname] = {
            "id": _compute_2x2_factorial(agg_a, spec["id_split"]),
            "primary_ood": _compute_2x2_factorial(agg_a, spec["primary_ood"]),
        }

        sp_ood = spec["primary_ood"]
        tm_all["by_arena"][aname] = {}
        for tl, tb in anchors.items():
            row_t: Dict[str, Any] = {"budget_ms_per_instance": tb, "models": {}}
            for mname, _, kind in m_specs:
                depths = [str(d) for d in (LOOP_DEPTHS_5 if kind == "loop2x2" else TRM_CYCLES_5)]
                si: List[float] = []
                ss: List[float] = []
                for s in seeds:
                    pts = [
                        (
                            clean_lat[mname][dk]["ms_per_instance"],
                            float(per_arena[aname]["per_seed"][str(s)][mname]["eval"][sp_ood][dk]["acc_pct"]),
                        )
                        for dk in depths
                    ]
                    vi = _interp_at_time(pts, tb)
                    vs = _best_under_budget(pts, tb)
                    if vi is not None:
                        si.append(vi)
                    if vs is not None:
                        ss.append(vs)
                row_t["models"][mname] = {
                    "interp_acc_pct": _mean_std(si) if si else None,
                    "best_le_budget_acc_pct": _mean_std(ss) if ss else None,
                }
            tm_all["by_arena"][aname][tl] = row_t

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
        "param_counts_by_mode": param_counts_by_mode,
        "dataset_meta": data_meta,
        "clean_latency_by_model": clean_lat,
        "aggregate_3seed": agg_all,
        "factorial_2x2_at_8x_depth": factorial_all,
        "time_matched_primary_ood": tm_all,
        "per_arena": per_arena,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if prog_p.exists() and not args.fast:
        prog_p.unlink()
    print(f"\n[arm5] DONE in {summary['config']['total_elapsed_s']}s -> summary.json", flush=True)


if __name__ == "__main__":
    main()

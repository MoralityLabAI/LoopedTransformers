"""Phase F (LT-RLENS-01): BPD causal transfer mediation gym on frozen LoopedChase checkpoints.

Constructs matched degree-preserving donor/recipient permutation-graph pairs:
  - changed_answer: degree-preserving 2-edge swap alters hop-1 and terminal answer
  - same_answer_diff_intermediate: conjugate transposition (v1, w) alters hop-1 while preserving terminal answer
  - irrelevant_edge: degree-preserving 2-edge swap off the start->answer path (neither changes)
  - wrong_donor: unrelated permutation graph donor (norm-matched wrong direction control)
  - ab_swap: bidirectional B->A and A->B label-swap semantic consistency on changed_answer pairs

Compares equal-rank R-lens, J-lens, logit-lens, and deterministic random subspaces
(both raw orthogonal projection Q Q^T Delta and equal-dose norm-matched projection),
against full cursor and full residual replacement ceilings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from research_gym.scripts.loopscope_toy import make_batch
from research_gym.scripts.rlens3050 import dump, sha
from research_gym.scripts.rlens3050_eval_ext import fit_with_diagnostics, make_roots_ext, nvidia_smi_mem_mib
from research_gym.scripts.rlens3050_models import load_chase_checkpoint, trace_any


def perm_to_tokens(perm: list[int], order: list[int], start: int, depth_token: int | None) -> tuple[torch.Tensor, list[int]]:
    n = len(perm)
    edges = []
    for s in order:
        edges.extend([s, perm[s]])
    parts = edges + ([n + depth_token] if depth_token is not None else []) + [start]
    hops = []
    cur = start
    for _ in range(max(n, 16)):
        cur = perm[cur]
        hops.append(cur)
    return torch.tensor([parts], dtype=torch.long), hops


def path_nodes(perm: list[int], start: int, k: int) -> list[int]:
    nodes = [start]
    cur = start
    for _ in range(k):
        cur = perm[cur]
        nodes.append(cur)
    return nodes


def build_matched_worlds(n_nodes: int, k: int, fixed_depth: bool, root_base: int, count: int, seen: set) -> list[dict]:
    """Generate `count` independent recipient worlds, each with matched donor/control variants."""
    worlds = []
    seed = root_base
    depth_tok = None if fixed_depth else k
    while len(worlds) < count:
        seed += 1
        g = torch.Generator().manual_seed(seed)
        perm = torch.rand(n_nodes, generator=g).argsort().tolist()
        order = torch.rand(n_nodes, generator=g).argsort().tolist()
        start = int(torch.randint(0, n_nodes, (), generator=g))

        # Deduplicate recipient graph by sorted edges
        edges_key = hashlib.sha256(json.dumps(sorted([s, perm[s]] for s in range(n_nodes))).encode()).hexdigest()
        if edges_key in seen:
            continue

        path = path_nodes(perm, start, k)  # [v0, v1, ..., v_k]
        v0, v1, vk = path[0], path[1], path[k]
        if v1 == v0 or v1 == vk:
            continue

        # 1. changed_answer: swap destinations of v0 and some u != v0 so hop-1 and hop-k both change
        changed_perm = None
        for u in range(n_nodes):
            if u == v0:
                continue
            cand = list(perm)
            cand[v0], cand[u] = cand[u], cand[v0]
            c_path = path_nodes(cand, start, k)
            if c_path[1] != v1 and c_path[k] != vk:
                changed_perm = cand
                changed_path = c_path
                break
        if changed_perm is None:
            continue

        # 2. same_answer_diff_intermediate: conjugate perm by (v1, w) for off-path w
        # Preserves degree=1 everywhere and cycle structure; swaps v1 <-> w so hop-1 becomes w,
        # while hop-k stays vk whenever v1 != vk and w not on path!
        off_path = [u for u in range(n_nodes) if u not in set(path)]
        same_ans_perm = None
        for w in off_path:
            # Ensure v1 is not visited again at step k (already ensured since v1 != vk)
            tau = list(range(n_nodes))
            tau[v1], tau[w] = w, v1
            cand = [tau[perm[tau[u]]] for u in range(n_nodes)]
            s_path = path_nodes(cand, start, k)
            if s_path[1] != v1 and s_path[k] == vk:
                same_ans_perm = cand
                same_ans_path = s_path
                break
        if same_ans_perm is None:
            continue

        # 3. irrelevant_edge: swap destinations of two off-path nodes a, b not in path[:k]
        off_src = [u for u in range(n_nodes) if u not in set(path[:-1])]
        irrel_perm = None
        if len(off_src) >= 2:
            a, b = off_src[0], off_src[1]
            cand = list(perm)
            cand[a], cand[b] = cand[b], cand[a]
            i_path = path_nodes(cand, start, k)
            if i_path[1] == v1 and i_path[k] == vk:
                irrel_perm = cand
        if irrel_perm is None:
            continue

        # 4. wrong_donor: fresh independent permutation with distinct hop-1 and distinct hop-k
        g_w = torch.Generator().manual_seed(seed + 55_000_003)
        wrong_perm = None
        for _ in range(20):
            wp = torch.rand(n_nodes, generator=g_w).argsort().tolist()
            w_path = path_nodes(wp, start, k)
            if w_path[1] not in (v1, changed_path[1]) and w_path[k] not in (vk, changed_path[k]):
                wrong_perm = wp
                wrong_path = w_path
                break
        if wrong_perm is None:
            continue

        seen.add(edges_key)
        x_rec, h_rec = perm_to_tokens(perm, order, start, depth_tok)
        x_chg, h_chg = perm_to_tokens(changed_perm, order, start, depth_tok)
        x_sam, h_sam = perm_to_tokens(same_ans_perm, order, start, depth_tok)
        x_irr, h_irr = perm_to_tokens(irrel_perm, order, start, depth_tok)
        x_wrg, h_wrg = perm_to_tokens(wrong_perm, order, start, depth_tok)
        worlds.append({
            "root_id": edges_key,
            "seed": seed,
            "start": start,
            "rec_hop1": v1, "rec_ans": vk,
            "chg_hop1": changed_path[1], "chg_ans": changed_path[k],
            "sam_hop1": same_ans_path[1], "sam_ans": same_ans_path[k],
            "wrg_hop1": wrong_path[1], "wrg_ans": wrong_path[k],
            "x_rec": x_rec, "x_chg": x_chg, "x_sam": x_sam, "x_irr": x_irr, "x_wrg": x_wrg,
        })
    return worlds


def top_r_subspace(mat: torch.Tensor, rank_r: int) -> torch.Tensor:
    """Return orthonormal basis Q [d, r] of top-r right singular vectors of class-centered mat [C, d]."""
    m = mat.double() - mat.double().mean(dim=0, keepdim=True)
    _, _, vh = torch.linalg.svd(m, full_matrices=False)
    r = min(rank_r, vh.shape[0])
    return vh[:r].T.contiguous().float()  # [d, r]


def random_subspace(d: int, rank_r: int, gen: torch.Generator) -> torch.Tensor:
    z = torch.randn((d, rank_r), generator=gen, dtype=torch.float64)
    q, _ = torch.linalg.qr(z, mode="reduced")
    return q.float()


@torch.no_grad()
def run_bpd_transfer(
    ckpt_path: Path,
    out_dir: Path,
    device: str = "cuda:0",
    fit_n: int = 128,
    pilot_n: int = 64,
    batch: int = 4,
    rank_r: int = 4,
    site_idx: int = 0,
    root_base: int = 202612130000,
    comparisons: int = 1,
) -> dict:
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    if device.startswith("cuda"):
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    model, cfg = load_chase_checkpoint(ckpt_path, device=device)
    n, k, loops = cfg["n_nodes"], cfg["max_train_depth"], cfg["loops"]
    fixed_depth = cfg.get("fixed_depth", False)
    if fixed_depth:
        k = loops

    # Fit J and R maps on fit roots ONLY (strictly disjoint from BPD worlds)
    seen = set()
    fit_rows, xf, _ = make_roots_ext(cfg, root_base, fit_n, seen, None if fixed_depth else k, loops)
    xf_dev = xf.to(device)
    with torch.enable_grad():
        j_map, _, _ = fit_with_diagnostics(model, xf_dev, loops, n, batch, relp_scope="none")
        r_map, _, _ = fit_with_diagnostics(model, xf_dev, loops, n, batch, relp_scope="all")

    eff_rank = min(rank_r, n - 1, cfg["d"])
    subspaces_fixed = {
        "R": top_r_subspace(r_map[site_idx], eff_rank).to(device),
        "J": top_r_subspace(j_map[site_idx], eff_rank).to(device),
        "logit": top_r_subspace(model.head.weight.detach().cpu(), eff_rank).to(device),
    }

    # Build 64 independent BPD donor/recipient matched worlds (disjoint root range: +5,000,000)
    worlds = build_matched_worlds(n, k, fixed_depth, root_base + 5_000_000, pilot_n, seen)

    def eval_transfer(x_rec, x_don, ans_rec, ans_don, gen, wrong_delta=None):
        y_rec, s_rec, _ = trace_any(model, x_rec, loops, relp_scope="none")
        y_don, s_don, _ = trace_any(model, x_don, loops, relp_scope="none")
        h_rec = s_rec[site_idx][0, -1]
        h_don = s_don[site_idx][0, -1]
        delta_cur = h_don - h_rec
        delta_full = s_don[site_idx] - s_rec[site_idx]

        clean_rec_ok = int(y_rec.argmax(-1).item() == ans_rec)
        clean_don_ok = int(y_don.argmax(-1).item() == ans_don)
        # Donor-vs-recipient margin (when ans_don != ans_rec; else answer vs best wrong class)
        if ans_don != ans_rec:
            m_fn = lambda y: float(y[0, ans_don] - y[0, ans_rec])
        else:
            # For same-answer / irrelevant controls, track recipient answer margin vs best runner-up
            other = torch.tensor([c for c in range(n) if c != ans_rec], device=y_rec.device)
            m_fn = lambda y: float(y[0, ans_rec] - y[0, other].max())
        m_clean = m_fn(y_rec)

        subs = dict(subspaces_fixed)
        subs["sham0"] = random_subspace(cfg["d"], eff_rank, gen).to(device)
        subs["sham1"] = random_subspace(cfg["d"], eff_rank, gen).to(device)

        # Equal-dose target norm = norm of R raw projection (or 0.5 * ||delta_cur|| if tiny)
        raw_r = subs["R"] @ (subs["R"].T @ delta_cur)
        eq_dose = float(raw_r.norm())
        if eq_dose < 1e-6:
            eq_dose = 0.5 * float(delta_cur.norm())

        out = {
            "clean_rec_ok": clean_rec_ok,
            "clean_don_ok": clean_don_ok,
            "delta_cursor_norm": float(delta_cur.norm()),
            "equal_dose_norm": eq_dose,
            "raw": {},
            "matched_dose": {},
        }

        for nm, Q in subs.items():
            proj = Q @ (Q.T @ delta_cur)
            pnorm = float(proj.norm())
            # Raw orthogonal projection
            y_p, _, deliv = trace_any(model, x_rec, loops, relp_scope="none", shift=(site_idx, proj))
            pred = int(y_p.argmax(-1).item())
            m_shift = m_fn(y_p) - m_clean
            out["raw"][nm] = {
                "pred": pred,
                "flipped_to_donor": int(pred == ans_don) if ans_don != ans_rec else 0,
                "retained_recipient": int(pred == ans_rec),
                "margin_shift": m_shift,
                "bounded_shift": math.tanh(m_shift / 2.0),
                "delivered_norm": float(deliv[0].item()),
                "frac_delta_captured": float(pnorm / max(float(delta_cur.norm()), 1e-12)),
            }
            # Equal-dose matched projection
            if pnorm > 1e-12:
                m_proj = proj * (eq_dose / pnorm)
            else:
                m_proj = proj
            y_m, _, deliv_m = trace_any(model, x_rec, loops, relp_scope="none", shift=(site_idx, m_proj))
            pred_m = int(y_m.argmax(-1).item())
            m_shift_m = m_fn(y_m) - m_clean
            out["matched_dose"][nm] = {
                "pred": pred_m,
                "flipped_to_donor": int(pred_m == ans_don) if ans_don != ans_rec else 0,
                "retained_recipient": int(pred_m == ans_rec),
                "margin_shift": m_shift_m,
                "bounded_shift": math.tanh(m_shift_m / 2.0),
                "delivered_norm": float(deliv_m[0].item()),
            }

        # Wrong-donor control (projected into R subspace and full cursor, norm-matched to R raw / full delta)
        if wrong_delta is not None:
            w_proj = subs["R"] @ (subs["R"].T @ wrong_delta)
            wn = float(w_proj.norm())
            if wn > 1e-12:
                w_proj = w_proj * (eq_dose / wn)
            y_w, _, dw = trace_any(model, x_rec, loops, relp_scope="none", shift=(site_idx, w_proj))
            pred_w = int(y_w.argmax(-1).item())
            ms_w = m_fn(y_w) - m_clean
            out["matched_dose"]["wrong_donor_R"] = {
                "pred": pred_w,
                "flipped_to_donor": int(pred_w == ans_don) if ans_don != ans_rec else 0,
                "retained_recipient": int(pred_w == ans_rec),
                "margin_shift": ms_w,
                "bounded_shift": math.tanh(ms_w / 2.0),
                "delivered_norm": float(dw[0].item()),
            }

        # Ceilings: full cursor & full residual
        for cname, sh in (("full_cursor", delta_cur), ("full_residual", delta_full)):
            y_c, _, dc = trace_any(model, x_rec, loops, relp_scope="none", shift=(site_idx, sh))
            pred_c = int(y_c.argmax(-1).item())
            ms_c = m_fn(y_c) - m_clean
            out["raw"][cname] = {
                "pred": pred_c,
                "flipped_to_donor": int(pred_c == ans_don) if ans_don != ans_rec else 0,
                "retained_recipient": int(pred_c == ans_rec),
                "margin_shift": ms_c,
                "bounded_shift": math.tanh(ms_c / 2.0),
                "delivered_norm": float(dc[0].item()),
            }
        return out

    rows = []
    cases_path = out_dir / "bpd_cases.jsonl"
    fsi_path = out_dir / "fsi_cases.jsonl"
    with cases_path.open("w", encoding="utf-8") as cf, fsi_path.open("w", encoding="utf-8") as bf:
        for w in worlds:
            g = torch.Generator().manual_seed(w["seed"] + 9_999_001)
            x_rec = w["x_rec"].to(device)
            x_chg = w["x_chg"].to(device)
            x_sam = w["x_sam"].to(device)
            x_irr = w["x_irr"].to(device)
            x_wrg = w["x_wrg"].to(device)

            # Compute wrong-donor delta relative to recipient
            _, s_rec_w, _ = trace_any(model, x_rec, loops, relp_scope="none")
            _, s_wrg_w, _ = trace_any(model, x_wrg, loops, relp_scope="none")
            wrong_delta = s_wrg_w[site_idx][0, -1] - s_rec_w[site_idx][0, -1]

            # 1. Changed-answer forward (B -> A)
            chg_ab = eval_transfer(x_rec, x_chg, w["rec_ans"], w["chg_ans"], g, wrong_delta=wrong_delta)
            # 2. A/B label swap reverse (A -> B)
            chg_ba = eval_transfer(x_chg, x_rec, w["chg_ans"], w["rec_ans"], g, wrong_delta=None)
            # 3. Same-answer / different-intermediate (off-target / specificity check)
            sam_res = eval_transfer(x_rec, x_sam, w["rec_ans"], w["sam_ans"], g, wrong_delta=None)
            # 4. Irrelevant-edge control
            irr_res = eval_transfer(x_rec, x_irr, w["rec_ans"], w["rec_ans"], g, wrong_delta=None)

            rec = {
                "root_id": w["root_id"],
                "seed": w["seed"],
                "changed_answer_B_to_A": chg_ab,
                "changed_answer_A_to_B": chg_ba,
                "same_answer_diff_intermediate": sam_res,
                "irrelevant_edge": irr_res,
            }
            rows.append(rec)
            cf.write(json.dumps(rec, allow_nan=False) + "\n")

            # Binary FSI-01 diagnostic: donor-specific exact answer flip (matched-dose R vs J)
            bf.write(json.dumps({
                "case_id": w["root_id"],
                "root_id": w["root_id"],
                "candidate_correct": chg_ab["matched_dose"]["R"]["flipped_to_donor"],
                "control_correct": chg_ab["matched_dose"]["J"]["flipped_to_donor"],
            }) + "\n")

    # Emit distinct EvalMath pilot.json for BPD causal transfer (matched-dose R vs J bounded donor shift)
    pilot_entries = []
    for rec in rows:
        md = rec["changed_answer_B_to_A"]["matched_dose"]
        pilot_entries.append({
            "unit_id": rec["root_id"],
            "paired_effect": str((md["R"]["bounded_shift"] - md["J"]["bounded_shift"]) / 2.0),
            "sham_effects": [str((md["sham0"]["bounded_shift"] - md["sham1"]["bounded_shift"]) / 2.0)],
        })

    dump(out_dir / "pilot.json", {
        "schema_version": 1,
        "experiment_id": f"LT-RLENS-01-BPD-{cfg.get('name', ckpt_path.stem)}-r{eff_rank}-s{site_idx+1}",
        "independent_unit": "matched donor/recipient permutation-graph world, conditional on checkpoint",
        "alpha": "0.05",
        "scientific_min_effect": "0.05",
        "target_effect": "0.15",
        "measurement_resolution": "0.001",
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": comparisons,
        "confirm_units_planned": 256,
        "pilot_from_development_only": True,
        "heldout_sealed": False,
        "units_independent": True,
        "pilot": pilot_entries,
    })
    dump(out_dir / "fsi_registration.json", {
        "schema_version": 1,
        "experiment_id": f"LT-RLENS-01-BPD-flip-{cfg.get('name', ckpt_path.stem)}-r{eff_rank}-s{site_idx+1}",
        "target_population": "matched changed-answer donor/recipient graph worlds",
        "evaluation_mode": "sampled",
        "alpha": "0.05",
        "minimum_effect": "0.05",
        "planned_comparisons": comparisons,
        "hypothesis_preregistered": True,
        "sealed_readout": False,
        "clusters_independent": True,
        "exchangeable_pair_labels": False,
    })

    mean_fn = lambda vs: float(sum(vs) / len(vs)) if vs else None
    arms_raw = ["R", "J", "logit", "sham0", "sham1", "full_cursor", "full_residual"]
    arms_md = ["R", "J", "logit", "sham0", "sham1", "wrong_donor_R"]

    def agg(section_key: str, mode: str, arm_list: list[str]) -> dict:
        out_a = {}
        for nm in arm_list:
            vals = [r[section_key][mode][nm] for r in rows if nm in r[section_key][mode]]
            out_a[nm] = {
                "donor_flip_rate": mean_fn([v["flipped_to_donor"] for v in vals]),
                "retained_recipient_rate": mean_fn([v["retained_recipient"] for v in vals]),
                "off_target_damage_rate": mean_fn([1 - v["retained_recipient"] for v in vals]),
                "mean_margin_shift": mean_fn([v["margin_shift"] for v in vals]),
                "mean_bounded_shift": mean_fn([v["bounded_shift"] for v in vals]),
                "mean_delivered_norm": mean_fn([v["delivered_norm"] for v in vals]),
            }
            if vals and "frac_delta_captured" in vals[0]:
                out_a[nm]["mean_frac_delta_captured"] = mean_fn([v["frac_delta_captured"] for v in vals])
        return out_a

    # A/B swap symmetric consistency
    ab_consistency = {}
    for mode, alist in (("raw", arms_raw), ("matched_dose", ["R", "J", "logit", "sham0", "sham1"])):
        ab_consistency[mode] = {}
        for nm in alist:
            ab_consistency[mode][nm] = mean_fn([
                int(r["changed_answer_B_to_A"][mode][nm]["flipped_to_donor"] == 1
                    and r["changed_answer_A_to_B"][mode][nm]["flipped_to_donor"] == 1)
                for r in rows
            ])

    # Principal angles / subspace overlap between R, J, logit bases
    def subspace_overlap(Qa, Qb):
        svals = torch.linalg.svdvals(Qa.double().T @ Qb.double())
        return float(svals.square().mean())

    wall = time.perf_counter() - t0
    summary = {
        "status": "DEVELOPMENT_ONLY_BPD_MEDIATION",
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": sha(ckpt_path),
        "config": cfg,
        "site_1indexed": site_idx + 1,
        "subspace_rank": eff_rank,
        "n_fit": len(fit_rows),
        "n_worlds": len(rows),
        "clean_recipient_accuracy": mean_fn([r["changed_answer_B_to_A"]["clean_rec_ok"] for r in rows]),
        "clean_donor_accuracy": mean_fn([r["changed_answer_B_to_A"]["clean_don_ok"] for r in rows]),
        "primary_pilot_mean_R_minus_J_matched_dose": mean_fn([float(p["paired_effect"]) for p in pilot_entries]),
        "subspace_overlap": {
            "R_vs_J": subspace_overlap(subspaces_fixed["R"], subspaces_fixed["J"]),
            "R_vs_logit": subspace_overlap(subspaces_fixed["R"], subspaces_fixed["logit"]),
            "J_vs_logit": subspace_overlap(subspaces_fixed["J"], subspaces_fixed["logit"]),
        },
        "changed_answer_raw": agg("changed_answer_B_to_A", "raw", arms_raw),
        "changed_answer_matched_dose": agg("changed_answer_B_to_A", "matched_dose", arms_md),
        "ab_swap_symmetric_consistency": ab_consistency,
        "same_answer_diff_intermediate_raw": agg("same_answer_diff_intermediate", "raw", arms_raw),
        "same_answer_diff_intermediate_matched_dose": agg("same_answer_diff_intermediate", "matched_dose", ["R", "J", "logit", "sham0", "sham1"]),
        "irrelevant_edge_raw": agg("irrelevant_edge", "raw", arms_raw),
        "irrelevant_edge_matched_dose": agg("irrelevant_edge", "matched_dose", ["R", "J", "logit", "sham0", "sham1"]),
        "resources": {
            "wall_seconds": round(wall, 3),
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 3) if device.startswith("cuda") else None,
            "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 3) if device.startswith("cuda") else None,
            "nvidia_smi": nvidia_smi_mem_mib(),
        },
    }
    dump(out_dir / "bpd_summary.json", summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--fit", type=int, default=128)
    p.add_argument("--pilot", type=int, default=64)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--site", type=int, default=1, help="1-indexed loop boundary")
    p.add_argument("--root-base", type=int, default=202612130000)
    p.add_argument("--comparisons", type=int, default=1)
    a = p.parse_args()
    res = run_bpd_transfer(a.checkpoint, a.out, a.device, a.fit, a.pilot, a.batch, a.rank, a.site - 1, a.root_base, a.comparisons)
    print(json.dumps({
        "out": str(a.out),
        "clean_rec_acc": res["clean_recipient_accuracy"],
        "primary_R_minus_J": res["primary_pilot_mean_R_minus_J_matched_dose"],
        "raw_flips": {k: round(v["donor_flip_rate"], 3) for k, v in res["changed_answer_raw"].items()},
        "matched_flips": {k: round(v["donor_flip_rate"], 3) for k, v in res["changed_answer_matched_dose"].items()},
    }, indent=2))


if __name__ == "__main__":
    main()

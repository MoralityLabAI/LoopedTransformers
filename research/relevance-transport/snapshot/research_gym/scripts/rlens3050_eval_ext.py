"""Phase B extended diagnostics & Phase C effective-depth / untied evaluator for LT-RLENS-01.

Extends `research_gym.scripts.rlens3050` without modifying the frozen baseline
contract. Adds:
  - Context-specific ordinary VJP (`ctx_vjp`) and local RelP (`ctx_relp`) controls
  - Class-map singular spectra, effective rank, Frobenius decay, cross-loop cosine stability
  - Per-root fit-gradient coherence (signal-to-noise of mean VJP / mean RelP)
  - Central finite-difference agreement at infinitesimal (eps=1e-3) and physical dose
  - Effective depth sweeps (T in {2, 4, 8, 16}) holding task, source state, and target fixed
  - Matched UntiedChase and CodaChase support + reserved/board GPU memory accounting
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from research_gym.scripts.loopscope_toy import make_batch
from research_gym.scripts.rlens3050 import dump, rank, sha
from research_gym.scripts.rlens3050_models import (
    CodaChase,
    UntiedChase,
    load_chase_checkpoint,
    trace_any,
)


def nvidia_smi_mem_mib() -> dict:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15,
        ).stdout.strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        return {
            "board_used_mib": float(parts[0]),
            "board_total_mib": float(parts[1]),
            "temp_c": float(parts[2]),
            "power_w": float(parts[3]),
        }
    except Exception:
        return {}


def make_roots_ext(cfg: dict, start: int, count: int, seen: set, fixed_target_k: int | None, eval_loops: int):
    n = cfg["n_nodes"]
    use_fixed_depth = cfg.get("fixed_depth", False) and (fixed_target_k is None)
    k = cfg["max_train_depth"] if fixed_target_k is None else fixed_target_k
    max_h = max(k, eval_loops)
    rows, xs, hs = [], [], []
    for seed in range(start, start + count):
        depth = None if use_fixed_depth else torch.full((1,), k, dtype=torch.long)
        x, hops = make_batch(n, 1, seed, max_h, depth)
        edges = sorted(x[0, :2 * n].reshape(n, 2).tolist())
        graph = hashlib.sha256(json.dumps(edges).encode()).hexdigest()
        if graph in seen:
            raise ValueError("duplicate graph root")
        seen.add(graph)
        rows.append({"root_id": graph, "seed": seed, "tokens": x[0].tolist(), "hops": hops[0].tolist()})
        xs.append(x)
        hs.append(hops)
    return rows, torch.cat(xs), torch.cat(hs)


def fit_with_diagnostics(model, tokens, loops: int, n_classes: int, batch: int, relp_scope: str):
    """Fit mean class-VJP/RelP maps plus per-root gradient coherence statistics."""
    total = None
    norm_sq_sum = None
    norms_list = []
    for x in tokens.split(batch):
        y, states, _ = trace_any(model, x, loops, relp_scope=relp_scope, grad=True)
        cols = []
        cols_sq = []
        for c in range(n_classes):
            grads = torch.autograd.grad(y[:, c].sum(), states, retain_graph=(c + 1 < n_classes))
            g_cur = torch.stack([g[:, -1].detach().double().cpu() for g in grads])  # [loops, B, d]
            cols.append(g_cur.sum(dim=1))  # [loops, d]
            cols_sq.append(g_cur.square().sum(dim=(1, 2)))  # [loops]
        a = torch.stack(cols, dim=1)  # [loops, C, d]
        a_sq = torch.stack(cols_sq, dim=1)  # [loops, C]
        total = a if total is None else total + a
        norm_sq_sum = a_sq if norm_sq_sum is None else norm_sq_sum + a_sq
        norms_list.append(torch.stack([s[:, -1].detach().float().cpu().norm(dim=-1) for s in states]))

    n_tok = len(tokens)
    mean_map = (total / n_tok).float()  # [loops, C, d]
    # Coherence ratio = ||E[g]||^2 / E[||g||^2] in [0, 1]; 1 = perfectly aligned across roots
    mean_norm_sq = (total / n_tok).square().sum(dim=-1)  # [loops, C]
    avg_sq_norm = norm_sq_sum / n_tok  # [loops, C]
    coherence = (mean_norm_sq / avg_sq_norm.clamp_min(1e-30)).mean(dim=-1).float().tolist()
    rms_grad_norm = avg_sq_norm.sqrt().mean(dim=-1).float().tolist()
    median_norms = torch.cat(norms_list, dim=1).median(dim=1).values
    return mean_map, median_norms, {"coherence_ratio_by_loop": coherence, "rms_grad_norm_by_loop": rms_grad_norm}


def map_geometry(a_map: torch.Tensor, head_w: torch.Tensor) -> dict:
    """Compute singular spectra, effective rank, Frobenius norms, cross-loop stability, and head alignment."""
    loops, n_cls, d = a_map.shape
    frob_norms = []
    eff_ranks = []
    top_svs = []
    sv_ratios = []
    head_cos = []
    hw = head_w.detach().float().cpu()
    hw_u = hw / hw.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    for s in range(loops):
        M = a_map[s].double()
        sv = torch.linalg.svdvals(M).cpu()
        frob = float(sv.square().sum().sqrt())
        p = sv.square() / sv.square().sum().clamp_min(1e-30)
        ent = float(-(p * p.clamp_min(1e-30).log()).sum())
        erank = math.exp(ent)
        frob_norms.append(frob)
        eff_ranks.append(erank)
        top_svs.append([round(float(v), 6) for v in sv[:min(8, len(sv))]])
        sv_ratios.append(float(sv[0] / sv[1].clamp_min(1e-30)) if len(sv) > 1 else 1.0)
        Mu = a_map[s].float() / a_map[s].float().norm(dim=-1, keepdim=True).clamp_min(1e-12)
        head_cos.append(float((Mu * hw_u).sum(dim=-1).mean()))

    # Cross-loop direction cosine matrix (mean over classes)
    u = a_map.float() / a_map.float().norm(dim=-1, keepdim=True).clamp_min(1e-12)
    loop_cos = np.zeros((loops, loops), dtype=np.float64)
    for i in range(loops):
        for j in range(loops):
            loop_cos[i, j] = float((u[i] * u[j]).sum(dim=-1).mean())

    adj_cos = [float(loop_cos[i, i + 1]) for i in range(loops - 1)]
    decay_to_last = [float(f / max(frob_norms[-1], 1e-30)) for f in frob_norms]
    return {
        "frob_norm_by_loop": frob_norms,
        "frob_ratio_to_last": decay_to_last,
        "effective_rank_by_loop": eff_ranks,
        "sv1_over_sv2_by_loop": sv_ratios,
        "top_singular_values_by_loop": top_svs,
        "head_cosine_by_loop": head_cos,
        "adjacent_loop_cosine": adj_cos,
        "loop_cosine_matrix": [[round(v, 5) for v in row] for row in loop_cos.tolist()],
    }


def cross_map_cosine(a: torch.Tensor, b: torch.Tensor) -> list[float]:
    ua = a.float() / a.float().norm(dim=-1, keepdim=True).clamp_min(1e-12)
    ub = b.float() / b.float().norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return [float((ua[s] * ub[s]).sum(dim=-1).mean()) for s in range(a.shape[0])]


def score_root_ext(
    model,
    x: torch.Tensor,
    hops: torch.Tensor,
    row: dict,
    maps: dict[str, torch.Tensor],
    doses: torch.Tensor,
    target_k: int,
    loops: int,
    sites: list[int],
    fd_eps: float = 1e-3,
):
    """Score one root with readouts, equal-dose interventions (incl. ctx_vjp/ctx_relp), and FD agreement."""
    with torch.no_grad():
        clean, states, _ = trace_any(model, x, loops, relp_scope="none")
    answer, intermediate = int(hops[target_k - 1]), int(hops[0])
    n = clean.shape[-1]
    g = torch.Generator().manual_seed(row["seed"] + 7777777)
    foil = (answer + int(torch.randint(1, n, (), generator=g))) % n
    margin = lambda y: float(y[0, answer] - y[0, foil])
    clean_margin = margin(clean)

    # Context-specific gradients at requested sites (both ordinary VJP and RelP)
    yj, sj, _ = trace_any(model, x, loops, relp_scope="none", grad=True)
    gj_all = torch.autograd.grad(yj[0, answer] - yj[0, foil], [sj[s] for s in sites])
    ctx_vjp = {s: gj[0, -1].detach() for s, gj in zip(sites, gj_all)}

    yr, sr, _ = trace_any(model, x, loops, relp_scope="all", grad=True)
    gr_all = torch.autograd.grad(yr[0, answer] - yr[0, foil], [sr[s] for s in sites])
    ctx_relp = {s: gr[0, -1].detach() for s, gr in zip(sites, gr_all)}

    record = {
        "root_id": row["root_id"],
        "seed": row["seed"],
        "answer": answer,
        "intermediate": intermediate,
        "foil": foil,
        "distinct_intermediate": intermediate not in (answer, int(x[0, -1])),
        "clean_correct": int(clean.argmax(-1).item() == answer),
        "clean_margin": clean_margin,
        "readouts": [],
        "interventions": {},
        "finite_diff": {},
    }

    with torch.no_grad():
        for s, state in enumerate(states):
            h = state[0, -1]
            scores = {name: a[s].to(h) @ h for name, a in maps.items()}
            scores["logit"] = model.readout(h)
            record["readouts"].append({
                name: {
                    "intermediate_rank": rank(v, intermediate),
                    "answer_rank": rank(v, answer),
                    "intermediate_ties": int((v == v[intermediate]).sum()),
                    "answer_ties": int((v == v[answer]).sum()),
                }
                for name, v in scores.items()
            })

        for s in sites:
            h = states[s][0, -1]
            directions = {name: (a[s, answer] - a[s, foil]).to(h) for name, a in maps.items()}
            directions["logit"] = model.head.weight[answer] - model.head.weight[foil]
            directions["ctx_vjp"] = ctx_vjp[s]
            directions["ctx_relp"] = ctx_relp[s]
            for j_idx in range(2):
                directions[f"sham{j_idx}"] = torch.randn(h.shape, generator=g).to(h)

            # Alignments between maps and true context-specific VJP/RelP
            gv = ctx_vjp[s]
            gr_loc = ctx_relp[s]
            gv_norm = float(gv.norm().clamp_min(1e-12))
            gr_norm = float(gr_loc.norm().clamp_min(1e-12))

            arm = {}
            fd_info = {
                "ctx_vjp_norm": gv_norm,
                "ctx_relp_norm": gr_norm,
                "cos_ctx_vjp_relp": float((gv @ gr_loc) / (gv_norm * gr_norm)),
            }

            dose = float(doses[s])
            for name, v in directions.items():
                norm = float(v.norm())
                if not math.isfinite(norm) or norm < 1e-12:
                    arm[name] = {
                        "degenerate": True, "margin_damage": 0.0, "bounded_damage": 0.0,
                        "correct": record["clean_correct"], "delivered_norm": 0.0,
                        "cos_to_ctx_vjp": 0.0, "cos_to_ctx_relp": 0.0,
                    }
                    continue
                unit_v = v / norm
                y, _, actual = trace_any(model, x, loops, relp_scope="none", shift=(s, -dose * unit_v))
                delivered = float(actual[0].item())
                if not math.isclose(delivered, dose, rel_tol=1e-4, abs_tol=1e-6):
                    raise RuntimeError(f"dose mismatch: {delivered} vs {dose}")
                damage = clean_margin - margin(y)
                arm[name] = {
                    "margin_damage": damage,
                    "bounded_damage": math.tanh(damage / 2.0),
                    "correct": int(y.argmax(-1).item() == answer),
                    "delivered_norm": delivered,
                    "cos_to_ctx_vjp": float((unit_v @ gv) / gv_norm),
                    "cos_to_ctx_relp": float((unit_v @ gr_loc) / gr_norm),
                }

                # Central finite difference along key directions
                if name in ("J", "R", "ctx_vjp", "ctx_relp", "sham0"):
                    yp, _, _ = trace_any(model, x, loops, relp_scope="none", shift=(s, fd_eps * unit_v))
                    ym, _, _ = trace_any(model, x, loops, relp_scope="none", shift=(s, -fd_eps * unit_v))
                    fd_slope = (margin(yp) - margin(ym)) / (2.0 * fd_eps)
                    true_lin_slope = float(gv @ unit_v)
                    relp_lin_slope = float(gr_loc @ unit_v)
                    # Predicted dose-scale linear damage = dose * (g^T unit_v)
                    pred_dose_damage = dose * true_lin_slope
                    fd_info[name] = {
                        "fd_slope": fd_slope,
                        "true_vjp_slope": true_lin_slope,
                        "local_relp_slope": relp_lin_slope,
                        "fd_vs_vjp_abs_err": abs(fd_slope - true_lin_slope),
                        "dose_actual_vs_linear_ratio": (damage / pred_dose_damage) if abs(pred_dose_damage) > 1e-6 else None,
                    }

            record["interventions"][str(s + 1)] = arm
            record["finite_diff"][str(s + 1)] = fd_info
    return record


def evaluate_checkpoint(
    ckpt_path: Path,
    out_dir: Path,
    device: str = "cuda:0",
    fit_n: int = 128,
    pilot_n: int = 64,
    batch: int = 4,
    root_base: int = 202612130000,
    eval_loops: int | None = None,
    fixed_target_k: int | None = None,
    scopes: tuple[str, ...] = ("none", "all"),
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
    n = cfg["n_nodes"]
    loops = cfg["loops"] if eval_loops is None else eval_loops
    if fixed_target_k is not None:
        target_k = fixed_target_k
    elif cfg.get("fixed_depth", False):
        target_k = loops
    else:
        target_k = cfg["max_train_depth"]

    seen = set()
    fit_rows, xf, _ = make_roots_ext(cfg, root_base, fit_n, seen, fixed_target_k, loops)
    dev_rows, xd, hd = make_roots_ext(cfg, root_base + 1_000_000, pilot_n, seen, fixed_target_k, loops)
    xf_dev = xf.to(device)

    # Exact forward parity check across all requested scopes
    with torch.no_grad():
        native = model.readout(model(xf_dev[:2], loops)[-1])
        ref_y, ref_s, _ = trace_any(model, xf_dev[:2], loops, relp_scope="none")
        assert torch.equal(native, ref_y), "native vs trace_any(none) parity failed"
        for sc in scopes:
            y_sc, s_sc, _ = trace_any(model, xf_dev[:2], loops, relp_scope=sc)
            assert torch.equal(native, y_sc) and all(torch.equal(a, b) for a, b in zip(ref_s, s_sc)), f"parity failed for {sc}"

    scope_to_name = {"none": "J", "all": "R", "core_only": "R_core", "coda_only": "R_coda"}
    maps = {}
    fit_diag = {}
    norms_ref = None
    for sc in scopes:
        name = scope_to_name[sc]
        a_map, norms, diag = fit_with_diagnostics(model, xf_dev, loops, n, batch, relp_scope=sc)
        if norms_ref is None:
            norms_ref = norms
        else:
            assert torch.equal(norms_ref, norms), f"norms parity mismatch for {sc}"
        assert torch.isfinite(a_map).all(), f"non-finite map for {sc}"
        maps[name] = a_map
        fit_diag[name] = diag

    doses = 0.1 * norms_ref
    assert (doses > 0).all()

    sites = sorted({0, max(0, loops - 2)})
    rows = []
    cases_path = out_dir / "cases_ext.jsonl"
    fsi_path = out_dir / "fsi_cases.jsonl"
    with cases_path.open("w", encoding="utf-8") as cf, fsi_path.open("w", encoding="utf-8") as bf:
        for x, hops, root in zip(xd, hd, dev_rows):
            rec = score_root_ext(model, x[None].to(device), hops, root, maps, doses, target_k, loops, sites)
            rows.append(rec)
            cf.write(json.dumps(rec, allow_nan=False) + "\n")
            a1 = rec["interventions"]["1"]
            ev = lambda nm: rec["clean_correct"] * (1 - a1[nm]["correct"])
            bf.write(json.dumps({
                "case_id": root["root_id"], "root_id": root["root_id"],
                "candidate_correct": ev("R"), "control_correct": ev("J"),
            }) + "\n")

    # Emit EvalMath pilot.json & fsi_registration.json
    pilot_entries = []
    for rec in rows:
        a1 = rec["interventions"]["1"]
        d_fn = lambda nm: a1[nm]["bounded_damage"]
        pilot_entries.append({
            "unit_id": rec["root_id"],
            "paired_effect": str((d_fn("R") - d_fn("J")) / 2.0),
            "sham_effects": [str((d_fn("sham0") - d_fn("sham1")) / 2.0)],
        })

    dump(out_dir / "pilot.json", {
        "schema_version": 1,
        "experiment_id": f"LT-RLENS-01-{cfg.get('name', ckpt_path.stem)}-T{loops}-k{target_k}",
        "independent_unit": "fresh permutation graph, conditional on checkpoint",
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
        "experiment_id": f"LT-RLENS-01-binary-{cfg.get('name', ckpt_path.stem)}-T{loops}-k{target_k}",
        "target_population": "development permutation graphs, conditional on frozen checkpoint",
        "evaluation_mode": "sampled",
        "alpha": "0.05",
        "minimum_effect": "0.05",
        "planned_comparisons": comparisons,
        "hypothesis_preregistered": True,
        "sealed_readout": False,
        "clusters_independent": True,
        "exchangeable_pair_labels": False,
    })

    # Geometry & summary aggregation
    geom = {name: map_geometry(a_map, model.head.weight) for name, a_map in maps.items()}
    cos_r_j = cross_map_cosine(maps["R"], maps["J"]) if ("R" in maps and "J" in maps) else None

    mean_fn = lambda vals: float(sum(vals) / len(vals)) if vals else None
    arm_names = list(maps.keys()) + ["logit", "ctx_vjp", "ctx_relp", "sham0", "sham1"]
    readout_names = list(maps.keys()) + ["logit"]
    dist_rows = [r for r in rows if r["distinct_intermediate"]]

    readout_summary = {}
    for nm in readout_names:
        readout_summary[nm] = {
            "intermediate_top1": [mean_fn([int(r["readouts"][s][nm]["intermediate_rank"] == 1) for r in dist_rows]) for s in range(loops)],
            "intermediate_top3": [mean_fn([int(r["readouts"][s][nm]["intermediate_rank"] <= 3) for r in dist_rows]) for s in range(loops)],
            "intermediate_mean_rank": [mean_fn([r["readouts"][s][nm]["intermediate_rank"] for r in dist_rows]) for s in range(loops)],
            "answer_top1": [mean_fn([int(r["readouts"][s][nm]["answer_rank"] == 1) for r in rows]) for s in range(loops)],
            "answer_mean_rank": [mean_fn([r["readouts"][s][nm]["answer_rank"] for r in rows]) for s in range(loops)],
        }

    interv_summary = {}
    fd_summary = {}
    for s_key in rows[0]["interventions"]:
        interv_summary[s_key] = {}
        for nm in arm_names:
            interv_summary[s_key][nm] = {
                "mean_margin_damage": mean_fn([r["interventions"][s_key][nm]["margin_damage"] for r in rows]),
                "mean_bounded_damage": mean_fn([r["interventions"][s_key][nm]["bounded_damage"] for r in rows]),
                "perturbed_accuracy": mean_fn([r["interventions"][s_key][nm]["correct"] for r in rows]),
                "clean_to_wrong_rate": mean_fn([r["clean_correct"] * (1 - r["interventions"][s_key][nm]["correct"]) for r in rows]),
                "mean_cos_to_ctx_vjp": mean_fn([r["interventions"][s_key][nm]["cos_to_ctx_vjp"] for r in rows]),
                "mean_cos_to_ctx_relp": mean_fn([r["interventions"][s_key][nm]["cos_to_ctx_relp"] for r in rows]),
            }
        fd_summary[s_key] = {
            "mean_ctx_vjp_norm": mean_fn([r["finite_diff"][s_key]["ctx_vjp_norm"] for r in rows]),
            "mean_ctx_relp_norm": mean_fn([r["finite_diff"][s_key]["ctx_relp_norm"] for r in rows]),
            "mean_cos_ctx_vjp_relp": mean_fn([r["finite_diff"][s_key]["cos_ctx_vjp_relp"] for r in rows]),
        }
        for nm in ("J", "R", "ctx_vjp", "ctx_relp", "sham0"):
            vals = [r["finite_diff"][s_key][nm] for r in rows if nm in r["finite_diff"][s_key]]
            if vals:
                ratios = [v["dose_actual_vs_linear_ratio"] for v in vals if v["dose_actual_vs_linear_ratio"] is not None]
                fd_summary[s_key][nm] = {
                    "mean_fd_slope": mean_fn([v["fd_slope"] for v in vals]),
                    "mean_true_vjp_slope": mean_fn([v["true_vjp_slope"] for v in vals]),
                    "mean_fd_vs_vjp_abs_err": mean_fn([v["fd_vs_vjp_abs_err"] for v in vals]),
                    "median_dose_actual_over_linear": float(np.median(ratios)) if ratios else None,
                }

    wall = time.perf_counter() - t0
    peak_alloc = torch.cuda.max_memory_allocated() / 2**20 if device.startswith("cuda") else None
    peak_res = torch.cuda.max_memory_reserved() / 2**20 if device.startswith("cuda") else None
    clean_acc = mean_fn([r["clean_correct"] for r in rows])

    summary = {
        "status": "DEVELOPMENT_ONLY",
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": sha(ckpt_path),
        "config": cfg,
        "eval_loops": loops,
        "target_k": target_k,
        "remaining_loops_from_site1": loops - 1,
        "n_fit": len(fit_rows),
        "n_pilot": len(rows),
        "n_distinct_intermediate": len(dist_rows),
        "clean_accuracy": clean_acc,
        "capability_qualified": bool(clean_acc >= 0.90),
        "forward_parity": True,
        "primary_pilot_mean_R_minus_J": mean_fn([float(p["paired_effect"]) for p in pilot_entries]),
        "primary_pilot_mean_ctx_relp_minus_ctx_vjp": mean_fn([
            (r["interventions"]["1"]["ctx_relp"]["bounded_damage"] - r["interventions"]["1"]["ctx_vjp"]["bounded_damage"]) / 2.0
            for r in rows
        ]),
        "primary_pilot_mean_ctx_vjp_minus_R": mean_fn([
            (r["interventions"]["1"]["ctx_vjp"]["bounded_damage"] - r["interventions"]["1"]["R"]["bounded_damage"]) / 2.0
            for r in rows
        ]),
        "doses": [float(d) for d in doses.tolist()],
        "cos_R_J_by_loop": cos_r_j,
        "fit_diagnostics": fit_diag,
        "map_geometry": geom,
        "readout_summary": readout_summary,
        "intervention_summary": interv_summary,
        "finite_diff_summary": fd_summary,
        "resources": {
            "wall_seconds": round(wall, 3),
            "ms_per_dev_root": round(wall * 1000.0 / max(1, len(rows)), 2),
            "peak_allocated_mib": round(peak_alloc, 3) if peak_alloc is not None else None,
            "peak_reserved_mib": round(peak_res, 3) if peak_res is not None else None,
            "nvidia_smi": nvidia_smi_mem_mib(),
        },
    }
    # Save lightweight summary (do NOT dump large maps.pt into committed dir unless requested; save in tmp)
    dump(out_dir / "summary_ext.json", summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--fit", type=int, default=128)
    p.add_argument("--pilot", type=int, default=64)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--root-base", type=int, default=202612130000)
    p.add_argument("--eval-loops", type=int, default=None)
    p.add_argument("--fixed-target-k", type=int, default=None)
    p.add_argument("--scopes", default="none,all")
    p.add_argument("--comparisons", type=int, default=1)
    a = p.parse_args()
    scopes = tuple(s.strip() for s in a.scopes.split(",") if s.strip())
    res = evaluate_checkpoint(
        a.checkpoint, a.out, a.device, a.fit, a.pilot, a.batch,
        a.root_base, a.eval_loops, a.fixed_target_k, scopes, a.comparisons,
    )
    print(json.dumps({
        "out": str(a.out),
        "clean_accuracy": res["clean_accuracy"],
        "primary_R_minus_J": res["primary_pilot_mean_R_minus_J"],
        "loop1_damage": {k: round(v["mean_margin_damage"], 4) for k, v in res["intervention_summary"]["1"].items()},
        "wall_s": res["resources"]["wall_seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()

"""Phase G analysis: Utility predictability, trajectory stability, and adaptive stopping on Basil-1B.

Produces an apples-to-apples comparison between trained native recurrence (Basil-1B, Basil-1B-TSD)
and training-free frozen recurrence (Qwen3-0.6B, Qwen3-4B) on:
  - Correctness churn, repair/regression rates, conditional regression
  - Utility predictability (p_+(Z), p_-(Z), churn-sign AUROC, oracle headroom recovery)
  - Latent trajectory stability (norm drift, cosine drift, step contraction, Henrici non-normality)
  - Value of adaptive stopping & cost of intermediate information
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import GroupKFold

from research.loop_utility_01.run_prediction_tournament import (
    evaluate_selector,
    fit_predict_oof_probs,
)


def analyze_basil_file(
    jsonl_path: Path,
    target_arm: str = "native_k4",
    out_dir: Path | None = None,
    baseline_arm: str = "native_k1",
) -> dict[str, Any]:
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    n = len(rows)
    if baseline_arm == "native_k1":
        base_correct = np.array([int(r["base_correct"]) for r in rows], dtype=np.int64)
        u_signed = np.array([int(r["arms"][target_arm]["signed_u_vs_k1"]) for r in rows], dtype=np.int64)
        conf_key = "confidence_k1"
        base_layers = int(rows[0]["base_layer_visits"])
    elif baseline_arm == "native_k4":
        base_correct = np.array([int(r["base_k4_correct"]) for r in rows], dtype=np.int64)
        u_signed = np.array([int(r["arms"][target_arm]["signed_u_vs_k4"]) for r in rows], dtype=np.int64)
        conf_key = "confidence_k4"
        base_layers = int(rows[0]["arms"]["native_k4"]["total_layer_visits"])
    else:
        raise ValueError(f"Unsupported baseline_arm: {baseline_arm}")
    y_pos = (u_signed == 1).astype(np.int64)
    y_neg = (u_signed == -1).astype(np.int64)
    groups = np.array([r["root_id"] for r in rows])
    fams = np.array([r["family"] for r in rows])

    # Feature matrices:
    # 1. Baseline confidence (pre-incremental relative to baseline_arm -> target_arm)
    c1_keys = sorted(rows[0]["features"][conf_key].keys())
    X_conf_base = np.array([[float(r["features"][conf_key][k]) for k in c1_keys] for r in rows], dtype=np.float64)

    # 2. Mid-rollout trajectory + confidence (K=2 when baseline=K=1; K=4 trajectory when baseline=K=4)
    mid_arm = "native_k2" if baseline_arm == "native_k1" else "native_k4"
    t_mid_keys = sorted(rows[0]["features"]["trajectory_by_k"][mid_arm].keys())
    X_traj_mid = np.array([[float(r["features"]["trajectory_by_k"][mid_arm][k]) for k in t_mid_keys] for r in rows], dtype=np.float64)

    # 3. Target-arm full trajectory + spectral/Transcendgram descriptors (Z_post)
    tk_keys = sorted(rows[0]["features"]["trajectory_by_k"][target_arm].keys())
    X_traj_k = np.array([[float(r["features"]["trajectory_by_k"][target_arm][k]) for k in tk_keys] for r in rows], dtype=np.float64)

    gkf = GroupKFold(n_splits=min(8, len(np.unique(groups))))
    cv_splits = list(gkf.split(np.zeros(n), y_pos, groups))
    uniq_fams = sorted(set(fams.tolist()))
    lofo_splits = [(np.where(fams != f)[0], np.where(fams == f)[0]) for f in uniq_fams]

    target_layers = int(rows[0]["arms"][target_arm]["total_layer_visits"])
    loop_extra = max(0, target_layers - base_layers)
    coda_layers = 7  # D7 coda in Basil-1B
    mid_obs_layers = 5 if baseline_arm == "native_k1" else 0

    feature_sets = {
        "base_confidence": (X_conf_base, f"Z_pre_with_{baseline_arm}_coda", 0, False),
        f"{mid_arm}_trajectory": (np.hstack([X_conf_base, X_traj_mid]), f"Z_mid_{mid_arm}", mid_obs_layers, False),
        "target_post_trajectory_spectral": (np.hstack([X_conf_base, X_traj_k]), "Z_post_spectral", loop_extra, True),
    }

    cv_out: dict[str, Any] = {}
    lofo_out: dict[str, Any] = {}
    for fname, (X, cut, obs_lay, pays_loop) in feature_sets.items():
        pp, pn = fit_predict_oof_probs(X, y_pos, y_neg, groups, cv_splits)
        m_cv = evaluate_selector(
            pp, pn, u_signed, base_correct,
            base_layers=base_layers, loop_extra_layers=loop_extra,
            obs_extra_layers=obs_lay, always_pays_loop=pays_loop, coda_extra_if_loop=coda_layers,
        )
        m_cv.pop("sel0_mask", None)
        cv_out[fname] = {"cut": cut, **m_cv}

        pp_l, pn_l = fit_predict_oof_probs(X, y_pos, y_neg, groups, lofo_splits)
        m_lo = evaluate_selector(
            pp_l, pn_l, u_signed, base_correct,
            base_layers=base_layers, loop_extra_layers=loop_extra,
            obs_extra_layers=obs_lay, always_pays_loop=pays_loop, coda_extra_if_loop=coda_layers,
        )
        m_lo.pop("sel0_mask", None)
        lofo_out[fname] = {"cut": cut, **m_lo}

    # Trajectory stability profile across all K in {1, 2, 3, 4, 6, 8}
    stability_by_k: dict[str, dict[str, float]] = {}
    for k_arm in ("native_k1", "native_k2", "native_k3", "native_k4", "native_k6", "native_k8"):
        if k_arm not in rows[0]["features"]["trajectory_by_k"]:
            continue
        ts = [r["features"]["trajectory_by_k"][k_arm] for r in rows]
        stability_by_k[k_arm] = {
            "mean_norm_growth": round(float(np.mean([t["norm_growth_ratio"] for t in ts])), 4),
            "mean_cos_k1_final": round(float(np.mean([t["cos_k1_final"] for t in ts])), 4),
            "mean_rel_last_step": round(float(np.mean([t["rel_last_step"] for t in ts])), 4),
            "mean_step_contraction": round(float(np.mean([t["step_contraction_ratio"] for t in ts])), 4),
            "mean_transcend_width": round(float(np.mean([t["transcend_traj_width"] for t in ts])), 4),
            "mean_dmd_spec_rad": round(float(np.mean([t["dmd_spectral_radius"] for t in ts])), 4),
            "mean_henrici_nonnormal": round(float(np.mean([t["nonnormal_henrici"] for t in ts])), 4),
        }

    # Adaptive stopping value across K in {1, 2, 3, 4}: stop early when K-stage margin >= tau
    adaptive_stopping = {}
    for tau in (0.5, 1.0, 1.5, 2.0, 3.0):
        accs = []
        eff_ks = []
        tot_lays = []
        for r in rows:
            chosen_k = 4
            coda_calls = 0
            for k in (1, 2, 3, 4):
                ak = r["arms"][f"native_k{k}"]
                coda_calls += 1
                if float(ak["margin"]) >= tau or k == 4:
                    chosen_k = k
                    accs.append(int(ak["correct"]))
                    eff_ks.append(k)
                    # P2 + 5*k core layers + 7*coda_calls coda layers (explicitly charging every intermediate coda!)
                    tot_lays.append(2 + 5 * k + 7 * coda_calls)
                    break
        adaptive_stopping[f"margin_tau_{tau}"] = {
            "acc": round(float(np.mean(accs)), 5),
            "mean_k": round(float(np.mean(eff_ks)), 3),
            "mean_total_layers_charging_codas": round(float(np.mean(tot_lays)), 2),
        }

    report = {
        "source_jsonl": jsonl_path.name,
        "baseline_arm": baseline_arm,
        "target_arm": target_arm,
        "n_cases": n,
        "root_grouped_cv8": cv_out,
        "leave_one_family_out": lofo_out,
        "trajectory_stability_by_k": stability_by_k,
        "adaptive_stopping_k1_to_k4": adaptive_stopping,
    }
    if out_dir is not None:
        suffix = "" if baseline_arm == "native_k1" else f"_vs_{baseline_arm}"
        out_path = out_dir / f"tournament_{jsonl_path.stem}_{target_arm}{suffix}.json"
        out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases-jsonl", type=Path, required=True)
    parser.add_argument("--target-arm", type=str, default="native_k4")
    parser.add_argument("--baseline-arm", type=str, default="native_k1", choices=["native_k1", "native_k4"])
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "receipts")
    args = parser.parse_args()
    rep = analyze_basil_file(args.cases_jsonl, args.target_arm, args.out_dir, args.baseline_arm)
    print(json.dumps(rep, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

"""Aggregate Phase D/E/F/G/H diagnostics across all completed model receipts.

Computes:
  - Empirical margin-preservation certificate soundness (`2 * H_dir * ||E_K|| < m` -> % flips!)
  - Empirical U1 bound vs observed displacement statistics
  - Empirical TV(P_+, P_-) and conditional MI I(Z; U | churn) connecting Phase A theory to neural data
  - Phase F incremental VoI and lazy spectral gating summaries
  - Calibration (Brier, ECE), CV8 vs LOFO degradation, and exact paired McNemar tests.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest


def mcnemar_exact_p(n01: int, n10: int) -> float:
    n_disc = n01 + n10
    if n_disc == 0:
        return 1.0
    return float(binomtest(n01, n_disc, 0.5, alternative="two-sided").pvalue)


def analyze_frozen_model(receipts_dir: Path, model_key: str) -> dict[str, Any] | None:
    jsonl = receipts_dir / f"cases_{model_key}.jsonl"
    sum_p = receipts_dir / f"summary_{model_key}.json"
    if not jsonl.exists() or not sum_p.exists():
        return None
    rows = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = json.loads(sum_p.read_text(encoding="utf-8"))

    # 1. Empirical certificate & displacement diagnostics across key arms
    cert_stats: dict[str, Any] = {}
    for arm in ("euler_win_k2", "euler_win_k3", "euler_win_k4", "euler_lay_k2", "euler_lay_k3", "anch_win_k2_b05", "rk2_win_k2", "naive_win_k2", "naive_win_k3"):
        safe_total = safe_preserved = unsafe_total = unsafe_flipped = 0
        disps = []
        u1_ratios = []
        henricis = []
        tgs = []
        widths = []
        for r in rows:
            if arm not in r["features"]["trajectory_by_arm"]:
                continue
            tf = r["features"]["trajectory_by_arm"][arm]
            sf = r["features"]["spectral_by_arm"][arm]
            flipped = int(r["arms"][arm]["pred_idx"]) != int(r["base_pred_idx"])
            disps.append(float(tf["emp_disp_norm"]))
            if tf["u1_bound_est"] > 0:
                u1_ratios.append(float(tf["u1_emp_over_bound"]))
            henricis.append(float(sf["nonnormal_henrici"]))
            tgs.append(float(sf["transient_growth_p4"]))
            widths.append(float(sf["transcend_traj_width"]))
            if tf["margin_cert_safe"] >= 0.5:
                safe_total += 1
                if not flipped:
                    safe_preserved += 1
            else:
                unsafe_total += 1
                if flipped:
                    unsafe_flipped += 1
        m = summary["primary_overall"][arm]
        cert_stats[arm] = {
            "base_acc": round(m["base_acc"], 5),
            "cand_acc": round(m["cand_acc"], 5),
            "net_change": round(m["net_change_case"], 5),
            "n01": m["n01"],
            "n10": m["n10"],
            "churn": round(m["churn_mass"], 5),
            "mcnemar_p_two_sided": round(mcnemar_exact_p(m["n01"], m["n10"]), 6),
            "mean_emp_disp": round(float(np.mean(disps)), 4) if disps else 0.0,
            "median_u1_emp_over_bound": round(float(np.median(u1_ratios)), 4) if u1_ratios else None,
            "mean_henrici_nonnormal": round(float(np.mean(henricis)), 4) if henricis else 0.0,
            "mean_transient_growth_p4": round(float(np.mean(tgs)), 4) if tgs else 0.0,
            "mean_transcend_width": round(float(np.mean(widths)), 4) if widths else 0.0,
            "margin_cert_safe_count": safe_total,
            "margin_cert_safe_preserved_rate": round(safe_preserved / safe_total, 4) if safe_total else None,
            "margin_cert_unsafe_count": unsafe_total,
            "margin_cert_unsafe_flip_rate": round(unsafe_flipped / unsafe_total, 4) if unsafe_total else None,
        }

    # 2. Load tournament & TraceFixer receipts if present
    tournaments = {}
    for arm in ("euler_win_k2", "euler_win_k3", "euler_lay_k3", "naive_win_k3"):
        tp = receipts_dir / f"tournament_cases_{model_key}_{arm}.json"
        if tp.exists():
            td = json.loads(tp.read_text(encoding="utf-8"))
            tournaments[arm] = {
                "phase_f_incremental_voi": td["phase_f_incremental_voi"],
                "phase_f_lazy_two_stage_spectral": td["phase_f_lazy_two_stage_spectral"],
                "cv8_vs_lofo_key": {
                    k: {
                        "cv8_net": td["root_grouped_cv8"][k]["net_over_base_lam0"],
                        "cv8_sign_auc": td["root_grouped_cv8"][k]["auroc_churn_sign"],
                        "cv8_brier_pos": round(td["root_grouped_cv8"][k]["brier_pos"], 4),
                        "cv8_ece_pos": round(td["root_grouped_cv8"][k]["ece_pos"], 4),
                        "cv8_emp_tv": td["root_grouped_cv8"][k]["emp_tv_quartile_s"],
                        "lofo_net": td["leave_one_family_out"][k]["net_over_base_lam0"],
                        "lofo_sign_auc": td["leave_one_family_out"][k]["auroc_churn_sign"],
                        "v_lam005": td["root_grouped_cv8"][k]["by_lambda"]["0.005"]["compute_adjusted_V"],
                    }
                    for k in ("confidence", "residual_geometry", "weight_geometry", "pre_conf_res_weight",
                              "local_dynamics", "observability", "trajectory_history", "spectral_dynamics")
                },
            }

    tf_p = receipts_dir / f"tracefixer_demo_cases_{model_key}.json"
    tracefixer = json.loads(tf_p.read_text(encoding="utf-8"))["controllers"] if tf_p.exists() else None

    return {
        "model_key": model_key,
        "quant_mode": summary["quant_mode"],
        "peak_vram_mib": summary["peak_torch_allocated_mib"],
        "primary_window": summary["primary_window"],
        "cert_and_displacement": cert_stats,
        "tournaments": tournaments,
        "tracefixer": tracefixer,
    }


def main() -> None:
    rdir = Path(__file__).resolve().parent / "receipts"
    out = {}
    for mk in ("qwen3_0p6b", "qwen3_4b"):
        res = analyze_frozen_model(rdir, mk)
        if res is not None:
            out[mk] = res
    (rdir / "consolidated_diagnostics.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

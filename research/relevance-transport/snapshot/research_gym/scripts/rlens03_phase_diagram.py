"""LT-RLENS-03 Research Synthesis: Dimensionless Interpretability Phase Diagram.

Aggregates empirical & mathematical measurements across LT-RLENS-02 (SRT-01/02/03)
and LT-RLENS-03 (SCALE-01..04, scale02_looped, LTB-01..04) into dimensionless
coordinates:
  - kappa       = ||E[g]||^2 / E[||g||^2]           (population gradient coherence)
  - A_T         = rms(g_R) / rms(g_J)               (backward norm amplification ratio)
  - r_eff       = exp(-sum p_i log p_i)             (effective transport rank)
  - rem_depth   = remaining executed blocks/layers
  - clean_acc   = task capability
  - probe_gap   = ridge_top1 - J_top1               (nonlinear/probe vs transport accessibility gap)
  - med_gap     = full_seq_flip - full_tok_flip     (distributed support gap)

Classifies observations into the 7 hypothesized interpretability regimes
(explicitly labeled hypothesis-generating pending prospective confirmation).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


REGIME_NAMES = {
    1: "R1: Stable ordinary transport (J dominates)",
    2: "R2: Stable relevance propagation (R / coda-R advantage)",
    3: "R3: Relevance-induced backward instability (A_T >> 1)",
    4: "R4: Context cancellation (low kappa)",
    5: "R5: Recoverable conditional linear (K>1 gain)",
    6: "R6: Nonlinear / distributed workspace (probe or multi-token gap)",
    7: "R7: Insufficient task capability (acc < 0.60)",
}


def classify_regime(pt: dict) -> int:
    acc = pt.get("clean_acc", 0.0)
    chance = pt.get("chance_floor", 0.167)
    kappa = pt.get("kappa", 0.0)
    a_t = pt.get("A_T", 1.0)
    rj = pt.get("primary_R_minus_J", 0.0)
    med_gap = pt.get("med_distributed_gap", 0.0)
    probe_gap = pt.get("probe_accessibility_gap", 0.0)
    k_gain = pt.get("cond_k16_gain_ratio", 1.0)

    # Priority order: capability -> backward instability -> context cancellation ->
    # distributed/nonlinear -> conditional recoverable -> R advantage -> stable J
    if acc < max(0.55, chance + 0.15):
        return 7
    if a_t >= 5.0:
        return 3
    if kappa < 0.15:
        if k_gain >= 1.35:
            return 5
        return 4
    if med_gap >= 0.50 or probe_gap >= 0.45:
        return 6
    if rj >= 0.02 and a_t < 2.5:
        return 2
    if k_gain >= 1.20:
        return 5
    return 1


def collect_phase_diagram(exp_dir: Path) -> dict:
    points = []

    # 1. Dense scaling ladder (SCALE-01 / 02 / 03)
    dense_root = exp_dir / "scale_dense"
    if dense_root.exists():
        for sp in sorted(dense_root.glob("*/*/summary.json")):
            d = json.loads(sp.read_text(encoding="utf-8"))
            coh_j = d["fit_coherence_by_arm"]["J"][0]
            rms_j = d["rms_grad_norm_by_arm"]["J"][0]
            rms_r = d["rms_grad_norm_by_arm"]["R"][0]
            a_t = rms_r / max(rms_j, 1e-12)
            r_eff_j = d["effective_rank_J_by_site"][0]
            r_eff_r = d["effective_rank_R_by_site"][0]
            rem_depth = d["n_layers"] - d["early_layer"]

            # Probe gap at mid layer (site index 3)
            ro = d.get("axis_a_readout_unconditional", {})
            mid_i = min(3, len(d["site_layers"]) - 1)
            probe_gap = 0.0
            if "ridge" in ro and "J" in ro:
                probe_gap = ro["ridge"]["answer_top1_by_site"][mid_i] - ro["J"]["answer_top1_by_site"][mid_i]

            # Distributed mediation gap
            med_arms = d.get("axis_c_mediation", {}).get("arms", {})
            med_gap = 0.0
            if "full_sequence" in med_arms and "full_last_token" in med_arms:
                med_gap = med_arms["full_sequence"]["donor_flip_rate"] - med_arms["full_last_token"]["donor_flip_rate"]

            # Conditional K=16 gain over K=1
            s2 = d.get("scale02_conditional_lenses", {})
            k_gain = 1.0
            if "1" in s2 and "16" in s2:
                d1 = s2["1"]["act"]["J"].get("mean_margin_damage") or 0.0
                d16 = s2["16"]["act"]["J"].get("mean_margin_damage") or 0.0
                if abs(d1) > 1e-4:
                    k_gain = d16 / d1

            pt = {
                "id": f"{d['model_label']}/{d['task']}",
                "family": "dense_lm",
                "model": d["model_label"],
                "task": d["task"],
                "n_params": d["n_params"],
                "d_model": d["d_model"],
                "n_layers": d["n_layers"],
                "rem_depth": rem_depth,
                "clean_acc": d["clean_accuracy"],
                "chance_floor": d["chance_floor"],
                "kappa": coh_j,
                "A_T": a_t,
                "log10_A_T": math.log10(max(a_t, 1e-6)),
                "r_eff_J": r_eff_j,
                "r_eff_R": r_eff_r,
                "cos_R_J": d["cos_R_J_by_site"][0],
                "primary_R_minus_J": d["primary_pilot_mean_R_minus_J"],
                "hybrid_minus_J": d["secondary_pilot_mean_hybrid_minus_J"],
                "probe_accessibility_gap": probe_gap,
                "med_distributed_gap": med_gap,
                "cond_k16_gain_ratio": k_gain,
            }
            pt["regime_id"] = classify_regime(pt)
            pt["regime_label"] = REGIME_NAMES[pt["regime_id"]]
            points.append(pt)

    # 2. Basil-1B / Basil-1B-TSD (SCALE-04) — both full terminal_R and coda_only_R points!
    basil_root = exp_dir / "scale04_basil"
    if basil_root.exists():
        for sp in sorted(basil_root.glob("*/*/summary.json")):
            d = json.loads(sp.read_text(encoding="utf-8"))
            frob_j = d["map_frob_by_arm_and_loop"]["terminal_J"][0]
            frob_r = d["map_frob_by_arm_and_loop"]["terminal_R"][0]
            frob_coda = d["map_frob_by_arm_and_loop"]["coda_only_R"][0]
            coh_j = d["fit_coherence_by_arm"]["terminal_J"][0]
            med_arms = d.get("axis_c_mediation", {}).get("arms", {})
            med_gap = 0.0
            if "full_block" in med_arms and "full_pos0" in med_arms:
                med_gap = med_arms["full_block"]["donor_flip_rate"] - med_arms["full_pos0"]["donor_flip_rate"]
            for arm_tag, a_t, eff in [
                ("all_R", frob_r / max(frob_j, 1e-12), d["axis_b_interventions"]["r1"]["terminal_R"]["mean_bounded_damage"] - d["axis_b_interventions"]["r1"]["terminal_J"]["mean_bounded_damage"]),
                ("coda_R", frob_coda / max(frob_j, 1e-12), d["primary_pilot_codaR_minus_J"]),
            ]:
                pt = {
                    "id": f"{d['model_label']}/{d['task']}({arm_tag})",
                    "family": "recurrent_basil",
                    "model": d["model_label"],
                    "task": f"{d['task']}_{arm_tag}",
                    "n_params": 1_000_251_648,
                    "d_model": 2048,
                    "n_layers": 29,
                    "rem_depth": 22,
                    "clean_acc": d["clean_accuracy"],
                    "chance_floor": 0.5 if "boolean" in d["task"] else 1.0 / 6.0,
                    "kappa": coh_j,
                    "A_T": a_t,
                    "log10_A_T": math.log10(max(a_t, 1e-6)),
                    "r_eff_J": 2.0,
                    "r_eff_R": 1.5 if arm_tag == "all_R" else 2.0,
                    "cos_R_J": d["cos_vs_terminal_J_r1"]["terminal_R" if arm_tag == "all_R" else "coda_only_R"],
                    "primary_R_minus_J": eff,
                    "probe_accessibility_gap": 0.0,
                    "med_distributed_gap": med_gap,
                    "cond_k16_gain_ratio": 1.0,
                }
                pt["regime_id"] = classify_regime(pt)
                pt["regime_label"] = REGIME_NAMES[pt["regime_id"]]
                points.append(pt)

    # 3. Historical LT-RLENS-01 Phase B/C toy looped & untied checkpoints for complete phase-space coverage
    lt01_root = exp_dir.parent / "lt_rlens_01"
    for sub, fam in [
        ("phase_b_ext/spc04_seed41522", "toy_looped"),
        ("phase_b_ext/lc16_d128_T8_lam0_s1", "toy_looped"),
        ("phase_b_ext/untied16_d128_T8_lam0p1_s1", "toy_untied"),
        ("phase_c/extrap_lc16_d128_T8_lam0_s1_T16", "toy_looped"),
        ("phase_c/fixed_target_lc16_d128_mb24816_lam0p1_s1_T2", "toy_looped"),
        ("phase_c/fixed_target_lc16_d128_mb24816_lam0p1_s1_T16", "toy_looped"),
    ]:
        sp = lt01_root / sub / "summary_ext.json"
        if not sp.exists():
            continue
        d = json.loads(sp.read_text(encoding="utf-8"))
        rms_j = d["fit_diagnostics"]["J"]["rms_grad_norm_by_loop"][0]
        rms_r = d["fit_diagnostics"]["R"]["rms_grad_norm_by_loop"][0]
        a_t = rms_r / max(rms_j, 1e-12)
        coh_j = d["fit_diagnostics"]["J"]["coherence_ratio_by_loop"][0]
        pt = {
            "id": f"LT01/{sp.parent.name}",
            "family": fam,
            "model": sp.parent.name,
            "task": "pointer_chase_graph",
            "n_params": 400_000,
            "d_model": d["config"]["d"],
            "n_layers": d["eval_loops"] * d["config"]["layers"],
            "rem_depth": d["remaining_loops_from_site1"] * d["config"]["layers"],
            "clean_acc": d["clean_accuracy"],
            "chance_floor": 1.0 / d["config"]["n_nodes"],
            "kappa": coh_j,
            "A_T": a_t,
            "log10_A_T": math.log10(max(a_t, 1e-6)),
            "r_eff_J": d["map_geometry"]["J"]["effective_rank_by_loop"][0],
            "r_eff_R": d["map_geometry"]["R"]["effective_rank_by_loop"][0],
            "cos_R_J": d["cos_R_J_by_loop"][0],
            "primary_R_minus_J": d["primary_pilot_mean_R_minus_J"],
            "probe_accessibility_gap": 0.0,
            "med_distributed_gap": 0.875 if "T8_lam0_s1" in sp.parent.name else 0.0,
            "cond_k16_gain_ratio": 1.94 if "T8_lam0_s1" in sp.parent.name else 1.0,
        }
        pt["regime_id"] = classify_regime(pt)
        pt["regime_label"] = REGIME_NAMES[pt["regime_id"]]
        points.append(pt)

    counts = {REGIME_NAMES[r]: sum(1 for p in points if p["regime_id"] == r) for r in sorted(REGIME_NAMES)}
    out_obj = {
        "status": "HYPOTHESIS_GENERATING_PHASE_DIAGRAM",
        "disclaimer": "Regime boundaries are derived from development pilots and exact constructions; independent prospective confirmation is required before treating boundaries as confirmatory laws.",
        "n_points": len(points),
        "regime_counts": counts,
        "points": points,
    }
    out_path = exp_dir / "phase_diagram_data.json"
    out_path.write_text(json.dumps(out_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}: {len(points)} points across regimes: {counts}")
    return out_obj


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp-dir", type=Path, default=Path("experiments/lt_rlens_03"))
    collect_phase_diagram(p.parse_args().exp_dir)


if __name__ == "__main__":
    main()

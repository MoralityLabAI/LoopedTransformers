"""Build all publication SVG + PNG figures for LT-RLENS-01 from experiment JSON receipts."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from research_gym.scripts.rlens3050_figures import PALETTE, render_grouped_bar_chart, render_line_chart


def _load(p: Path) -> dict | None:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def build_all_figures(exp_dir: Path) -> list[str]:
    fig_dir = exp_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    # 1. Phase B: Frozen Checkpoint Tournament (loop-1 causal margin damage)
    pb_ckpts = [
        ("SPC04-s22\n(T=3)", "spc04_seed41522"),
        ("SPC04-s23\n(T=3)", "spc04_seed41523"),
        ("Tied lam=0\n(s1, T=8)", "lc16_d128_T8_lam0_s1"),
        ("Tied lam=0\n(s2, T=8)", "lc16_d128_T8_lam0_s2"),
        ("Tied lam=.1\n(s1, T=8)", "lc16_d128_T8_lam0p1_s1"),
        ("Tied lam=1\n(s1, T=8)", "lc16_d128_T8_lam1_s1"),
        ("Untied lam=.1\n(s1, 16blk)", "untied16_d128_T8_lam0p1_s1"),
    ]
    groups_b, arms_b = [], {k: [] for k in ("ctx_vjp", "ctx_relp", "J", "R", "logit", "sham0")}
    for lbl, nm in pb_ckpts:
        d = _load(exp_dir / "phase_b_ext" / nm / "summary_ext.json")
        if d is None:
            continue
        groups_b.append(lbl.replace("\n", " "))
        iv1 = d["intervention_summary"]["1"]
        for k in arms_b:
            arms_b[k].append(iv1[k]["mean_margin_damage"])
    if groups_b:
        stem = fig_dir / "fig1_phase_b_tournament"
        render_grouped_bar_chart(
            stem,
            "Phase B: Loop-1 Causal Margin Damage (Tied vs Untied LOOPSCOPE)",
            "Matched equal-dose (0.1x median cursor norm) ablation at site 1; 64 dev roots/checkpoint (unsealed pilot)",
            groups_b,
            [
                ("ctx_vjp", PALETTE["ctx_vjp"], arms_b["ctx_vjp"]),
                ("ctx_relp", PALETTE["ctx_relp"], arms_b["ctx_relp"]),
                ("J-lens", PALETTE["J"], arms_b["J"]),
                ("R-lens", PALETTE["R"], arms_b["R"]),
                ("Logit lens", PALETTE["logit"], arms_b["logit"]),
                ("Sham-0", PALETTE["sham0"], arms_b["sham0"]),
            ],
            "Mean Margin Damage (logits)",
            width=1280,
            height=580,
        )
        generated.append(stem.name)

    # 2a & 2b. Phase C: Effective Depth (T=2,4,8,16) cos(A_R, A_J) and log10(R_rms / J_rms)
    ts = [2, 4, 8, 16]
    x_labels = [f"T={t} (rem={t-1})" for t in ts]
    pc_families = [
        ("Fixed-target mb lam=0 (acc~99%)", "#1f77b4", "fixed_target_lc16_d128_mb24816_lam0_s1_T"),
        ("Fixed-target mb lam=0.1 (acc=100%)", "#2ca02c", "fixed_target_lc16_d128_mb24816_lam0p1_s1_T"),
        ("Extrap T8-train lam=0", "#d62728", "extrap_lc16_d128_T8_lam0_s1_T"),
        ("Extrap T8-train lam=0.1", "#ff7f0e", "extrap_lc16_d128_T8_lam0p1_s1_T"),
    ]
    cos_series, ratio_series, rank_r_series = [], [], []
    for lbl, col, pref in pc_families:
        cvals, rvals, rkvals = [], [], []
        found_any = False
        for t in ts:
            d = _load(exp_dir / "phase_c" / f"{pref}{t}" / "summary_ext.json")
            if d is None:
                cvals.append(float("nan"))
                rvals.append(float("nan"))
                rkvals.append(float("nan"))
            else:
                found_any = True
                cvals.append(d["cos_R_J_by_loop"][0])
                jrms = d["fit_diagnostics"]["J"]["rms_grad_norm_by_loop"][0]
                rrms = d["fit_diagnostics"]["R"]["rms_grad_norm_by_loop"][0]
                rvals.append(math.log10(max(rrms / max(jrms, 1e-12), 1e-6)))
                rkvals.append(d["map_geometry"]["R"]["effective_rank_by_loop"][0])
        if found_any:
            cos_series.append((lbl, col, cvals))
            ratio_series.append((lbl, col, rvals))
            rank_r_series.append((lbl, col, rkvals))
    if cos_series:
        stem = fig_dir / "fig2a_phase_c_depth_cosine"
        render_line_chart(
            stem,
            "Phase C: Loop-1 cos(A_R, A_J) Decay Across Effective Depth T = 2, 4, 8, 16",
            "Constant-capability multibudget checkpoints (98.4%-100% acc) vs fixed-depth T=8 extrapolation",
            x_labels,
            cos_series,
            "Cosine Similarity cos(A_R[1], A_J[1])",
            hlines=[(0.0, "#666666", "Orthogonal (0.0)")],
        )
        generated.append(stem.name)
        stem2 = fig_dir / "fig2b_phase_c_relp_amplification"
        render_line_chart(
            stem2,
            "Phase C: RelP Backward Norm Amplification log10(rms_R / rms_J) at Loop 1",
            "Detaching LayerNorm scale removes radial damping in tied recurrence, driving spectral blowup",
            x_labels,
            ratio_series,
            "log10(R_rms / J_rms)",
            hlines=[(0.0, "#666666", "Parity 1.0x (log10=0)")],
        )
        generated.append(stem2.name)

    # 3. Phase D: Dense Compact LM Controls (SmolLM2-135M deduped and Qwen3-0.6B)
    smol_dir = "smollm2_135m_dedup" if (exp_dir / "phase_d" / "smollm2_135m_dedup").exists() else "smollm2_135m"
    pd_models = [("SmolLM2-135M", smol_dir), ("Qwen3-0.6B", "qwen3_0p6b")]
    pd_tasks = [("Ptr", "pointer_chase"), ("Reg", "register_overwrite"), ("Bool", "boolean_two_write")]
    groups_d, arms_d = [], {k: [] for k in ("ctx_vjp", "J", "R", "logit", "R_shuf", "sham0")}
    for mlbl, mdir in pd_models:
        for tlbl, tdir in pd_tasks:
            d = _load(exp_dir / "phase_d" / mdir / tdir / "summary.json")
            if d is None:
                continue
            iv = d["interventions"]
            # Pick early site (first key sorted by layer index)
            early_k = sorted(iv.keys(), key=lambda s: int(s.lstrip("L")))[0]
            acc = d["clean_accuracy"]
            groups_d.append(f"{mlbl.split('-')[0]} {tlbl} ({int(round(acc*100))}%)")
            for k in arms_d:
                arms_d[k].append(iv[early_k][k]["mean_margin_damage"])
    if groups_d:
        stem = fig_dir / "fig3_phase_d_dense_lm"
        render_grouped_bar_chart(
            stem,
            "Phase D: Early-Layer Causal Margin Damage in Compact Dense LMs (RMSNorm + SwiGLU)",
            "Candidate-token VJPs on SmolLM2-135M (FP32) & Qwen3-0.6B (BF16); clean accuracy shown in parens",
            groups_d,
            [
                ("ctx_vjp", PALETTE["ctx_vjp"], arms_d["ctx_vjp"]),
                ("J-lens", PALETTE["J"], arms_d["J"]),
                ("R-lens", PALETTE["R"], arms_d["R"]),
                ("Logit lens", PALETTE["logit"], arms_d["logit"]),
                ("R-shuffled", PALETTE["R_shuf"], arms_d["R_shuf"]),
                ("Sham-0", PALETTE["sham0"], arms_d["sham0"]),
            ],
            "Early-Layer Mean Margin Damage (logits)",
            width=1280,
            height=580,
        )
        generated.append(stem.name)

    # 4. Phase E: Basil-1B Recurrent Coda Decomposition (5 arms + logit + ctx_vjp + sham0)
    pe_tasks = [("Reg Overwrite", "register_overwrite"), ("Bool Two-Write", "boolean_two_write"), ("Pointer Chase", "pointer_chase")]
    groups_e = []
    arms_e = {k: [] for k in ("ctx_vjp", "terminal_J", "terminal_R", "core_only_R", "coda_only_R", "next_rec_R", "logit", "sham0")}
    for tlbl, tdir in pe_tasks:
        d = _load(exp_dir / "phase_e" / "basil_1b" / tdir / "summary.json")
        if d is None:
            continue
        acc = d["clean_accuracy"]
        groups_e.append(f"Basil {tlbl} r1 ({int(round(acc*100))}%)")
        r1 = d["intervention_summary"]["r1"]
        for k in arms_e:
            arms_e[k].append(r1[k]["mean_margin_damage"])
    if groups_e:
        stem = fig_dir / "fig4_phase_e_basil_coda"
        render_grouped_bar_chart(
            stem,
            "Phase E: Basil-1B (P2 C5^4 D7) Loop-1 Recurrent Coda Decomposition",
            "Equal-dose causal damage across Terminal J/R, Core-only R, Coda-only R, Next-Rec R, Logit & Sham",
            groups_e,
            [
                ("ctx_vjp", PALETTE["ctx_vjp"], arms_e["ctx_vjp"]),
                ("Term J", PALETTE["terminal_J"], arms_e["terminal_J"]),
                ("Term R", PALETTE["terminal_R"], arms_e["terminal_R"]),
                ("Core-only R", PALETTE["core_only_R"], arms_e["core_only_R"]),
                ("Coda-only R", PALETTE["coda_only_R"], arms_e["coda_only_R"]),
                ("Next-Rec R", "#17a2b8", arms_e["next_rec_R"]),
                ("Logit", PALETTE["logit"], arms_e["logit"]),
                ("Sham-0", PALETTE["sham0"], arms_e["sham0"]),
            ],
            "Loop-1 Mean Margin Damage (logits)",
            width=1280,
            height=580,
        )
        generated.append(stem.name)

    # 5. Phase F: BPD Causal Transfer Mediation (raw donor flip rate across subspaces vs full ceilings)
    pf_runs = [
        ("Tied lam=0 s1", "lc16_d128_T8_lam0_s1_r4_s1"),
        ("Tied lam=0 s7", "lc16_d128_T8_lam0_s1_r4_s7"),
        ("Tied lam=.1 s1", "lc16_d128_T8_lam0p1_s1_r4_s1"),
        ("Tied lam=.1 s7", "lc16_d128_T8_lam0p1_s1_r4_s7"),
        ("SPC04 s1", "spc04_seed41522_r4_s1"),
        ("SPC04 s2", "spc04_seed41522_r4_s2"),
        ("Untied lam=.1 s1", "untied16_d128_T8_lam0p1_s1_r4_s1"),
        ("Untied lam=.1 s7", "untied16_d128_T8_lam0p1_s1_r4_s7"),
    ]
    groups_f = []
    arms_f = {k: [] for k in ("J", "R", "logit", "sham0", "full_cursor", "full_residual")}
    for lbl, rdir in pf_runs:
        d = _load(exp_dir / "phase_f" / rdir / "bpd_summary.json")
        if d is None:
            continue
        groups_f.append(lbl)
        raw = d["changed_answer_raw"]
        for k in arms_f:
            arms_f[k].append(raw[k]["donor_flip_rate"])
    if groups_f:
        stem = fig_dir / "fig5_phase_f_bpd_transfer"
        render_grouped_bar_chart(
            stem,
            "Phase F: BPD Causal Donor Transfer (Changed-Answer Donor Flip Rate)",
            "Rank-4 J/R/Logit/Sham cursor projections vs Full-Cursor and Full-Residual ceilings (64 paired worlds)",
            groups_f,
            [
                ("J (rank-4)", PALETTE["J"], arms_f["J"]),
                ("R (rank-4)", PALETTE["R"], arms_f["R"]),
                ("Logit (rank-4)", PALETTE["logit"], arms_f["logit"]),
                ("Sham-0 (rank-4)", PALETTE["sham0"], arms_f["sham0"]),
                ("Full Cursor", PALETTE["full_cursor"], arms_f["full_cursor"]),
                ("Full Residual", PALETTE["full_residual"], arms_f["full_residual"]),
            ],
            "Donor-Specific Answer Flip Rate",
            width=1280,
            height=580,
        )
        generated.append(stem.name)

    return generated


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", default="experiments/lt_rlens_01")
    args = ap.parse_args()
    gen = build_all_figures(Path(args.exp_dir))
    print(f"Generated {len(gen)} figure pairs (SVG+PNG): {gen}")


if __name__ == "__main__":
    main()

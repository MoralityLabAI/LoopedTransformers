"""Generate all 8 publication SVG + PNG figures for LT-RLENS-03."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from PIL import Image, ImageDraw

from research_gym.scripts.rlens3050_figures import (
    PALETTE,
    _esc,
    _hex_to_rgb,
    _load_font,
    render_grouped_bar_chart,
    render_line_chart,
)


REGIME_COLORS = {
    1: "#1f77b4",  # R1 Stable J
    2: "#2ca02c",  # R2 Stable R / coda-R
    3: "#d62728",  # R3 Instability A_T >> 1
    4: "#ff7f0e",  # R4 Context cancellation
    5: "#17becf",  # R5 Conditional linear recoverable
    6: "#9467bd",  # R6 Nonlinear / distributed
    7: "#7f7f7f",  # R7 Insufficient capability
}

REGIME_SHORT = {
    1: "R1: Stable J",
    2: "R2: Stable R/coda-R",
    3: "R3: RelP Instability",
    4: "R4: Context Cancel",
    5: "R5: Cond. Linear",
    6: "R6: Nonlin/Distrib",
    7: "R7: Low Capability",
}


def render_phase_diagram(out_stem: Path, points: list[dict], width: int = 1280, height: int = 640) -> None:
    """Render 2D dimensionless interpretability phase diagram in (log10 A_T, kappa) space (SVG + PNG)."""
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    ml, mr, mt, mb = 95, 65, 85, 130
    pw, ph = width - ml - mr, height - mt - mb

    xs = [p["log10_A_T"] for p in points if math.isfinite(p["log10_A_T"])]
    xmin = min(-0.35, min(xs) - 0.15) if xs else -0.3
    xmax = max(3.3, max(xs) + 0.25) if xs else 3.3
    ymin, ymax = -0.04, 1.08

    x_px = lambda v: ml + pw * (v - xmin) / max(xmax - xmin, 1e-9)
    y_px = lambda v: mt + ph * (1.0 - (v - ymin) / max(ymax - ymin, 1e-9))

    title = "LT-RLENS-03 Interpretability Phase Diagram (Hypothesis-Generating)"
    subtitle = "Dimensionless coordinates: backward amplification log10(A_T) vs population coherence kappa = ||E[g]||^2 / E[||g||^2]"

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{ml}" y="34" font-family="Segoe UI, Arial, sans-serif" font-size="20" font-weight="bold" fill="#111">{_esc(title)}</text>',
        f'<text x="{ml}" y="56" font-family="Segoe UI, Arial, sans-serif" font-size="13" fill="#555">{_esc(subtitle)}</text>',
    ]
    # Shaded regime regions
    x_inst = x_px(math.log10(5.0))
    y_canc = y_px(0.15)
    svg.append(f'<rect x="{x_inst:.1f}" y="{mt}" width="{ml+pw-x_inst:.1f}" height="{ph}" fill="#fee2e2" opacity="0.45"/>')
    svg.append(f'<rect x="{ml}" y="{y_canc:.1f}" width="{x_inst-ml:.1f}" height="{mt+ph-y_canc:.1f}" fill="#ffedd5" opacity="0.45"/>')
    svg.append(f'<text x="{x_inst+8:.1f}" y="{mt+18}" font-family="Segoe UI, Arial, sans-serif" font-size="11.5" fill="#991b1b" font-weight="bold">Instability Zone (A_T &gt;= 5x)</text>')
    svg.append(f'<text x="{ml+8}" y="{y_canc+16:.1f}" font-family="Segoe UI, Arial, sans-serif" font-size="11.5" fill="#9a3412" font-weight="bold">Context Cancellation Zone (kappa &lt; 0.15)</text>')

    # Gridlines
    for xv in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
        if xmin <= xv <= xmax:
            xp = x_px(xv)
            svg.append(f'<line x1="{xp:.1f}" y1="{mt}" x2="{xp:.1f}" y2="{mt+ph}" stroke="#e5e7eb" stroke-width="1"/>')
            svg.append(f'<text x="{xp:.1f}" y="{mt+ph+22}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#333">{xv:.1f} ({10**xv:.0f}x)</text>')
    for yv in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        yp = y_px(yv)
        svg.append(f'<line x1="{ml}" y1="{yp:.1f}" x2="{ml+pw}" y2="{yp:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        svg.append(f'<text x="{ml-10}" y="{yp+4:.1f}" text-anchor="end" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#333">{yv:.1f}</text>')

    svg.append(f'<line x1="{x_inst:.1f}" y1="{mt}" x2="{x_inst:.1f}" y2="{mt+ph}" stroke="#dc2626" stroke-width="1.5" stroke-dasharray="6,4"/>')
    svg.append(f'<line x1="{ml}" y1="{y_canc:.1f}" x2="{x_inst:.1f}" y2="{y_canc:.1f}" stroke="#ea580c" stroke-width="1.5" stroke-dasharray="6,4"/>')
    svg.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="#222" stroke-width="1.4"/>')
    svg.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#222" stroke-width="1.4"/>')
    svg.append(f'<text x="{ml+pw/2:.1f}" y="{mt+ph+46}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="13" fill="#222">Backward Norm Amplification log10(A_T = rms_R / rms_J)</text>')
    svg.append(f'<text x="26" y="{mt+ph/2:.1f}" transform="rotate(-90 26 {mt+ph/2:.1f})" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="13" fill="#222">Population Coherence kappa</text>')

    img = Image.new("RGB", (width, height), (255, 255, 255))
    dr = ImageDraw.Draw(img)
    f_t, f_s, f_l, f_sm = _load_font(20), _load_font(13), _load_font(12), _load_font(10)
    dr.text((ml, 14), title, fill=(17, 17, 17), font=f_t)
    dr.text((ml, 42), subtitle, fill=(85, 85, 85), font=f_s)
    dr.rectangle([int(x_inst), mt, ml + pw, mt + ph], fill=(254, 240, 240))
    dr.rectangle([ml, int(y_canc), int(x_inst), mt + ph], fill=(255, 245, 232))
    dr.text((int(x_inst) + 8, mt + 6), "Instability Zone (A_T >= 5x)", fill=(153, 27, 27), font=f_sm)
    dr.text((ml + 8, int(y_canc) + 6), "Context Cancellation Zone (kappa < 0.15)", fill=(154, 52, 18), font=f_sm)
    for xv in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
        if xmin <= xv <= xmax:
            xp = int(round(x_px(xv)))
            dr.line([(xp, mt), (xp, mt + ph)], fill=(229, 231, 235), width=1)
            dr.text((xp - 22, mt + ph + 10), f"{xv:.1f} ({10**xv:.0f}x)", fill=(51, 51, 51), font=f_sm)
    for yv in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        yp = int(round(y_px(yv)))
        dr.line([(ml, yp), (ml + pw, yp)], fill=(229, 231, 235), width=1)
        dr.text((ml - 34, yp - 7), f"{yv:.1f}", fill=(51, 51, 51), font=f_l)
    dr.line([(ml, mt + ph), (ml + pw, mt + ph)], fill=(34, 34, 34), width=2)
    dr.line([(ml, mt), (ml, mt + ph)], fill=(34, 34, 34), width=2)
    dr.text((ml + pw // 2 - 190, mt + ph + 34), "Backward Norm Amplification log10(A_T = rms_R / rms_J)", fill=(34, 34, 34), font=f_l)
    dr.text((12, mt - 18), "kappa", fill=(34, 34, 34), font=f_l)

    # Plot points
    labeled_keys = set()
    for p in points:
        xp = x_px(p["log10_A_T"])
        yp = y_px(p["kappa"])
        rid = p["regime_id"]
        col = REGIME_COLORS[rid]
        rad = 6.0 if p["family"] in ("recurrent_basil", "toy_looped") else 5.0
        svg.append(f'<circle cx="{xp:.1f}" cy="{yp:.1f}" r="{rad:.1f}" fill="{col}" stroke="#111" stroke-width="0.9" opacity="0.88"/>')
        rgb = _hex_to_rgb(col)
        dr.ellipse([xp - rad, yp - rad, xp + rad, yp + rad], fill=rgb, outline=(17, 17, 17))
        # Annotate standout landmark points sparingly to prevent overlap
        short_lbl = None
        left_align = False
        if "T8_lam0_s1_T16" in p["id"]:
            short_lbl = "T8_lam0 T=16 (1401x)"; left_align = True
        elif "T8_lam0_s1" in p["id"] and "T16" not in p["id"]:
            short_lbl = "T8_lam0 T=8 (39x)"
        elif "Basil-1B/register_overwrite_fs(all_R)" in p["id"] and "basil_all" not in labeled_keys:
            short_lbl = "Basil-1B reg all-R (6.3x)"; labeled_keys.add("basil_all")
        elif "Basil-1B/register_overwrite_fs(coda_R)" in p["id"] and "basil_coda" not in labeled_keys:
            short_lbl = "Basil-1B reg coda-R"; labeled_keys.add("basil_coda")
        elif "Qwen3-4B/register" in p["id"]:
            short_lbl = "Qwen3-4B reg"
        elif "SmolLM2-1.7B/register" in p["id"]:
            short_lbl = "SmolLM2-1.7B reg"
        elif "spc04" in p["id"]:
            short_lbl = "SPC-04 T=3"
        if short_lbl:
            tx = (xp - 138) if left_align else min(ml + pw - 155, xp + 9)
            ty = max(mt + 12, yp - 10)
            svg.append(f'<text x="{tx:.1f}" y="{ty:.1f}" font-family="Segoe UI, Arial, sans-serif" font-size="10.5" fill="#111">{_esc(short_lbl)}</text>')
            dr.text((int(tx), int(ty) - 8), short_lbl, fill=(17, 17, 17), font=f_sm)

    # Legend
    lx, ly = ml, height - 48
    for rid in range(1, 8):
        col = REGIME_COLORS[rid]
        lbl = REGIME_SHORT[rid]
        svg.append(f'<circle cx="{lx+6}" cy="{ly-5}" r="5.5" fill="{col}" stroke="#111" stroke-width="0.8"/>')
        svg.append(f'<text x="{lx+17}" y="{ly-1}" font-family="Segoe UI, Arial, sans-serif" font-size="11.5" fill="#222">{_esc(lbl)}</text>')
        dr.ellipse([lx + 1, ly - 10, lx + 11, ly], fill=_hex_to_rgb(col), outline=(17, 17, 17))
        dr.text((lx + 17, ly - 11), lbl, fill=(34, 34, 34), font=f_l)
        lx += max(145, 28 + 7 * len(lbl))
        if lx > width - 160:
            lx = ml
            ly += 22

    svg.append("</svg>")
    out_stem.with_suffix(".svg").write_text("\n".join(svg) + "\n", encoding="utf-8")
    img.save(out_stem.with_suffix(".png"))


def _load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def build_all_figures(exp_dir: Path) -> list[str]:
    fig_dir = exp_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    gen = []

    # Fig 1: LTB-02 Conditional Lens Capacity S_K vs K across d
    ltb02 = _load(exp_dir / "math" / "ltb02_conditional_capacity.json")
    if ltb02:
        Ks = [1, 2, 4, 8, 16, 32, 64]
        x_lbls = [f"K={k}" for k in Ks]
        grid = {(r["d"], r["K"]): r for r in ltb02["isotropic_grid"]}
        series = [
            ("Exact bound d=16 sqrt(2lnK/d)", "#1f77b4", [grid[(16, k)]["exact_subgaussian_upper"] for k in Ks]),
            ("MC oracle d=16", "#17becf", [grid[(16, k)]["mc_kmeans_bank_oracle_route"] for k in Ks]),
            ("Exact bound d=64", "#d62728", [grid[(64, k)]["exact_subgaussian_upper"] for k in Ks]),
            ("MC oracle d=64", "#ff7f0e", [grid[(64, k)]["mc_kmeans_bank_oracle_route"] for k in Ks]),
            ("Exact bound d=256", "#2ca02c", [grid[(256, k)]["exact_subgaussian_upper"] for k in Ks]),
            ("MC label-free d=64", "#9467bd", [grid[(64, k)]["mc_labelfree_feature_route"] for k in Ks]),
        ]
        stem = fig_dir / "fig1_ltb02_capacity_bounds"
        render_line_chart(
            stem,
            "LTB-02: Conditional Lens Capacity S_K vs Bank Size K Across Dimension d",
            "Exact finite-d sub-Gaussian upper bound sqrt(2 ln K / d) vs Monte Carlo oracle and label-free routing",
            x_lbls, series, "Expected Signed Sensitivity S_K",
        )
        gen.append(stem.name)

    # Fig 2: LTB-04 Three Dimension-Scaling Regimes of RelP Instability
    ltb04 = _load(exp_dir / "math" / "ltb04_instability_at_scale.json")
    if ltb04:
        dims = [r["d"] for r in ltb04["width_independent_instability"]]
        x_lbls = [f"d={d}" for d in dims]
        series = [
            ("Width-independent (T=8, log10 ratio)", "#d62728", [math.log10(r["ratio_R0_over_J_T8"]) for r in ltb04["width_independent_instability"]]),
            ("Growing with d (T=4, log10 ratio)", "#ff7f0e", [math.log10(r["ratio_R0_over_J_T4"]) for r in ltb04["growing_instability_with_d"]]),
            ("Vanishing with d (T=8, log10 ratio)", "#2ca02c", [math.log10(max(r["ratio_R0_over_J_T8"], 1.0)) for r in ltb04["vanishing_instability_with_d"]]),
        ]
        stem = fig_dir / "fig2_ltb04_instability_scaling"
        render_line_chart(
            stem,
            "LTB-04: Three Exact Dimension-Scaling Regimes of Relevance Amplification",
            "log10(||R_0^T|| / ||J^T||) across dimension d: width-invariant (3^8), d-growing, and O(1/d)-vanishing families",
            x_lbls, series, "log10 Amplification Ratio (R0 / J)",
            hlines=[(0.0, "#666666", "Parity (log10 = 0)")],
        )
        gen.append(stem.name)

    # Fig 3: Native LT-RLENS-02 SRT-01/02/03 CUDA Factorial Decomposition
    srt_root = exp_dir / "srt_integration"
    if srt_root.exists():
        groups_s, arms_s = [], {k: [] for k in ("J", "GELU_only", "LN_only", "R", "a25", "a50", "a75")}
        for T in (2, 4, 8, 16):
            sd = _load(srt_root / f"srt_T{T}" / "summary.json")
            if sd:
                groups_s.append(f"T={T} (rem={T-1})")
                j_ref = max(abs(sd["mean_damage"]["J"]), 1e-4)
                for k in arms_s:
                    # Normalize by J at T=2,4,8 so all 4 horizons are readable, or show raw damage at T=4,8!
                    arms_s[k].append(sd["mean_damage"][k] / j_ref if T in (2, 4, 8) else sd["mean_damage"][k] * 100.0)
        # Better: plot T=4 and T=8 normalized recovery ratio (damage / J_damage) cleanly!
        g_norm, a_norm = [], {k: [] for k in ("J", "GELU_only", "LN_only", "R", "a25", "a50", "a75")}
        for T in (2, 4, 8):
            sd = _load(srt_root / f"srt_T{T}" / "summary.json")
            if sd:
                g_norm.append(f"T={T} (J={sd['mean_damage']['J']:.2f})")
                jr = sd["mean_damage"]["J"]
                for k in a_norm:
                    a_norm[k].append(sd["mean_damage"][k] / jr)
        if g_norm:
            stem = fig_dir / "fig3_srt_factorial_restoration"
            render_grouped_bar_chart(
                stem,
                "LT-RLENS-02 CUDA SRT-01/02/03: Factorial LN vs GELU & Partial Restoration",
                "Loop-1 full-state damage relative to exact J (100% acc mb24816_lam0p1, 64 dev roots); LN_only drives degradation",
                g_norm,
                [
                    ("J (1,1)", "#1f77b4", a_norm["J"]),
                    ("GELU_only (1,0)", "#17becf", a_norm["GELU_only"]),
                    ("LN_only (0,1)", "#ff7f0e", a_norm["LN_only"]),
                    ("R (0,0)", "#d62728", a_norm["R"]),
                    ("a25 (0.25,0)", "#9467bd", a_norm["a25"]),
                    ("a50 (0.50,0)", "#2ca02c", a_norm["a50"]),
                    ("a75 (0.75,0)", "#8c564b", a_norm["a75"]),
                ],
                "Relative Causal Damage (arm / J)",
                hlines=[(1.0, "#1f77b4", "Exact J parity (1.0)")],
            )
            gen.append(stem.name)

    # Fig 4: SCALE-01 Within-Family Scaling Curves (R-J and Hybrid-J vs Model Scale)
    model_order = [
        ("Smol2-135M", "smollm2_135m"),
        ("Smol2-360M", "smollm2_360m"),
        ("Qwen3-0.6B", "qwen3_0p6b"),
        ("Smol2-1.7B", "smollm2_1p7b"),
        ("Qwen3-1.7B", "qwen3_1p7b"),
        ("Smol3-3B", "smollm3_3b"),
        ("Qwen3-4B", "qwen3_4b"),
    ]
    g_sc, s_rj_reg, s_rj_bool, s_rj_ctx, s_rj_fact, s_hj_reg = [], [], [], [], [], []
    for mlbl, mdir in model_order:
        p_reg = _load(exp_dir / "scale_dense" / mdir / "register_overwrite" / "summary.json")
        if not p_reg:
            continue
        p_bool = _load(exp_dir / "scale_dense" / mdir / "boolean_two_write" / "summary.json")
        p_ctx = _load(exp_dir / "scale_dense" / mdir / "context_routing" / "summary.json")
        p_fact = _load(exp_dir / "scale_dense" / mdir / "two_hop_factual" / "summary.json")
        g_sc.append(mlbl)
        s_rj_reg.append(p_reg["primary_pilot_mean_R_minus_J"])
        s_hj_reg.append(p_reg["secondary_pilot_mean_hybrid_minus_J"])
        s_rj_bool.append(p_bool["primary_pilot_mean_R_minus_J"] if p_bool else float("nan"))
        s_rj_ctx.append(p_ctx["primary_pilot_mean_R_minus_J"] if p_ctx else float("nan"))
        s_rj_fact.append(p_fact["primary_pilot_mean_R_minus_J"] if p_fact else float("nan"))
    if g_sc:
        stem = fig_dir / "fig4_scale01_dense_scaling_ladder"
        render_grouped_bar_chart(
            stem,
            "SCALE-01: Bounded R-minus-J & Hybrid-minus-J Across Model Scale (135M to 4B)",
            "Primary early-layer bounded margin-damage contrast across SmolLM2 (135M-1.7B) and Qwen3 (0.6B-4B) ladders (64 dev roots)",
            g_sc,
            [
                ("R-J (Register)", "#d62728", s_rj_reg),
                ("Hybrid-J (Register)", "#9467bd", s_hj_reg),
                ("R-J (Boolean)", "#1f77b4", s_rj_bool),
                ("R-J (Ctx Routing)", "#ff7f0e", s_rj_ctx),
                ("R-J (2-Hop Factual)", "#2ca02c", s_rj_fact),
            ],
            "Mean Bounded Effect D (arm - J)",
            hlines=[(0.05, "#2ca02c", "Scientific floor (+0.05)"), (0.0, "#333333", "Zero")],
            width=1280, height=580,
        )
        gen.append(stem.name)

    # Fig 5: Three Independent Axes Separation on register_overwrite across models
    g_ax, ax_ridge_top1, ax_j_top1, ax_ridge_dmg, ax_j_dmg, ax_tok_flip, ax_seq_flip = [], [], [], [], [], [], []
    for mlbl, mdir in model_order:
        d = _load(exp_dir / "scale_dense" / mdir / "register_overwrite" / "summary.json")
        if not d:
            continue
        g_ax.append(mlbl)
        ro = d["axis_a_readout_unconditional"]
        mid_i = min(3, len(d["site_layers"]) - 1)
        ax_ridge_top1.append(ro["ridge"]["answer_top1_by_site"][mid_i])
        ax_j_top1.append(ro["J"]["answer_top1_by_site"][mid_i])
        lk = f"L{d['early_layer']}"
        iv = d["axis_b_interventions"][lk]
        ref_v = max(abs(iv["ctx_vjp"]["mean_margin_damage"]), 1e-4)
        ax_j_dmg.append(iv["J"]["mean_margin_damage"] / ref_v)
        ax_ridge_dmg.append(iv["ridge"]["mean_margin_damage"] / ref_v)
        med = d.get("axis_c_mediation", {}).get("arms", {})
        ax_tok_flip.append(med.get("full_last_token", {}).get("donor_flip_rate", 0.0))
        ax_seq_flip.append(med.get("full_sequence", {}).get("donor_flip_rate", 0.0))
    if g_ax:
        stem = fig_dir / "fig5_three_axes_separation"
        render_grouped_bar_chart(
            stem,
            "Three-Axis Separation: Semantic Probe vs Local Causal Sensitivity vs Mediation",
            "register_overwrite: Axis A (mid top-1), Axis B (early dmg / ctx_vjp), Axis C (L72% donor flip: token vs sequence)",
            g_ax,
            [
                ("Axis A: Ridge Top-1", "#9467bd", ax_ridge_top1),
                ("Axis A: J Top-1", "#17becf", ax_j_top1),
                ("Axis B: J / ctx_vjp", "#1f77b4", ax_j_dmg),
                ("Axis B: Ridge / ctx_vjp", "#e377c2", ax_ridge_dmg),
                ("Axis C: Last-Tok Flip", "#ff7f0e", ax_tok_flip),
                ("Axis C: Full-Seq Flip", "#2ca02c", ax_seq_flip),
            ],
            "Normalized Rate / Ratio [0, 1]",
            width=1280, height=580,
        )
        gen.append(stem.name)

    # Fig 6: SCALE-02 Conditional Lenses across K = 1, 2, 4, 8, 16 (matched register_overwrite scaling!)
    s2_series = []
    Ks_str = ["1", "2", "4", "8", "16"]
    for lbl, col, path_rel in [
        ("Smol2-135M (act)", "#1f77b4", "scale_dense/smollm2_135m/register_overwrite/summary.json"),
        ("Smol2-1.7B (act)", "#17becf", "scale_dense/smollm2_1p7b/register_overwrite/summary.json"),
        ("Qwen3-0.6B (act)", "#d62728", "scale_dense/qwen3_0p6b/register_overwrite/summary.json"),
        ("Qwen3-1.7B (act)", "#9467bd", "scale_dense/qwen3_1p7b/register_overwrite/summary.json"),
        ("Qwen3-4B (act)", "#2ca02c", "scale_dense/qwen3_4b/register_overwrite/summary.json"),
        ("Qwen3-1.7B (random K)", "#7f7f7f", "scale_dense/qwen3_1p7b/register_overwrite/summary.json"),
    ]:
        d = _load(exp_dir / path_rel)
        if not d or "scale02_conditional_lenses" not in d:
            continue
        s2 = d["scale02_conditional_lenses"]
        rk = "rand" if "random" in lbl else "act"
        base = s2.get("1", {}).get(rk, {}).get("J", {}).get("mean_margin_damage") or 1.0
        if abs(base) < 1e-4:
            base = 1.0
        vals = [((s2.get(k, {}).get(rk, {}).get("J", {}).get("mean_margin_damage") or float("nan")) / base) for k in Ks_str]
        s2_series.append((lbl, col, vals))
    if s2_series:
        stem = fig_dir / "fig6_scale02_conditional_lenses"
        render_line_chart(
            stem,
            "SCALE-02: Conditional Lens Gain (K-Cluster / K=1 Damage Ratio) Across Scale",
            "register_overwrite (100% acc): label-free activation k-means routing vs equal-K random partitioning (early J-lens)",
            [f"K={k}" for k in Ks_str], s2_series, "Relative Causal Damage (K / K=1)",
            hlines=[(1.0, "#666666", "Averaged K=1 baseline")],
        )
        gen.append(stem.name)

    # Fig 7: SCALE-03 Subspace Transport Retention Outside Unembedding Span
    s3_ranks = [2, 4, 8, 16, 32, 64]
    s3_series = []
    for lbl, col, path_rel, key_pref in [
        ("Smol2-135M grad", "#1f77b4", "scale_dense/smollm2_135m/register_overwrite/summary.json", "grad"),
        ("Smol2-135M act", "#aec7e8", "scale_dense/smollm2_135m/register_overwrite/summary.json", "act"),
        ("Qwen3-0.6B grad", "#d62728", "scale_dense/qwen3_0p6b/register_overwrite/summary.json", "grad"),
        ("Qwen3-1.7B grad", "#9467bd", "scale_dense/qwen3_1p7b/register_overwrite/summary.json", "grad"),
        ("Qwen3-4B grad", "#2ca02c", "scale_dense/qwen3_4b/register_overwrite/summary.json", "grad"),
        ("Random (Qwen3-0.6B)", "#7f7f7f", "scale_dense/qwen3_0p6b/register_overwrite/summary.json", "rand"),
    ]:
        d = _load(exp_dir / path_rel)
        if not d or "scale03_subspaces" not in d:
            continue
        sub = d["scale03_subspaces"].get("mid", {})
        vals = [sub.get(f"{key_pref}_r{r}", {}).get("mean_norm_retained_J", float("nan")) for r in s3_ranks]
        s3_series.append((lbl, col, vals))
    # Add Basil-1B r1_core vs r4_precoda grad PCs if present!
    for b_lbl, b_col, b_stag in [("Basil r1 core grad", "#ff7f0e", "r1_core"), ("Basil r4 pre-coda grad", "#8c564b", "r4_precoda")]:
        b_files = list((exp_dir / "scale04_basil" / "basil_1b").glob("*/summary.json")) if (exp_dir / "scale04_basil" / "basil_1b").exists() else []
        if b_files:
            bd = _load(sorted(b_files)[0])
            bsub = bd.get("scale03_basil_subspaces", {}).get(b_stag, {})
            if bsub:
                s3_series.append((b_lbl, b_col, [bsub.get(f"grad_r{r}", float("nan")) for r in s3_ranks]))
    if s3_series:
        stem = fig_dir / "fig7_scale03_subspace_retention"
        render_line_chart(
            stem,
            "SCALE-03: Terminal Transport Norm Retained by Subspace Rank r (2 to 64)",
            "Gradient PCs recover >80% of terminal transport at tiny rank r=4-8 while unembedding/activation/random subspaces miss it",
            [f"r={r}" for r in s3_ranks], s3_series, "Fraction of ctx_vjp Norm Retained",
            hlines=[(0.80, "#2ca02c", "80% retention threshold")],
        )
        gen.append(stem.name)

    # Fig 8: Dimensionless Interpretability Phase Diagram
    pd = _load(exp_dir / "phase_diagram_data.json")
    if pd and pd.get("points"):
        stem = fig_dir / "fig8_interpretability_phase_diagram"
        render_phase_diagram(stem, pd["points"])
        gen.append(stem.name)

    return gen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp-dir", type=Path, default=Path("experiments/lt_rlens_03"))
    gen = build_all_figures(p.parse_args().exp_dir)
    print(f"Generated {len(gen)} figure pairs (SVG+PNG): {gen}")


if __name__ == "__main__":
    main()

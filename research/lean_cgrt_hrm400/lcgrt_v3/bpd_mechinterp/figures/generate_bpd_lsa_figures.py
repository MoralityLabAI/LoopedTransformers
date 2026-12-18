"""Generate publication-grade architectural & mechanistic figures for the
Lean-CGRT v3 authentic BPD mechanistic interpretability campaign.

Loads all plotted experimental metrics programmatically from:
  - ../arm1b/summary.json
  - ../arm2/summary.json
  - ../arm3b/summary.json
and asserts exact agreement with the verified campaign reports before saving
both vector (.svg) and 300-DPI raster (.png) outputs into this directory:
  1. fig1_lcgrt_lsa_bpd_architecture.(svg|png)
  2. fig2_attractor_phase_and_failure_modes.(svg|png)
  3. fig3_domain_circuits_3panel.(svg|png)
  4. fig4_lean_causal_ablations_and_gate_b4.(svg|png)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np


# ---------------------------------------------------------------------------
# Global Typography & Colorblind-Safe Palette (Okabe-Ito + Neutral Slate)
# ---------------------------------------------------------------------------

C_INK = "#1B2A4A"
C_SUBINK = "#475569"
C_BLUE = "#0072B2"       # Healthy identity-centered contractive / Sustaining
C_TEAL = "#009E73"       # Dark fiber ker(P_head) / INFILE / Same-seed aligned
C_AMBER = "#E69F00"      # Radial dial / Transient / Attention boost
C_VERM = "#D55E00"       # Failure mode / Lesion collapse / MLP Hamming
C_PLUM = "#882255"       # Protected Carry (m_step) / Null-space / Gate B4
C_SKY = "#56B4E9"        # Bottleneck / Active detour / Secondary
C_SLATE = "#94A3B8"      # Inert / Sham / Control
C_LIGHT = "#CBD5E1"      # Hairline borders / Inactive
C_BG_BLUE = "#EFF6FF"
C_BG_TEAL = "#ECFDF5"
C_BG_AMBER = "#FFFBEB"
C_BG_VERM = "#FEF2F2"
C_BG_PLUM = "#FDF2F8"
C_BG_SLATE = "#F8FAFC"

SVG_META = {
    "Creator": "lcgrt_v3/bpd_mechinterp/figures/generate_bpd_lsa_figures.py",
    "Date": None,
}


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 10.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "axes.labelweight": "bold",
        "axes.edgecolor": "#64748B",
        "axes.linewidth": 0.9,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.8,
        "mathtext.fontset": "stixsans",
        "svg.fonttype": "none",
        "svg.hashsalt": "lcgrt_v3_bpd_lsa",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def save_dual(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.14, metadata=SVG_META)
    plt.close(fig)
    print(f"  saved {svg_path.name} ({svg_path.stat().st_size // 1024} KB) & {png_path.name} ({png_path.stat().st_size // 1024} KB)")


def load_all_summaries(bpd_root: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    d1 = json.loads((bpd_root / "arm1b" / "summary.json").read_text(encoding="utf-8"))
    d2 = json.loads((bpd_root / "arm2" / "summary.json").read_text(encoding="utf-8"))
    d3 = json.loads((bpd_root / "arm3b" / "summary.json").read_text(encoding="utf-8"))

    # Strict cross-checks against verified report numbers (prevents silent drift)
    assert math.isclose(d1["radial_dial_T16"]["correlations"]["pearson_delta_g_vs_detour_d_g"], 0.5419, abs_tol=1e-3)
    assert d1["causal_ablations"]["conditions"]["baseline_r1.0"]["val_ood_search"]["64"]["certified_closures"] == 24
    assert d1["causal_ablations"]["conditions"]["baseline_r1.25"]["val_ood_search"]["64"]["certified_closures"] == 26
    assert d1["causal_ablations"]["conditions"]["sustaining_top4"]["val_ood_search"]["64"]["certified_closures"] == 18
    assert d1["causal_ablations"]["conditions"]["detour_selective_top4"]["val_ood_search"]["64"]["certified_closures"] == 24
    assert math.isclose(d1["checkpoint_diffs"]["v3b_s17_to_haar_s17"]["coeff_cosine"], 0.8438, abs_tol=1e-3)

    assert math.isclose(
        d2["phase2_taxonomy_carry_circuits"]["LCGRT-v3-Carry_seed17"]["carry_vs_deep_correlations"]["spearman_deep_kl_vs_carry_kl"],
        0.7717, abs_tol=1e-3,
    )
    assert d2["phase2_taxonomy_carry_circuits"]["LCGRT-v3-Carry_seed29"]["role_counts_sensitivity_1e3_r1.5"]["val_deep_ood_K8"]["transient"] == 20
    assert d2["phase3_seed17_causal_ablations"]["by_k"]["4"]["sustaining"]["eval"]["val_deep_ood"]["24"]["b1"] == 0.275
    assert d2["phase3_seed17_causal_ablations"]["by_k"]["4"]["carry_top"]["eval"]["val_backtrack_pure_carry"]["24"]["true_hub_recall"] == 0.0

    assert d3["live_lean_causal_ablations"]["policies"]["baseline"]["valid@1_count"] == 31
    assert d3["live_lean_causal_ablations"]["policies"]["ablate_sustaining_k4"]["valid@1_count"] == 20
    assert math.isclose(
        d3["live_lean_causal_ablations"]["paired_vs_baseline"]["ablate_sustaining_k4"]["valid1_mcnemar_p"],
        0.0074, abs_tol=1e-4,
    )
    assert math.isclose(
        d3["mathlib_specialization_atlas"]["lcgrt_v3b_loop_seed17"]["separation_summary"]["key_provenance_spearmans"]["local_hyp_pos__vs__infile_pos"],
        -0.694, abs_tol=1e-3,
    )
    return d1, d2, d3


# ---------------------------------------------------------------------------
# Helpers for clean schematics
# ---------------------------------------------------------------------------

def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str = C_BG_SLATE,
    ec: str = C_INK,
    lw: float = 1.3,
    ls: str = "-",
    rounding: float = 0.08,
    zorder: int = 2,
) -> FancyBboxPatch:
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def draw_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    color: str = C_INK,
    lw: float = 1.5,
    rad: float = 0.0,
    ls: str = "-",
    ms: float = 12.0,
    zorder: int = 5,
) -> None:
    arr = FancyArrowPatch(
        p0, p1,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=color, linewidth=lw, linestyle=ls, mutation_scale=ms / 10.0, zorder=zorder,
    )
    ax.add_patch(arr)


# ---------------------------------------------------------------------------
# Figure 1: LCGRT-v3B Architecture in Exact LSA Notation + BPD Anatomy
# ---------------------------------------------------------------------------

def make_fig1(d1: dict[str, Any], d2: dict[str, Any], d3: dict[str, Any], out_dir: Path) -> None:
    # Generous 16.8 x 8.8 canvas (1 data unit = 1 inch) so every box has wide margins
    fig, ax = plt.subplots(figsize=(16.8, 8.8))
    ax.set_xlim(0.0, 16.8)
    ax.set_ylim(0.0, 8.8)
    ax.axis("off")

    # Title banner
    ax.text(
        0.25, 8.56,
        "Figure 1. LCGRT-v3B Recurrent Loop Architecture in Exact LSA Notation & BPD Functional Anatomy",
        fontsize=12.6, fontweight="bold", color=C_INK, va="top",
    )
    ax.text(
        0.25, 8.20,
        "Shared SandwichBlock core (4 RMSNorms, 64 BPD components) + identity-centered contractive adapter + orthogonal dark-fiber readout + protected steering hooks",
        fontsize=8.8, color=C_SUBINK, va="top",
    )

    # ------------------------------------------------------------------
    # ZONE 1 (x: 0.25 .. 3.45, w=3.20): Prelude & Protected Carry
    # ------------------------------------------------------------------
    draw_box(ax, 0.25, 6.00, 3.20, 1.55, fc=C_BG_SLATE, ec=C_INK, lw=1.35, rounding=0.13)
    ax.text(1.85, 7.38, "0-Hop TokenPrelude", fontsize=9.2, fontweight="bold", color=C_INK, ha="center", va="top")
    ax.text(1.85, 6.94, r"$e = \mathrm{TokenPrelude}(x)$", fontsize=9.0, color=C_INK, ha="center", va="center")
    ax.text(1.85, 6.38, "Proof-graph nodes + edge types\nK core loops = exact K hops", fontsize=7.6, color=C_SUBINK, ha="center", va="center")

    draw_box(ax, 0.25, 3.05, 3.20, 2.35, fc=C_BG_PLUM, ec=C_PLUM, lw=1.3, ls="--", rounding=0.13)
    ax.text(1.85, 5.23, "Protected Cross-Step Carry", fontsize=8.8, fontweight="bold", color=C_PLUM, ha="center", va="top")
    ax.text(1.85, 4.94, "(Optional: LCGRT-v3-Carry)", fontsize=7.5, color=C_SUBINK, ha="center", va="top")
    ax.text(
        1.85, 4.38,
        r"$m_{\mathrm{step}} = (1 - g)\odot m_{\mathrm{step}-1} + g\odot w$",
        fontsize=8.2, color=C_INK, ha="center", va="center",
    )
    ax.text(
        1.85, 3.90,
        r"$1 - g \approx 0.92,\;\; w = \tanh(\mathrm{Write}(u))$",
        fontsize=7.8, color=C_SUBINK, ha="center", va="center",
    )
    ax.text(
        1.85, 3.36,
        r"$e_{\mathrm{eff}} = e + W_m\,m_{\mathrm{step}}$" + "\n(injected via W_e; never erased by W_s)",
        fontsize=7.3, fontweight="bold", color=C_PLUM, ha="center", va="center",
    )

    draw_arrow(ax, (1.85, 5.40), (1.85, 6.00), color=C_PLUM, lw=1.35, ls="--")
    ax.text(2.02, 5.70, r"$+W_m m$", fontsize=7.6, color=C_PLUM, ha="left", va="center")

    # ------------------------------------------------------------------
    # ZONE 2 (x: 3.90 .. 7.05, w=3.15): Radial Dial & ContractiveAdapter
    # ------------------------------------------------------------------
    draw_box(ax, 3.90, 5.15, 3.15, 2.40, fc=C_BG_BLUE, ec=C_BLUE, lw=1.6, rounding=0.13)
    ax.text(5.475, 7.38, "Identity-Centered\nContractiveAdapter", fontsize=9.0, fontweight="bold", color=C_BLUE, ha="center", va="top")
    ax.text(
        5.475, 6.50,
        r"$a_k = W_s(r\,s_{k-1}) + W_e\,e_{\mathrm{eff}}$",
        fontsize=8.9, color=C_INK, ha="center", va="center",
    )
    draw_box(ax, 4.10, 5.32, 2.75, 0.84, fc="white", ec=C_BLUE, lw=0.9, rounding=0.08, zorder=3)
    ax.text(
        5.475, 5.92,
        r"$W_s \approx 0.75\,I,\;\; \|W_s\|_2 \leq 0.92$",
        fontsize=7.9, fontweight="bold", color=C_BLUE, ha="center", va="center", zorder=4,
    )
    ax.text(
        5.475, 5.56,
        "SVs > 1 = 0  (no Haar basis spinning)",
        fontsize=7.1, color=C_SUBINK, ha="center", va="center", zorder=4,
    )

    draw_box(ax, 3.90, 3.05, 3.15, 1.45, fc=C_BG_AMBER, ec=C_AMBER, lw=1.35, rounding=0.13)
    ax.text(5.475, 4.34, "Pre-Adapter Radial Dial", fontsize=8.7, fontweight="bold", color="#9A5B00", ha="center", va="top")
    ax.text(5.475, 3.84, r"$\tilde{s}_{k-1} = r \cdot s_{k-1}$   (Probe 3)", fontsize=8.5, color=C_INK, ha="center", va="center")
    ax.text(5.475, 3.34, "r = 1.0 -> 1.25  (+2 OOD Lean proofs)", fontsize=7.3, color=C_SUBINK, ha="center", va="center")

    draw_arrow(ax, (3.45, 6.75), (3.90, 6.75), color=C_INK, lw=1.6)
    ax.text(3.675, 6.95, r"$e_{\mathrm{eff}}$", fontsize=8.6, color=C_INK, ha="center")
    draw_arrow(ax, (5.475, 4.50), (5.475, 5.15), color=C_AMBER, lw=1.6)
    ax.text(5.63, 4.82, r"$r\cdot s_{k-1}$", fontsize=8.0, color="#9A5B00", ha="left", va="center")

    # ------------------------------------------------------------------
    # ZONE 3 (x: 7.50 .. 12.15, w=4.65): Shared Tied SandwichBlock Core
    # ------------------------------------------------------------------
    draw_box(ax, 7.50, 2.85, 4.65, 4.70, fc="#F8FAFC", ec=C_INK, lw=1.7, rounding=0.14)
    ax.text(9.825, 7.40, "Shared Tied SandwichBlock Core  (x K passes)", fontsize=9.1, fontweight="bold", color=C_INK, ha="center", va="top")
    ax.text(9.825, 7.08, "4 RMSNorms/block + Takase scaling (cures 8.5x-15.7x blowup)", fontsize=7.2, color=C_SUBINK, ha="center", va="top")

    # Attention sublayer
    draw_box(ax, 7.72, 5.76, 4.21, 1.12, fc=C_BG_BLUE, ec=C_BLUE, lw=1.25, rounding=0.09, zorder=3)
    ax.text(9.825, 6.75, "Typed-Graph Attention  (core.attn.qkv, core.attn.o)", fontsize=7.8, fontweight="bold", color=C_BLUE, ha="center", va="top", zorder=4)
    ax.text(9.825, 6.32, r"$x' = \mathrm{RMSNorm}_2(a_k + \mathrm{Attn}(\mathrm{RMSNorm}_1(a_k)))$", fontsize=8.0, color=C_INK, ha="center", va="center", zorder=4)
    ax.text(9.825, 5.93, "Anchors 2-7 / 64 sustaining fixed-point hubs", fontsize=7.2, fontweight="bold", color=C_BLUE, ha="center", va="center", zorder=4)

    # SwiGLU sublayer
    draw_box(ax, 7.72, 4.34, 4.21, 1.08, fc=C_BG_SLATE, ec="#64748B", lw=1.15, rounding=0.09, zorder=3)
    ax.text(9.825, 5.29, "SwiGLU MLP  (core.mlp.w12, core.mlp.w3)", fontsize=7.8, fontweight="bold", color=C_INK, ha="center", va="top", zorder=4)
    ax.text(9.825, 4.86, r"$s_k = \mathrm{RMSNorm}_4(x' + \mathrm{SwiGLU}(\mathrm{RMSNorm}_3(x')))$", fontsize=8.0, color=C_INK, ha="center", va="center", zorder=4)
    ax.text(9.825, 4.50, "Mostly inert + Hamming / tactic bottlenecks", fontsize=7.2, color=C_SUBINK, ha="center", va="center", zorder=4)

    draw_arrow(ax, (9.825, 5.76), (9.825, 5.42), color=C_INK, lw=1.3)

    # BPD 64-component anatomy strip
    draw_box(ax, 7.72, 3.02, 4.21, 1.14, fc="white", ec=C_BLUE, lw=1.0, rounding=0.09, zorder=3)
    ax.text(
        9.825, 4.04,
        r"BPD Anatomy:  $W_m(\tau) = \sum_{c=1}^{16} g_{m,\tau,c}\, u_{m,c} v_{m,c}^\top$  (64 shared)",
        fontsize=7.3, fontweight="bold", color=C_INK, ha="center", va="top", zorder=4,
    )
    rc1b = d1["models"]["lcgrt_v3b_loop_s17"]["taxonomy"]["role_counts"]
    bar_roles = (
        [C_BLUE] * rc1b["sustaining"]
        + [C_AMBER] * rc1b["transient"]
        + [C_SKY] * rc1b["bottleneck"]
        + ["#DCE3EC"] * rc1b["inert"]
    )
    bx0, by0, bw_tot, bh = 7.92, 3.40, 3.81, 0.22
    slot_w = bw_tot / 64.0
    for idx, col in enumerate(bar_roles):
        ax.add_patch(Rectangle((bx0 + idx * slot_w, by0), slot_w * 0.85, bh, facecolor=col, edgecolor="none", zorder=4))
    ax.text(
        9.825, 3.16,
        "2-7 Sustaining (Attn)  |  1-2 Trans.  |  4-7 Bottl.  |  78-86% Inert",
        fontsize=6.9, color=C_SUBINK, ha="center", va="center", zorder=4,
    )

    draw_arrow(ax, (7.05, 6.32), (7.50, 6.32), color=C_INK, lw=1.6)
    ax.text(7.275, 6.50, r"$a_k$", fontsize=8.8, color=C_INK, ha="center")

    # ------------------------------------------------------------------
    # ZONE 4 (x: 12.80 .. 16.55, w=3.75): Orthogonal Readout Split
    # ------------------------------------------------------------------
    draw_arrow(ax, (12.15, 5.85), (12.80, 5.85), color=C_INK, lw=1.6)
    ax.text(12.475, 6.06, r"$s_K$", fontsize=9.0, fontweight="bold", color=C_INK, ha="center")

    draw_box(ax, 12.80, 2.65, 3.75, 4.90, fc="white", ec=C_INK, lw=1.35, rounding=0.14)
    ax.text(14.675, 7.40, "Orthogonal Readout Split", fontsize=9.1, fontweight="bold", color=C_INK, ha="center", va="top")
    ax.text(14.675, 7.09, r"$s_K = s_{\mathrm{obs}} \oplus s_{\mathrm{dark}}$  (split_head_fiber)", fontsize=7.6, color=C_SUBINK, ha="center", va="top")

    # Visible Subspace im(P_head)
    draw_box(ax, 13.00, 5.20, 3.35, 1.65, fc=C_BG_BLUE, ec=C_BLUE, lw=1.25, rounding=0.10, zorder=3)
    ax.text(14.675, 6.72, r"Visible Subspace  $\mathrm{im}(P_{\mathrm{head}})$", fontsize=8.2, fontweight="bold", color=C_BLUE, ha="center", va="top", zorder=4)
    ax.text(14.675, 6.38, "16D readout bottleneck (all arms)", fontsize=7.3, color=C_SUBINK, ha="center", va="top", zorder=4)
    ax.text(14.675, 5.92, r"$z = P_{\mathrm{head}}(\mathrm{out\_norm}(s_K))$", fontsize=8.0, color=C_INK, ha="center", va="center", zorder=4)
    ax.text(14.675, 5.42, "Exact linear heads -> policy / premise logits", fontsize=7.0, color=C_INK, ha="center", va="center", zorder=4)

    ax.text(14.675, 5.04, r"$\perp$", fontsize=11.0, fontweight="bold", color=C_INK, ha="center", va="center", zorder=5)

    # Dark Fiber ker(P_head)
    draw_box(ax, 13.00, 2.82, 3.35, 2.08, fc=C_BG_TEAL, ec=C_TEAL, lw=1.35, rounding=0.10, zorder=3)
    ax.text(14.675, 4.78, r"Dark Fiber  $\ker(P_{\mathrm{head}})$", fontsize=8.3, fontweight="bold", color=C_TEAL, ha="center", va="top", zorder=4)
    ax.text(14.675, 4.46, "80D (Arms 1B, 3B)  |  68D (Arm 2)", fontsize=7.4, fontweight="bold", color=C_INK, ha="center", va="top", zorder=4)
    ax.text(14.675, 4.02, "Recurrent private scratchpad\nVisible Gap > 0 (66x depth growth, Arm 2)", fontsize=7.0, color=C_SUBINK, ha="center", va="center", zorder=4)
    draw_box(ax, 13.16, 2.95, 3.03, 0.72, fc="white", ec=C_TEAL, lw=0.9, rounding=0.07, zorder=4)
    ax.text(14.675, 3.46, r"$|\Delta\mathrm{logit}| = 0.000000$  (final-loop exact)", fontsize=7.2, fontweight="bold", color=C_TEAL, ha="center", va="center", zorder=5)
    ax.text(14.675, 3.13, "Mid-loop patch rotates 2.1x-6.2x > sham", fontsize=6.8, color=C_SUBINK, ha="center", va="center", zorder=5)

    # ------------------------------------------------------------------
    # BOTTOM ROW (y: 0.35 .. 2.05) — 3 non-overlapping cards with wide gaps
    # ------------------------------------------------------------------
    # Bottom-Left: Verified Operating Regime (x: 0.25 .. 5.15, w=4.90)
    draw_box(ax, 0.25, 0.35, 4.90, 1.85, fc=C_BG_SLATE, ec=C_LIGHT, lw=1.05, rounding=0.11)
    ax.text(0.45, 2.04, "Verified Cross-Arm Operating Regime (Dev Splits Only)", fontsize=7.9, fontweight="bold", color=C_INK, va="top")
    bullets = [
        "• State-addressed fixed point: Clock Gap <= 0 in all 3 healthy arms.",
        "• Sparse causal core: 2-7 / 64 sustaining Attn hubs drive multi-hop.",
        "• Dark-fiber relay: ker(P_head) invisible at readout, causal in loop.",
        "• Zero-collateral edits: float64 null-space leak <= 9.9e-17.",
    ]
    for i, b in enumerate(bullets):
        ax.text(0.45, 1.68 - i * 0.32, b, fontsize=7.1, color=C_SUBINK, va="top")

    # Bottom-Center: BPD Visit-Decoupled Adapter (x: 5.95 .. 11.45, w=5.50)
    draw_box(ax, 5.95, 0.45, 5.50, 1.50, fc=C_BG_AMBER, ec=C_AMBER, lw=1.35, rounding=0.11)
    ax.text(8.70, 1.80, "BPD Visit-Decoupled Adapter (late_only, r >= K/2)", fontsize=8.0, fontweight="bold", color="#9A5B00", ha="center", va="top")
    ax.text(8.70, 1.28, r"$s_k \leftarrow s_k + W_{\mathrm{up}}\,\mathrm{SiLU}(W_{\mathrm{down}}\,s_k)$   (rank 8, zero-init)", fontsize=7.9, color=C_INK, ha="center", va="center")
    ax.text(8.70, 0.72, "Resolves shallow-vs-deep conflict (+17.5/+28.7 pp Arm 2; -0.31 MAE Arm 1B)", fontsize=6.9, color=C_SUBINK, ha="center", va="center")

    # Loop-back path cleanly in open corridor x=12.40 (between Core 12.15 and Readout/NullSpace 12.80!)
    ax.plot([12.15, 12.40, 12.40], [4.85, 4.85, 1.20], color=C_INK, lw=1.5, zorder=4)
    draw_arrow(ax, (12.40, 1.20), (11.45, 1.20), color=C_INK, lw=1.5)
    ax.plot([5.95, 5.475], [1.20, 1.20], color=C_INK, lw=1.5, zorder=4)
    draw_arrow(ax, (5.475, 1.20), (5.475, 3.05), color=C_INK, lw=1.5)
    ax.text(12.24, 2.38, "Loop\n(k<K)", fontsize=7.0, color=C_SUBINK, ha="right", va="center")
    ax.text(5.32, 2.48, r"$s_{k-1}$", fontsize=8.6, color=C_INK, ha="right", va="center")

    # Bottom-Right: BPD Float64 Tikhonov Null-Space Edit (x: 12.80 .. 16.55, w=3.75 — aligns with Zone 4!)
    draw_box(ax, 12.80, 0.35, 3.75, 1.75, fc=C_BG_PLUM, ec=C_PLUM, lw=1.35, rounding=0.11)
    ax.text(14.675, 1.96, "BPD Null-Space Readout Edit", fontsize=7.7, fontweight="bold", color=C_PLUM, ha="center", va="top")
    ax.text(14.675, 1.69, "(float64 Tikhonov solver)", fontsize=6.9, color=C_SUBINK, ha="center", va="top")
    ax.text(
        14.675, 1.26,
        r"$D = N(X_{\mathrm{new}} N)^+_\mu R,\;\; W_{\mathrm{new}} = W + D^\top$",
        fontsize=7.3, color=C_INK, ha="center", va="center",
    )
    ax.text(
        14.675, 0.70,
        r"$\mathrm{keep\_leak} \sim 10^{-17}$ on $X_{\mathrm{keep}}$" + "\n4.3x-44.9x < unprotected SVD",
        fontsize=6.8, color=C_SUBINK, ha="center", va="center",
    )
    # Clean curved dashed arrow along right margin from Null-space edit into Visible readout head
    draw_arrow(ax, (16.55, 1.25), (16.35, 6.00), color=C_PLUM, lw=1.45, rad=0.16, ls="--")

    save_dual(fig, out_dir, "fig1_lcgrt_lsa_bpd_architecture")


# ---------------------------------------------------------------------------
# Figure 2: Attractor Phase Plane & 64-Component Taxonomy Breakdown
# ---------------------------------------------------------------------------

def make_fig2(d1: dict[str, Any], d2: dict[str, Any], d3: dict[str, Any], out_dir: Path) -> None:
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(14.8, 6.5), gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.34})

    # === PANEL A: Clock Gap vs Visible Gap Phase Plane ===
    a1_v3b = [
        (d1["models"]["lcgrt_v3b_loop_s17"]["ci_gaps_full"]["val_ood_T8"]["clock_gap_recon"],
         d1["models"]["lcgrt_v3b_loop_s17"]["ci_gaps_full"]["val_ood_T8"]["visible_gap_recon"]),
        (d1["models"]["lcgrt_v3b_loop_s17"]["ci_gaps_full"]["val_ood_T16"]["clock_gap_recon"],
         d1["models"]["lcgrt_v3b_loop_s17"]["ci_gaps_full"]["val_ood_T16"]["visible_gap_recon"]),
    ]
    a1_haar = [
        (d1["models"]["haar_loop_s17"]["ci_gaps_full"]["val_ood_T8"]["clock_gap_recon"],
         d1["models"]["haar_loop_s17"]["ci_gaps_full"]["val_ood_T8"]["visible_gap_recon"]),
        (d1["models"]["haar_loop_s17"]["ci_gaps_full"]["val_ood_T16"]["clock_gap_recon"],
         d1["models"]["haar_loop_s17"]["ci_gaps_full"]["val_ood_T16"]["visible_gap_recon"]),
    ]

    def _a2_traj(label: str) -> list[tuple[float, float]]:
        reg = d2["phase1_bpd_and_gaps"][label]["ci_gaps_by_regime"]
        return [
            (reg[r]["gaps"]["clock_gap_recon"], reg[r]["gaps"]["visible_gap_recon"])
            for r in ["val_deep_ood_K8", "val_deep_ood_K16", "val_deep_ood_K24"]
        ]

    a2_s17 = _a2_traj("LCGRT-v3-Carry_seed17")
    a2_s29 = _a2_traj("LCGRT-v3-Carry_seed29")
    a2_nws = _a2_traj("Naive-WarmStart-Carry_seed17")

    ivh = d3["identity_vs_haar_comparison"]
    a3_v3b = [(ivh["t6_clock_gap_v3b"], ivh["t6_visible_gap_v3b"]), (ivh["ood_t12_clock_gap_v3b"], ivh["ood_t12_visible_gap_v3b"])]
    a3_haar = [(ivh["t6_clock_gap_haar"], ivh["t6_visible_gap_haar"]), (ivh["ood_t12_clock_gap_haar"], ivh["ood_t12_visible_gap_haar"])]

    axA.set_xscale("symlog", linthresh=0.004, linscale=1.35)
    axA.set_yscale("symlog", linthresh=0.004, linscale=1.35)
    axA.set_xlim(-0.0056, 0.72)
    axA.set_ylim(-0.72, 0.045)

    # Quadrant shading
    axA.fill_between([-0.0056, 0.0], 0.0, 0.045, color=C_BG_TEAL, alpha=0.78, zorder=0)
    axA.fill_between([0.0, 0.72], 0.0, 0.045, color=C_BG_AMBER, alpha=0.52, zorder=0)
    axA.fill_between([0.0, 0.72], -0.72, 0.0, color=C_BG_VERM, alpha=0.52, zorder=0)

    axA.axvline(0.0, color=C_INK, lw=1.1, ls="--", zorder=1)
    axA.axhline(0.0, color=C_INK, lw=1.1, ls="--", zorder=1)
    axA.grid(True, which="major", color="#CBD5E1", lw=0.6, alpha=0.7, zorder=0)

    # Clean, collision-free quadrant titles (away from all data points & callouts)
    axA.text(-0.0053, 0.038, "HEALTHY ATTRACTOR\nState-addressed (Clock<=0)\n+ Dark-fiber relay (Vis>0)",
             fontsize=6.7, fontweight="bold", color="#046C4E", va="top", ha="left")
    axA.text(0.62, 0.038, "CLOCK SPINNING\n(Clock > 0, Vis > 0)",
             fontsize=7.3, fontweight="bold", color="#9A5B00", va="top", ha="right")
    axA.text(0.62, -0.0012, "TOXIC DARK-FIBER DRIFT &\nCONTRACTIVE DECAY (Clock > 0, Vis < 0)",
             fontsize=7.2, fontweight="bold", color="#9B2C00", va="top", ha="right")

    def _plot_traj(pts: list[tuple[float, float]], color: str, marker: str, label: str, ls: str = "-", ms: float = 6.5) -> None:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        axA.plot(xs, ys, color=color, lw=2.0, ls=ls, zorder=3, label=label)
        for idx, (x, y) in enumerate(pts):
            size = ms * (1.28 if idx == len(pts) - 1 else 0.92)
            edge = C_INK if idx == len(pts) - 1 else "white"
            axA.plot(x, y, marker=marker, markersize=size, color=color, markeredgecolor=edge, markeredgewidth=0.9, zorder=4)
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            if math.hypot(x1 - x0, y1 - y0) > 4e-4:
                axA.annotate(
                    "", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5, shrinkA=5, shrinkB=5),
                    zorder=4,
                )

    _plot_traj(a1_v3b, C_BLUE, "o", "Arm 1B v3B-Loop (T=8->16)")
    _plot_traj(a2_s17, C_TEAL, "s", "Arm 2 v3-Carry s17 (K=8->16->24)")
    _plot_traj(a3_v3b, C_SKY, "D", "Arm 3B v3B-Loop (T=6->12)")
    _plot_traj(a1_haar, C_AMBER, "^", "Arm 1B Haar-Loop (T=8->16)", ls="--")
    _plot_traj(a3_haar, "#B7791F", "v", "Arm 3B v3-Haar (T=6->12)", ls=":")
    _plot_traj(a2_s29, C_VERM, "X", "Arm 2 v3-Carry s29 (K=8->16->24)", ls="--", ms=7.2)
    _plot_traj(a2_nws, C_PLUM, "P", "Arm 2 Naive-WS (K=8->16->24)", ls="-.", ms=7.2)

    # Zero-overlap callouts placed in wide empty whitespace
    axA.annotate(
        "Arm 2 s17 (K=8->16->24)\n66x dark-fiber growth\n(+0.0001 -> +0.0066)",
        xy=a2_s17[-1], xytext=(0.0011, 0.0115),
        fontsize=7.1, fontweight="bold", color="#046C4E",
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=C_TEAL, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.1, connectionstyle="arc3,rad=0.14"),
        zorder=6,
    )
    axA.annotate(
        "Arm 1B v3B\n(2.1x > Haar)",
        xy=a1_v3b[-1], xytext=(-0.0053, 0.0017),
        fontsize=7.0, color=C_BLUE, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_BLUE, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0),
        zorder=6,
    )
    axA.annotate(
        "Arm 3B v3B\n(T=6->12)",
        xy=a3_v3b[-1], xytext=(-0.0052, -0.0055),
        fontsize=7.0, color="#0369A1", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_SKY, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_SKY, lw=1.0),
        zorder=6,
    )
    axA.annotate(
        "Arm 1B Haar\n(clock spinning +0.0041)",
        xy=a1_haar[-1], xytext=(0.018, 0.0052),
        fontsize=7.0, color="#9A5B00", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_AMBER, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.1),
        zorder=6,
    )
    axA.annotate(
        "Arm 2 Seed 29 (K=24)\nDepth conflict + toxic drift\n(+0.0150, -0.0217)",
        xy=a2_s29[-1], xytext=(-0.0051, -0.055),
        fontsize=7.1, color=C_VERM, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=C_VERM, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.1, connectionstyle="arc3,rad=0.14"),
        zorder=6,
    )
    axA.annotate(
        "Naive-WS (K=24)\nContractive memory decay\n(+0.2840, -0.2698)",
        xy=a2_nws[-1], xytext=(-0.0046, -0.45),
        fontsize=7.1, color=C_PLUM, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=C_PLUM, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=C_PLUM, lw=1.15, connectionstyle="arc3,rad=-0.10"),
        zorder=6,
    )

    axA.set_xlabel("Clock Gap = recon(state_only) - recon(state_plus_clock)  [symlog]")
    axA.set_ylabel("Visible Gap = recon(visible_only) - recon(state_only)  [symlog]")
    axA.set_title("A. Cross-Arm Attractor Phase Plane (Healthy vs. 3 Failure Modes)", loc="left", pad=9)
    # Place legend cleanly OUTSIDE below Panel A
    axA.legend(loc="upper center", bbox_to_anchor=(0.48, -0.14), ncol=2, frameon=False, fontsize=7.3, columnspacing=1.0)

    # === PANEL B: 64-Component BPD Taxonomy Stacked Bars ===
    rc1_v3b = d1["models"]["lcgrt_v3b_loop_s17"]["taxonomy"]["role_counts"]
    rc1_car = d1["models"]["lcgrt_v3b_carry_s17"]["taxonomy"]["role_counts"]
    rc1_haar = d1["models"]["haar_loop_s17"]["taxonomy"]["role_counts"]

    rc2_s17 = d2["phase2_taxonomy_carry_circuits"]["LCGRT-v3-Carry_seed17"]["role_counts_sensitivity_1e3_r1.5"]["val_deep_ood_K8"]
    rc2_s17_can = d2["phase2_taxonomy_carry_circuits"]["LCGRT-v3-Carry_seed17"]["role_counts_canonical_1e2"]["val_deep_ood_K16"]
    rc2_s29 = d2["phase2_taxonomy_carry_circuits"]["LCGRT-v3-Carry_seed29"]["role_counts_sensitivity_1e3_r1.5"]["val_deep_ood_K8"]
    rc2_nws = d2["phase2_taxonomy_carry_circuits"]["Naive-WarmStart-Carry_seed17"]["role_counts_sensitivity_1e3_r1.5"]["val_deep_ood_K8"]

    rc3_v3b = d3["models"]["lcgrt_v3b_loop_seed17"]["taxonomy"]["role_counts"]
    rc3_haar = d3["models"]["lcgrt_v3_haar_seed17"]["taxonomy"]["role_counts"]

    rows = [
        ("Arm 1B: v3B-Loop s17", rc1_v3b, "Identity (3.02x amp)"),
        ("Arm 1B: v3B-Carry s17", rc1_car, "Identity (3.36x amp)"),
        ("Arm 1B: Haar-Loop s17", rc1_haar, "o:c0,c1 -> bottleneck"),
        ("Arm 2: v3-Carry s17 (K=8)", rc2_s17, f"K16 1e-2: {rc2_s17_can['sustaining']}S/{rc2_s17_can['inert']}I (246.8x)"),
        ("Arm 2: v3-Carry s29 (K=8)", rc2_s29, "0 S / 20 T churn (10x!)"),
        ("Arm 2: Naive-WS s17 (K=8)", rc2_nws, "Warm-start decay"),
        ("Arm 3B: v3B-Loop s17", rc3_v3b, "Strict: 2 S / 1 B"),
        ("Arm 3B: v3-Haar s17", rc3_haar, "Strict: 0 S / 4 B"),
    ]

    y_pos = [8.4, 7.5, 6.6, 5.2, 4.3, 3.4, 2.0, 1.1]
    role_order = [
        ("sustaining", C_BLUE, "Sustaining"),
        ("transient", C_AMBER, "Transient"),
        ("bottleneck", C_SKY, "Bottleneck"),
        ("inert", "#DCE3EC", "Inert"),
    ]

    for y, (lbl, rc, note) in zip(y_pos, rows):
        assert sum(rc[k] for k, _, _ in role_order) == 64
        left = 0
        for rkey, col, rlabel in role_order:
            val = rc[rkey]
            axB.barh(
                y, val, left=left, height=0.62, color=col,
                edgecolor="white", linewidth=0.9,
                label=rlabel if y == y_pos[0] else None,
                zorder=3,
            )
            if val >= 4:
                tcol = "white" if rkey == "sustaining" else C_INK
                axB.text(left + val / 2.0, y, str(val), fontsize=7.6, fontweight="bold", color=tcol, ha="center", va="center", zorder=4)
            elif val > 0 and rkey in ("sustaining", "transient"):
                tcol = "white" if rkey == "sustaining" else C_INK
                axB.text(left + val / 2.0, y, str(val), fontsize=6.9, fontweight="bold", color=tcol, ha="center", va="center", zorder=4)
            left += val
        ncol = C_VERM if ("20 T" in note or "0 S / 4 B" in note or "o:c0,c1" in note) else (C_PLUM if "decay" in note else C_SUBINK)
        axB.text(65.3, y, note, fontsize=7.3, fontweight=("bold" if ncol != C_SUBINK else "normal"), color=ncol, va="center", ha="left")

    for ydiv in [5.9, 2.7]:
        axB.axhline(ydiv, color=C_LIGHT, lw=0.9, ls=":", zorder=1)

    axB.set_yticks(y_pos)
    axB.set_yticklabels([r[0] for r in rows], fontsize=8.0, color=C_INK)
    axB.set_xlim(0, 94)
    axB.set_xticks([0, 16, 32, 48, 64])
    axB.set_xlabel("Component Count out of 64 Shared Projections (1e-3, 1.5x)")
    axB.set_title("B. 64-Component BPD Taxonomy: Contraction vs. Fragmentation", loc="left", pad=9)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)
    axB.grid(axis="x", color="#E2E8F0", lw=0.7, zorder=0)
    axB.legend(loc="upper center", bbox_to_anchor=(0.38, -0.14), ncol=4, frameon=False, fontsize=7.9)

    fig.suptitle(
        "Figure 2. Cross-Arm BPD Diagnostics Separate State-Addressed Attractors from Clock Spinning, Depth Conflict, and Warm-Start Decay",
        fontsize=11.4, fontweight="bold", color=C_INK, y=0.99,
    )
    save_dual(fig, out_dir, "fig2_attractor_phase_and_failure_modes")


# ---------------------------------------------------------------------------
# Figure 3: Domain-Specific Mechanistic Circuits (3-Panel)
# ---------------------------------------------------------------------------

def make_fig3(d1: dict[str, Any], d2: dict[str, Any], d3: dict[str, Any], out_dir: Path) -> None:
    fig = plt.figure(figsize=(16.2, 6.7))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.05, 1.05], wspace=0.25)

    # ==================================================================
    # PANEL A (Arm 1B): Radial Dial Scatter + Nonlinear Mediation Inset
    # ==================================================================
    axA = fig.add_subplot(gs[0, 0])
    comps = d1["radial_dial_T16"]["all_components"]
    xs = np.array([c["detour_cohens_d_g"] for c in comps], dtype=float)
    ys = np.array([c["delta_g"] * 1e3 for c in comps], dtype=float)
    r_val = d1["radial_dial_T16"]["correlations"]["pearson_delta_g_vs_detour_d_g"]

    is_attn = np.array(["attn" in c["module"] for c in comps])
    roles = [c["role"] for c in comps]

    axA.axhline(0.0, color=C_LIGHT, lw=1.0, ls="--", zorder=1)
    axA.axvline(0.0, color=C_LIGHT, lw=1.0, ls="--", zorder=1)

    for mask_a, col, lbl in [(True, C_BLUE, "Attention (qkv, o)"), (False, C_VERM, "MLP (w12, w3)")]:
        idx_norm = [i for i in range(len(comps)) if is_attn[i] == mask_a and roles[i] != "sustaining"]
        idx_sust = [i for i in range(len(comps)) if is_attn[i] == mask_a and roles[i] == "sustaining"]
        axA.scatter(xs[idx_norm], ys[idx_norm], s=32, color=col, alpha=0.72, edgecolors="white", lw=0.5, label=lbl, zorder=3)
        if idx_sust:
            axA.scatter(xs[idx_sust], ys[idx_sust], s=78, marker="*", color=col, edgecolors=C_INK, lw=0.7,
                        label=("Sustaining hub (*)" if mask_a else None), zorder=5)

    slope, intercept = np.polyfit(xs, ys, 1)
    xline = np.linspace(xs.min() - 0.05, xs.max() + 0.05, 100)
    axA.plot(xline, slope * xline + intercept, color=C_INK, lw=1.4, ls="-", alpha=0.8, zorder=2)
    axA.text(
        0.97, 0.97,
        f"Pearson r = +{r_val:.3f}\n24/32 -> 26/32 (+2, 0 lost)",
        transform=axA.transAxes, ha="right", va="top",
        fontsize=7.4, fontweight="bold", color=C_INK,
        bbox=dict(boxstyle="round,pad=0.25", fc=C_BG_AMBER, ec=C_AMBER, lw=0.9),
    )

    # Clean, zero-overlap callout coordinates
    label_specs = {
        ("core.attn.qkv", 6): ("qkv:c6", (-0.18, 0.25), C_BLUE),
        ("core.attn.qkv", 4): ("qkv:c4", (0.14, 0.06), C_BLUE),
        ("core.attn.qkv", 7): ("qkv:c7", (0.18, -0.35), C_BLUE),
        ("core.attn.o", 8): ("o:c8", (0.06, 0.34), C_BLUE),
        ("core.attn.qkv", 0): ("qkv:c0*", (-0.28, -0.35), C_BLUE),
        ("core.mlp.w3", 1): ("mlp.w3:c1", (-0.20, -0.45), C_VERM),
        ("core.mlp.w12", 0): ("mlp.w12:c0", (0.04, -0.44), C_VERM),
    }
    for c in comps:
        key = (c["module"], c["component"])
        if key in label_specs:
            txt, (dx, dy), col = label_specs[key]
            x0, y0 = c["detour_cohens_d_g"], c["delta_g"] * 1e3
            axA.annotate(
                txt, xy=(x0, y0), xytext=(x0 + dx, y0 + dy),
                fontsize=7.0, fontweight="bold", color=col,
                arrowprops=dict(arrowstyle="-", color=col, lw=0.8),
                zorder=6,
            )

    axA.set_xlim(-0.56, 0.98)
    axA.set_ylim(-2.90, 3.55)
    axA.set_xlabel("Non-Hamming Detour Selectivity (Cohen's d on g)")
    axA.set_ylabel(r"Radial Dial Gate Shift $\Delta g(r{=}1.25 - 1.0)\;[\times 10^{-3}]$")
    axA.set_title("A. Arm 1B: Radial Dial Steers Detour Attention", loc="left", pad=8)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)
    axA.grid(True, color="#E2E8F0", lw=0.6, zorder=0)
    axA.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor=C_LIGHT, fontsize=7.0)

    # Inset: Nonlinear Multi-Pass Interventional Mediation (clean framed card in empty bottom-right)
    axA_in = axA.inset_axes([0.48, 0.095, 0.50, 0.295])
    paths = {p["name"]: p for p in d1["models"]["lcgrt_v3b_loop_s17"]["transition_and_mediation"]["interventional_paths"]}
    p2 = paths["strongest_2step_cross_circuit_tau0"]
    p3 = paths["strongest_3step_chain_tau0"]
    cats = ["2-step\nqkv1->0->o1", "3-step\n+->o0"]
    med = [p2["interventional_mediated_effect"], p3["interventional_mediated_effect"]]
    lin = [p2["first_order_chain_product"], p3["first_order_chain_product"]]
    xi = np.arange(2)
    axA_in.bar(xi - 0.17, med, width=0.32, color=C_BLUE, label="Mediated")
    axA_in.bar(xi + 0.17, lin, width=0.32, color=C_SLATE, label="1st-order")
    for i in range(2):
        axA_in.text(xi[i] - 0.17, med[i] + 0.03, f"{med[i]:.2f}", fontsize=6.4, fontweight="bold", color=C_BLUE, ha="center")
        axA_in.text(xi[i] + 0.17, lin[i] + 0.03, f"{lin[i]:.2f}", fontsize=6.4, color=C_SUBINK, ha="center")
    axA_in.set_xticks(xi)
    axA_in.set_xticklabels(cats, fontsize=6.3)
    axA_in.set_ylim(0, 1.12)
    axA_in.set_yticks([0, 0.5, 1.0])
    axA_in.tick_params(axis="y", labelsize=6.3)
    axA_in.text(0.04, 0.94, "Nonlinear Mediation", transform=axA_in.transAxes, fontsize=6.8, fontweight="bold", color=C_INK, va="top")
    axA_in.spines["top"].set_color(C_LIGHT)
    axA_in.spines["right"].set_color(C_LIGHT)
    axA_in.spines["left"].set_color(C_LIGHT)
    axA_in.spines["bottom"].set_color(C_LIGHT)
    axA_in.legend(loc="upper right", fontsize=5.9, frameon=False, handlelength=0.9)
    axA_in.set_facecolor("#F8FAFC")

    # ==================================================================
    # PANEL B (Arm 2): Coupled Deep/Carry Backbone + AND-Gate Collapse
    # ==================================================================
    gsB = gs[0, 1].subgridspec(2, 1, height_ratios=[1.12, 1.0], hspace=0.22)
    axB_top = fig.add_subplot(gsB[0, 0])
    axB_top.set_xlim(0, 10)
    axB_top.set_ylim(0, 5.4)
    axB_top.axis("off")
    axB_top.set_title("B. Arm 2: Coupled Backbone & Carry AND-Gate", loc="left", pad=8)

    rho_dc = d2["phase2_taxonomy_carry_circuits"]["LCGRT-v3-Carry_seed17"]["carry_vs_deep_correlations"]["spearman_deep_kl_vs_carry_kl"]
    rho_s29 = d2["phase2_taxonomy_carry_circuits"]["LCGRT-v3-Carry_seed29"]["carry_vs_deep_correlations"]["spearman_deep_kl_vs_carry_kl"]

    # Generous boxes with compact typography (zero text overflow)
    draw_box(axB_top, 0.10, 3.25, 3.90, 1.90, fc=C_BG_BLUE, ec=C_BLUE, lw=1.25, rounding=0.18)
    axB_top.text(2.05, 5.02, "Deep Wave Relay", fontsize=7.6, fontweight="bold", color=C_BLUE, ha="center", va="top")
    axB_top.text(2.05, 4.30, "core.attn.o[1] (246.8x)\nmlp.w12[7] (38.6x)", fontsize=6.7, color=C_INK, ha="center", va="center")
    axB_top.text(2.05, 3.50, "Lesion: Deep -72.5 pp", fontsize=6.6, fontweight="bold", color=C_VERM, ha="center", va="center")

    draw_box(axB_top, 0.10, 0.25, 3.90, 1.90, fc=C_BG_PLUM, ec=C_PLUM, lw=1.25, rounding=0.18)
    axB_top.text(2.05, 2.02, "Carry-Selective Readers", fontsize=7.5, fontweight="bold", color=C_PLUM, ha="center", va="top")
    axB_top.text(2.05, 1.30, "attn.qkv[0, 4] (52x ratio)\nmlp.w3[0, 2]", fontsize=6.7, color=C_INK, ha="center", va="center")
    axB_top.text(2.05, 0.50, "Alone: Carry stays 100%", fontsize=6.6, fontweight="bold", color=C_TEAL, ha="center", va="center")

    # Coupling pill centered cleanly in the gap between the two left boxes
    axB_top.plot([2.05, 2.05], [2.15, 3.25], color=C_INK, lw=1.0, ls=":", zorder=1)
    axB_top.text(
        2.05, 2.70,
        f"rho=+{rho_dc:.3f} (s29: {rho_s29:+.3f})",
        fontsize=6.5, fontweight="bold", color=C_INK, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_LIGHT, lw=0.8),
        zorder=4,
    )

    # Center AND-gate box
    draw_box(axB_top, 4.55, 1.15, 1.55, 1.85, fc=C_BG_AMBER, ec=C_AMBER, lw=1.4, rounding=0.20)
    axB_top.text(5.325, 2.45, "AND", fontsize=9.2, fontweight="bold", color="#9A5B00", ha="center", va="center")
    axB_top.text(5.325, 1.68, "Redundant\nCarry Gate", fontsize=6.4, color=C_INK, ha="center", va="center")

    # Right outcome boxes
    draw_box(axB_top, 6.60, 3.35, 3.30, 1.75, fc=C_BG_SLATE, ec=C_BLUE, lw=1.15, rounding=0.16)
    axB_top.text(8.25, 4.94, "Deep OOD (K=24)", fontsize=7.3, fontweight="bold", color=C_BLUE, ha="center", va="top")
    axB_top.text(8.25, 4.02, "Single-hub fragile\n(attn.o[1] required)", fontsize=6.6, color=C_SUBINK, ha="center", va="center")

    draw_box(axB_top, 6.60, 0.95, 3.30, 2.05, fc=C_BG_VERM, ec=C_VERM, lw=1.25, rounding=0.16)
    axB_top.text(8.25, 2.86, "Carry & DFS (K=24)", fontsize=7.3, fontweight="bold", color=C_VERM, ha="center", va="top")
    axB_top.text(8.25, 1.82, "Co-ablate qkv[0,4]\n+ w3[2] + attn.o[1]\n-> 100% to 0%", fontsize=6.5, fontweight="bold", color=C_INK, ha="center", va="center")

    draw_arrow(axB_top, (4.00, 4.30), (6.60, 4.30), color=C_BLUE, lw=1.35)
    draw_arrow(axB_top, (4.00, 3.65), (4.55, 2.55), color=C_BLUE, lw=1.3)
    draw_arrow(axB_top, (4.00, 1.25), (4.55, 1.80), color=C_PLUM, lw=1.3)
    draw_arrow(axB_top, (6.10, 2.05), (6.60, 2.05), color=C_VERM, lw=1.45)

    # Bottom quantitative bar chart inside Panel B (exact JSON K=24 values)
    axB_bot = fig.add_subplot(gsB[1, 0])
    p3_base = d2["phase3_seed17_causal_ablations"]["baseline"]
    p3_k4 = d2["phase3_seed17_causal_ablations"]["by_k"]["4"]
    conds_b = [
        ("Clean\nBase", p3_base["val_deep_ood"]["24"]["b1"], p3_base["val_backtrack_pure_carry"]["24"]["true_hub_recall"], p3_base["val_backtrack_dfs_Kmax"]["b2"]),
        ("Sust.\nk=4", p3_k4["sustaining"]["eval"]["val_deep_ood"]["24"]["b1"], p3_k4["sustaining"]["eval"]["val_backtrack_pure_carry"]["24"]["true_hub_recall"], p3_k4["sustaining"]["eval"]["val_backtrack_dfs_Kmax"]["b2"]),
        ("Carry-Sel\nk=4", p3_k4["carry_selective"]["eval"]["val_deep_ood"]["24"]["b1"], p3_k4["carry_selective"]["eval"]["val_backtrack_pure_carry"]["24"]["true_hub_recall"], p3_k4["carry_selective"]["eval"]["val_backtrack_dfs_Kmax"]["b2"]),
        ("Carry-Top\n(+o[1])", p3_k4["carry_top"]["eval"]["val_deep_ood"]["24"]["b1"], p3_k4["carry_top"]["eval"]["val_backtrack_pure_carry"]["24"]["true_hub_recall"], p3_k4["carry_top"]["eval"]["val_backtrack_dfs_Kmax"]["b2"]),
    ]
    xb = np.arange(len(conds_b))
    w = 0.25
    v_deep = [c[1] * 100 for c in conds_b]
    v_car = [c[2] * 100 for c in conds_b]
    v_dfs = [c[3] * 100 for c in conds_b]
    axB_bot.bar(xb - w, v_deep, width=w, color=C_BLUE, label="Deep OOD b1")
    axB_bot.bar(xb, v_car, width=w, color=C_PLUM, label="Pure Carry")
    axB_bot.bar(xb + w, v_dfs, width=w, color=C_TEAL, label="DFS b2")
    for i in range(len(conds_b)):
        for off, val, col in [(-w, v_deep[i], C_BLUE), (0, v_car[i], C_PLUM), (w, v_dfs[i], C_TEAL)]:
            lbl_v = f"{val:.1f}" if abs(val - round(val)) > 1e-6 else f"{val:.0f}"
            axB_bot.text(xb[i] + off, val + 3.0, lbl_v, fontsize=6.4, fontweight="bold", color=col, ha="center")
    axB_bot.set_xticks(xb)
    axB_bot.set_xticklabels([c[0] for c in conds_b], fontsize=7.5)
    axB_bot.set_ylim(0, 122)
    axB_bot.set_yticks([0, 50, 100])
    axB_bot.set_ylabel("K=24 Accuracy (%)")
    axB_bot.spines["top"].set_visible(False)
    axB_bot.spines["right"].set_visible(False)
    axB_bot.grid(axis="y", color="#E2E8F0", lw=0.6)
    axB_bot.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=3, frameon=False, fontsize=7.0, handlelength=1.1)

    # ==================================================================
    # PANEL C (Arm 3B): Spatial Provenance Split + Double Dissociation
    # ==================================================================
    gsC = gs[0, 2].subgridspec(2, 1, height_ratios=[1.12, 1.0], hspace=0.22)
    axC_top = fig.add_subplot(gsC[0, 0])
    axC_top.set_xlim(0, 10)
    axC_top.set_ylim(0, 5.4)
    axC_top.axis("off")
    axC_top.set_title("C. Arm 3B: Spatial Mathlib Provenance Split", loc="left", pad=8)

    sep = d3["mathlib_specialization_atlas"]["lcgrt_v3b_loop_seed17"]["separation_summary"]
    fa = d3["mathlib_specialization_atlas"]["lcgrt_v3b_loop_seed17"]["feature_atlas"]
    sw = d3["models"]["lcgrt_v3b_loop_seed17"]["schedule_summary_val1200"]["mean_switch_rate"]
    jac = sep["key_provenance_jaccards"]["local_hyp_pos__vs__infile_pos"]
    spr = sep["key_provenance_spearmans"]["local_hyp_pos__vs__infile_pos"]
    r_inf = fa["infile_pos"]["train_val_cohens_d_spearman"]
    r_hyp = fa["local_hyp_pos"]["train_val_cohens_d_spearman"]
    auc_ivl = fa["infile_vs_local"]["best_val_auroc"]

    # Header pill (wide + 2-line wrap -> guaranteed inside border!)
    draw_box(axC_top, 0.15, 4.15, 9.70, 1.05, fc=C_BG_SLATE, ec=C_INK, lw=1.05, rounding=0.14)
    axC_top.text(
        5.0, 4.68,
        f"Spatial (NOT temporal): 9/10 active stationary\nswitch_rate = {sw:.4f}, CoM = 2.50 across passes",
        fontsize=6.8, fontweight="bold", color=C_INK, ha="center", va="center",
    )

    # Left: INFILE subspace
    draw_box(axC_top, 0.15, 1.45, 4.45, 2.40, fc=C_BG_TEAL, ec=C_TEAL, lw=1.3, rounding=0.18)
    axC_top.text(2.375, 3.70, "INFILE Subspace", fontsize=7.5, fontweight="bold", color=C_TEAL, ha="center", va="top")
    axC_top.text(
        2.375, 2.50,
        f"attn.qkv:2, attn.o:2\nINFILE > GLOBAL d=+2.39\nAUROC(in/loc) = {auc_ivl:.3f}\ntrain->val r = +{r_inf:.3f}",
        fontsize=6.6, color=C_INK, ha="center", va="center",
    )

    # Right: HYP subspace
    draw_box(axC_top, 5.40, 1.45, 4.45, 2.40, fc=C_BG_BLUE, ec=C_BLUE, lw=1.3, rounding=0.18)
    axC_top.text(7.625, 3.70, "Local HYP Subspace", fontsize=7.5, fontweight="bold", color=C_BLUE, ha="center", va="top")
    axC_top.text(
        7.625, 2.50,
        f"attn.qkv:8, attn.o:5\nHYP > INFILE d=-12.85\n141 disjoint val files\ntrain->val r = +{r_hyp:.3f}",
        fontsize=6.6, color=C_INK, ha="center", va="center",
    )

    # Anti-correlation bridge
    axC_top.annotate("", xy=(5.40, 2.65), xytext=(4.60, 2.65), arrowprops=dict(arrowstyle="<->", color=C_VERM, lw=1.6))
    draw_box(axC_top, 0.15, 0.14, 9.70, 1.05, fc=C_BG_VERM, ec=C_VERM, lw=1.05, rounding=0.14)
    axC_top.text(
        5.0, 0.67,
        f"Strictly Anti-Correlated Subspaces\nTop-5 Jaccard = {jac:.3f}, Spearman r = {spr:.3f}",
        fontsize=6.6, fontweight="bold", color=C_VERM, ha="center", va="center",
    )

    # Bottom: Zero-Peeking Double Dissociation Bar Plot (val n=1200, Δ pp vs baseline)
    axC_bot = fig.add_subplot(gsC[1, 0])
    off_k4 = d3["offline_causal_ablations_v3b_s17"]["by_k"]["k4"]
    d_inf = off_k4["infile_selective"]["metrics"]["delta_vs_baseline"]
    d_hyp = off_k4["local_hyp_selective"]["metrics"]["delta_vs_baseline"]
    d_ine = off_k4["inert"]["metrics"]["delta_vs_baseline"]
    d_shm = off_k4["sham_matched_infile"]["mean_delta_vs_baseline"]

    conds_c = [
        ("InFile-Sel\nk=4", d_inf["infile_prem_r1"] * 100, d_inf["infile_prem_mrr"] * 100, d_inf["fam_acc"] * 100),
        ("LocalHyp\nk=4", d_hyp["infile_prem_r1"] * 100, d_hyp["infile_prem_mrr"] * 100, d_hyp["fam_acc"] * 100),
        ("Inert\nk=4", d_ine["infile_prem_r1"] * 100, d_ine["infile_prem_mrr"] * 100, d_ine["fam_acc"] * 100),
        ("Sham\nk=4 (3s)", d_shm["infile_prem_r1"] * 100, d_shm["infile_prem_mrr"] * 100, d_shm["fam_acc"] * 100),
    ]
    xc = np.arange(len(conds_c))
    wc = 0.25
    axC_bot.axhline(0.0, color=C_INK, lw=0.9)
    vals_ir1 = [c[1] for c in conds_c]
    vals_imr = [c[2] for c in conds_c]
    vals_fam = [c[3] for c in conds_c]
    axC_bot.bar(xc - wc, vals_ir1, width=wc, color=C_TEAL, label="InFile R@1")
    axC_bot.bar(xc, vals_imr, width=wc, color="#046C4E", label="InFile MRR")
    axC_bot.bar(xc + wc, vals_fam, width=wc, color=C_BLUE, label="Fam Acc")

    for i in range(len(conds_c)):
        for off, val, col in [(-wc, vals_ir1[i], C_TEAL), (0, vals_imr[i], "#046C4E"), (wc, vals_fam[i], C_BLUE)]:
            # Annotate all substantial bars cleanly; skip tiny control noise <0.45 pp so zero collisions
            if abs(val) >= 0.45 or (i == 0 and abs(val) >= 0.30):
                dy = 0.18 if val >= 0 else -0.48
                axC_bot.text(xc[i] + off, val + dy, f"{val:+.2f}", fontsize=6.0, fontweight="bold", color=col, ha="center")

    axC_bot.set_xticks(xc)
    axC_bot.set_xticklabels([c[0] for c in conds_c], fontsize=7.4)
    axC_bot.set_ylim(-4.2, 2.3)
    axC_bot.set_yticks([-4, -2, 0, 2])
    axC_bot.set_ylabel("Zero-Peeking Val Delta (pp)")
    axC_bot.spines["top"].set_visible(False)
    axC_bot.spines["right"].set_visible(False)
    axC_bot.grid(axis="y", color="#E2E8F0", lw=0.6)
    axC_bot.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=3, frameon=False, fontsize=7.0, handlelength=1.1)

    fig.suptitle(
        "Figure 3. Domain-Specific Mechanistic Circuits Discovered via Authentic BPD Across Arms 1B, 2, and 3B",
        fontsize=11.6, fontweight="bold", color=C_INK, y=0.995,
    )
    save_dual(fig, out_dir, "fig3_domain_circuits_3panel")


# ---------------------------------------------------------------------------
# Figure 4: Normalized Lean 4.19.0 Causal Ablations & Gate B4 Boundary
# ---------------------------------------------------------------------------

def make_fig4(d1: dict[str, Any], d2: dict[str, Any], d3: dict[str, Any], out_dir: Path) -> None:
    fig = plt.figure(figsize=(15.2, 6.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.18, 1.05], wspace=0.28)

    # ==================================================================
    # PANEL A: Normalized Lean 4.19.0 Causal Ablations (% of Baseline)
    # ==================================================================
    axA = fig.add_subplot(gs[0, 0])

    a1_base = d1["causal_ablations"]["conditions"]["baseline_r1.0"]["val_ood_search"]["64"]["certified_closures"]
    a1_inert = d1["causal_ablations"]["conditions"]["inert_top4"]["val_ood_search"]["64"]["certified_closures"]
    a1_sham = d1["causal_ablations"]["sham_aggregates"]["sham_matched_sustaining_k4"]["mean_cert_64"]
    a1_corr = d1["causal_ablations"]["conditions"]["detour_selective_top4"]["val_ood_search"]["64"]["certified_closures"]
    a1_sust = d1["causal_ablations"]["conditions"]["sustaining_top4"]["val_ood_search"]["64"]["certified_closures"]

    a2_base = d2["phase3_seed17_causal_ablations"]["baseline"]["val_deep_ood"]["24"]["b1"]
    a2_inert = d2["phase3_seed17_causal_ablations"]["by_k"]["4"]["inert"]["eval"]["val_deep_ood"]["24"]["b1"]
    a2_sham = d2["phase3_seed17_causal_ablations"]["by_k"]["4"]["norm_matched_sham"]["agg"]["val_deep_ood"]["24"]["b1_mean"]
    a2_sust = d2["phase3_seed17_causal_ablations"]["by_k"]["4"]["sustaining"]["eval"]["val_deep_ood"]["24"]["b1"]
    a2_onl = d2["phase3_seed17_causal_ablations"]["by_k"]["4"]["online_pass_mean_sphere_ablation"]["sustaining"]["val_deep_ood"]["24"]["b1"]

    l3_pol = d3["live_lean_causal_ablations"]["policies"]
    l3_p = d3["live_lean_causal_ablations"]["paired_vs_baseline"]
    a3_base = l3_pol["baseline"]["valid@1"]
    a3_inert = l3_pol["ablate_inert_k4"]["valid@1"]
    a3_sham = l3_pol["ablate_sham_k4"]["valid@1"]
    a3_sust = l3_pol["ablate_sustaining_k4"]["valid@1"]
    p3_sust = l3_p["ablate_sustaining_k4"]["valid1_mcnemar_p"]
    p3_sham = l3_p["ablate_sham_k4"]["valid1_mcnemar_p"]

    clusters = [
        ("Arm 1B (LSA-02K)\nval_ood @64 (76/76 cert)", [
            (a1_base / a1_base * 100, C_INK, f"{a1_base}/32"),
            (a1_inert / a1_base * 100, C_SLATE, f"{a1_inert}/32"),
            (a1_sham / a1_base * 100, "#64748B", f"{a1_sham:.1f}"),
            (a1_corr / a1_base * 100, C_AMBER, f"{a1_corr}/32"),
            (a1_sust / a1_base * 100, C_VERM, f"{a1_sust}/32"),
        ]),
        ("Arm 2 (Deep Graphs)\nK=24 b1 (112/112 cert)", [
            (a2_base / a2_base * 100, C_INK, "100%"),
            (a2_inert / a2_base * 100, C_SLATE, "100%"),
            (a2_sham / a2_base * 100, "#64748B", "100%"),
            (a2_sust / a2_base * 100, C_VERM, f"{a2_sust*100:.1f}%"),
            (a2_onl / a2_base * 100, "#9B2C00", f"{a2_onl*100:.0f}%"),
        ]),
        ("Arm 3B (Live Mathlib)\nlgym valid@1 (n=60)", [
            (a3_base / a3_base * 100, C_INK, "31/60"),
            (a3_inert / a3_base * 100, C_SLATE, "31/60"),
            (a3_sham / a3_base * 100, "#64748B", f"29/60\np={p3_sham:.2f}"),
            (a3_sust / a3_base * 100, C_VERM, f"20/60\np={p3_sust:.4f}"),
        ]),
    ]

    axA.axhline(100.0, color=C_LIGHT, lw=1.0, ls="--", zorder=0)
    bar_w = 0.64
    cur_x = 0.0
    cluster_centers = []
    cluster_labels = []
    corr_bar_x = 0.0
    seen_leg = set()
    leg_map = {
        C_INK: "Clean Baseline",
        C_SLATE: "Inert k=4 Control",
        "#64748B": "Norm-Matched Sham k=4 (3s)",
        C_AMBER: "Correl. Detour Top-4 (BPD-inert!)",
        C_VERM: "Sustaining k=4 (Weight Ablate)",
        "#9B2C00": "Sustaining k=4 (Online BPD)",
    }

    for cl_idx, (cl_lbl, bars) in enumerate(clusters):
        xs_c = [cur_x + i * (bar_w + 0.22) for i in range(len(bars))]
        cluster_centers.append(float(np.mean(xs_c)))
        cluster_labels.append(cl_lbl)
        for bx, (pct, col, val_txt) in zip(xs_c, bars):
            if cl_idx == 0 and col == C_AMBER:
                corr_bar_x = bx
            leg_lbl = leg_map[col] if col not in seen_leg else None
            seen_leg.add(col)
            hatch = "///" if col == C_AMBER else None
            axA.bar(bx, pct, width=bar_w, color=col, edgecolor="white", lw=0.8, hatch=hatch, label=leg_lbl, zorder=3)
            # Nudge rightmost Arm 3B p-value slightly right into open margin so it never touches neighbor bar
            tx = bx + (0.16 if (cl_idx == 2 and col == C_VERM) else 0.0)
            axA.text(
                tx, pct + 2.4, val_txt, fontsize=6.4, fontweight="bold",
                color=(C_VERM if col in (C_VERM, "#9B2C00") else C_INK), ha="center", va="bottom", zorder=4,
            )
        cur_x = xs_c[-1] + 1.50

    axA.annotate(
        "Arm 1B Correlational-Probe Trap:\nTop-4 detour CI probes (d=+0.60..+0.85)\nare all BPD-inert -> 0 drop (24/32)!",
        xy=(corr_bar_x, 108.0),
        xytext=(corr_bar_x + 1.45, 121.0),
        fontsize=7.2, fontweight="bold", color="#9A5B00",
        bbox=dict(boxstyle="round,pad=0.28", fc=C_BG_AMBER, ec=C_AMBER, lw=0.95),
        arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.2, connectionstyle="arc3,rad=0.14"),
        zorder=6,
    )

    axA.set_xticks(cluster_centers)
    axA.set_xticklabels(cluster_labels, fontsize=8.1, fontweight="bold", color=C_INK)
    axA.set_ylim(0, 144)
    axA.set_yticks([0, 25, 50, 75, 100])
    axA.set_ylabel("Lean 4.19.0 Performance (% of Clean Baseline)")
    axA.set_title("A. Normalized Lean 4.19.0 Causal Ablations (All 3 Arms)", loc="left", pad=9)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)
    axA.grid(axis="y", color="#E2E8F0", lw=0.7, zorder=0)
    axA.legend(loc="upper center", bbox_to_anchor=(0.50, -0.14), ncol=3, frameon=False, fontsize=7.4)

    # ==================================================================
    # PANEL B: Gate B4 Cross-Checkpoint Transfer Boundary & v4 Fixes
    # ==================================================================
    gsB = gs[0, 1].subgridspec(3, 1, height_ratios=[1.22, 0.92, 1.10], hspace=0.42)

    # Tier 1: Same-Seed Cross-Arch vs Independent-Seed Alignment
    axB1 = fig.add_subplot(gsB[0, 0])
    cos_1b_same = d1["checkpoint_diffs"]["v3b_s17_to_haar_s17"]["coeff_cosine"]
    cos_3b_same = d3["cross_checkpoint_sustaining_diffs"]["v3b_s17_to_haar_s17"]["coeff_vector_cosine"]
    cos_1b_diff = d1["checkpoint_diffs"]["v3b_s17_to_v3b_s29"]["coeff_cosine"]
    proc = d2["phase3_gate_b4_seed17_to_seed29"]["procrustes_gauge_audit"]
    r2_raw = proc["state_r2_unaligned"]
    r2_pro = proc["state_r2_procrustes_aligned"]
    r2_w3 = proc["module_io_r2"]["core.mlp.w3"]["output_r2_procrustes"]

    metrics_b1 = [
        ("Arm 1B Same-Seed (v3B->Haar) cos", cos_1b_same, C_TEAL),
        ("Arm 3B Same-Seed (v3B->Haar) cos", cos_3b_same, C_TEAL),
        ("Arm 2 s17->s29 Post-Procrustes R2", r2_pro, C_BLUE),
        ("Arm 1B Cross-Seed (s17->s29) cos", cos_1b_diff, C_VERM),
        ("Arm 2 mlp.w3 Out Post-Procrustes R2", r2_w3, C_VERM),
        ("Arm 2 s17->s29 Raw State R2", r2_raw, "#9B2C00"),
    ]
    y1 = np.arange(len(metrics_b1))[::-1]
    axB1.axvline(0.0, color=C_INK, lw=0.9)
    for y, (lbl, val, col) in zip(y1, metrics_b1):
        axB1.barh(y, val, height=0.62, color=col, edgecolor="white", lw=0.7, zorder=3)
        dx = 0.05 if val >= 0 else -0.05
        ha = "left" if val >= 0 else "right"
        axB1.text(val + dx, y, f"{val:+.3f}", fontsize=7.0, fontweight="bold", color=col, va="center", ha=ha)
    axB1.set_yticks(y1)
    axB1.set_yticklabels([m[0] for m in metrics_b1], fontsize=7.3, color=C_INK)
    axB1.set_xlim(-1.62, 1.25)
    axB1.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    axB1.set_title("B. Gate B4 Boundary: Same-Seed Alignment vs. Cross-Seed Rotation", loc="left", pad=7)
    axB1.spines["top"].set_visible(False)
    axB1.spines["right"].set_visible(False)
    axB1.grid(axis="x", color="#E2E8F0", lw=0.6, zorder=0)

    # Tier 2: Arm 2 Gate B4 Transplant Verdict (Seed 17 -> Seed 29, K=24)
    axB2 = fig.add_subplot(gsB[1, 0])
    gb = d2["phase3_gate_b4_seed17_to_seed29"]
    b2_base = gb["baseline_seed29"]["val_deep_ood_K24"]["b2"] * 100
    b2_dir = gb["direct_weight_edits"]["direct_k4_a1.0"]["eval"]["val_deep_ood_K24"]["b2"] * 100
    b2_pro = proc["procrustes_aligned_weight_edits"]["procrustes_k4_a1.0"]["eval"]["val_deep_ood_K24"]["b2"] * 100
    b2_shm = gb["norm_matched_sham_k4"]["val_deep_ood_K24"]["b2_mean"] * 100
    b1_base = gb["baseline_seed29"]["val_deep_ood_K24"]["b1"] * 100
    b1_dir = gb["direct_weight_edits"]["direct_k4_a1.0"]["eval"]["val_deep_ood_K24"]["b1"] * 100
    b1_pro = proc["procrustes_aligned_weight_edits"]["procrustes_k4_a1.0"]["eval"]["val_deep_ood_K24"]["b1"] * 100
    b1_shm = gb["norm_matched_sham_k4"]["val_deep_ood_K24"]["b1_mean"] * 100

    t_rows = [
        ("Seed 29 Baseline", b1_base, b2_base, C_SLATE),
        ("Direct BPD k=4", b1_dir, b2_dir, C_AMBER),
        ("Procrustes k=4", b1_pro, b2_pro, C_BLUE),
        ("Sham k=4 (3s)", b1_shm, b2_shm, "#64748B"),
    ]
    yt = np.arange(len(t_rows))[::-1]
    axB2.axvline(b2_shm, color="#64748B", lw=1.0, ls=":", zorder=1)
    for y, (lbl, v1, v2, col) in zip(yt, t_rows):
        axB2.barh(y, v2, height=0.58, color=col, alpha=0.88, edgecolor="white", lw=0.7, zorder=3)
        axB2.text(v2 + 1.5, y, f"b1={v1:.1f}% / b2={v2:.1f}%", fontsize=6.9, fontweight="bold", color=C_INK, va="center", ha="left")
    axB2.set_yticks(yt)
    axB2.set_yticklabels([r[0] for r in t_rows], fontsize=7.4, color=C_INK)
    axB2.set_xlim(0, 82)
    axB2.set_xticks([0, 25, 50])
    axB2.set_xlabel("Arm 2 Seed 29 OOD K=24 Solve Rate (%)  [Transplant ties Sham]")
    axB2.spines["top"].set_visible(False)
    axB2.spines["right"].set_visible(False)
    axB2.grid(axis="x", color="#E2E8F0", lw=0.6, zorder=0)

    # Tier 3: Actionable Link to gleaned_kit.py v4 Training-Time Fixes
    axB3 = fig.add_subplot(gsB[2, 0])
    axB3.set_xlim(0, 10)
    axB3.set_ylim(0, 4.4)
    axB3.axis("off")

    draw_box(axB3, 0.0, 0.05, 10.0, 4.30, fc=C_BG_PLUM, ec=C_PLUM, lw=1.3, rounding=0.18)
    axB3.text(5.0, 4.14, "v4 Training-Time Fixes (lcgrt_v3/gleaned_kit.py)", fontsize=8.0, fontweight="bold", color=C_PLUM, ha="center", va="top")
    axB3.text(5.0, 3.60, "Rank-4 transplant cannot repair a clock-entangled basin -> prevent during training:",
              fontsize=6.6, color=C_SUBINK, ha="center", va="top")

    pills = [
        ("PCGrad Depth-Conflict\n+ Angular Coherence", "Cures s29 cos=-0.507\n& 10x transient churn", C_BG_BLUE, C_BLUE),
        ("PerNodeOrthogonalCarry\n(Exact Unitary Q)", "Keeps AND-gate carry\nwithout +0.284 decay", C_BG_TEAL, C_TEAL),
        ("BPD Basin Monitor\n(Clock<=0, Vis>0)", "Label-free early screen\nbefore Lean OOD eval", C_BG_AMBER, C_AMBER),
    ]
    pw = 3.06
    for i, (head, sub, fc, ec) in enumerate(pills):
        px = 0.22 + i * 3.25
        draw_box(axB3, px, 0.28, pw, 2.75, fc=fc, ec=ec, lw=1.05, rounding=0.14)
        axB3.text(px + pw / 2.0, 2.82, head, fontsize=6.4, fontweight="bold", color=C_INK, ha="center", va="top")
        axB3.text(px + pw / 2.0, 1.05, sub, fontsize=6.2, color=C_SUBINK, ha="center", va="center")

    fig.suptitle(
        "Figure 4. Lean 4.19.0 Causal Ablation Receipts Across All 3 Arms & Gate B4 Cross-Seed Transfer Boundary",
        fontsize=11.5, fontweight="bold", color=C_INK, y=0.995,
    )
    save_dual(fig, out_dir, "fig4_lean_causal_ablations_and_gate_b4")


def main() -> None:
    setup_style()
    out_dir = Path(__file__).resolve().parent
    bpd_root = out_dir.parent
    print(f"Loading verified BPD summaries from {bpd_root.name}/ ...")
    d1, d2, d3 = load_all_summaries(bpd_root)
    print("All JSON assertions passed against verified campaign reports.")

    make_fig1(d1, d2, d3, out_dir)
    make_fig2(d1, d2, d3, out_dir)
    make_fig3(d1, d2, d3, out_dir)
    make_fig4(d1, d2, d3, out_dir)
    print("Done generating all 4 SVG + 300-DPI PNG figures.")


if __name__ == "__main__":
    main()

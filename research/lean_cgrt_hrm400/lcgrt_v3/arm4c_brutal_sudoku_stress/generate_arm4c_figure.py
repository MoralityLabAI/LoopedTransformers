"""Generate publication-grade SVG + 300 DPI PNG diagnostic figure for Arm 4C Brutal Sudoku Stress."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np


MODEL_META: List[Tuple[str, str, str, str, str]] = [
    ("G1_S1_Peer_Stab", "G1 S1: Peer + Stab (LCGRT-Raw)", "#0072B2", "-", "o"),
    ("G1_S0_Peer_PreLN", "G1 S0: Peer + Pre-LN", "#56B4E9", "--", "s"),
    ("G0_S1_Dense_Stab", "G0 S1: Dense + Stab", "#CC79A7", "-.", "^"),
    ("G0_S0_Dense_PreLN", "G0 S0: Dense + Pre-LN", "#999999", ":", "v"),
    ("TRM_MLP_Stab", "TRM-MLP-Stab (Control)", "#009E73", "-", "D"),
    ("TRM_MLP_Base", "TRM-MLP-Base (Unstab)", "#D55E00", "--", "X"),
]


def _extract(agg_m: Dict[str, Any], tier: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    by_d = agg_m["by_tier"][tier]
    keys = sorted(by_d.keys(), key=int)
    ts = np.array([float(by_d[k]["ms_per_puzzle"]) for k in keys], dtype=float)
    ys = np.array([float(by_d[k]["solve_rate_pct"]["mean"]) for k in keys], dtype=float)
    sd = np.array([float(by_d[k]["solve_rate_pct"]["std"]) for k in keys], dtype=float)
    lc = np.array([float(by_d[k]["layer_calls"]) for k in keys], dtype=float)
    return ts, ys, sd, lc


def generate_figure(arm_dir: Path) -> Tuple[Path, Path]:
    summary = json.loads((arm_dir / "summary.json").read_text(encoding="utf-8"))
    agg = summary["aggregate_3seed"]
    tm = summary["time_matched_3seed"]
    bstats = summary["brutal_tiers"]
    seeds = summary["config"]["seeds"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.3,
        "legend.fontsize": 8.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.hashsalt": "lcgrt_arm4c_v1",
    })

    fig = plt.figure(figsize=(16.0, 9.5), dpi=300)
    gs = gridspec.GridSpec(2, 4, figure=fig, height_ratios=[1.05, 1.0], hspace=0.40, wspace=0.32)

    tier_specs = [
        ("tier1_mined_deep", f"A. Mined Deep-BT (N={bstats['tier1_mined_deep']['n']}, med bt={bstats['tier1_mined_deep']['median_backtracks']:.0f})", gs[0, 0]),
        ("tier2_top95_hard", f"B. Norvig top95 Hard (N={bstats['tier2_top95_hard']['n']}, med bt={bstats['tier2_top95_hard']['median_backtracks']:.0f})", gs[0, 1]),
        ("tier3_top95_extreme", f"C. Norvig top95 Extreme (N={bstats['tier3_top95_extreme']['n']}, med bt={bstats['tier3_top95_extreme']['median_backtracks']:.0f})", gs[0, 2]),
        ("tier4_world5_and_hardest", f"D. World-5 + Hardest (N={bstats['tier4_world5_and_hardest']['n']}, max bt={bstats['tier4_world5_and_hardest']['max_backtracks']})", gs[0, 3]),
    ]

    t_k128 = float(tm["anchor_ms_per_puzzle"]["t_K128"])
    t_k192 = float(tm["anchor_ms_per_puzzle"]["t_K192"])
    x_cap = max(t_k192 * 1.15, 12.0)

    handles, labels = [], []
    for i_t, (tier, title, slot) in enumerate(tier_specs):
        ax = fig.add_subplot(slot)
        for mkey, lbl, col, ls, mk in MODEL_META:
            ts, ys, sd, _ = _extract(agg[mkey], tier)
            vis = ts <= x_cap * 1.15
            if not vis.any():
                vis = np.ones_like(ts, dtype=bool)
            ln, = ax.plot(ts[vis], ys[vis], color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=2.0, label=lbl)
            ax.fill_between(ts[vis], np.clip(ys[vis] - sd[vis], 0, 100), np.clip(ys[vis] + sd[vis], 0, 100), color=col, alpha=0.12)
            if i_t == 0:
                handles.append(ln)
                labels.append(lbl)
        ax.axvline(t_k128, color="#444444", linestyle=":", linewidth=1.0, alpha=0.7)
        ax.text(t_k128 + 0.2, 98.0, f"t(K=128)\n{t_k128:.1f}ms", fontsize=7.2, ha="left", va="top", color="#333333")
        ax.set_title(title, fontweight="bold", pad=8)
        ax.set_xlabel("Measured Time (ms/puzzle)")
        if i_t == 0:
            ax.set_ylabel(f"Exact 81/81 Solve (%, {len(seeds)}-seed mean ± sd)")
        ax.set_ylim(-2, 104)
        ax.set_xlim(0, x_cap)
        ax.grid(True, linestyle="--", alpha=0.25)

    # Panel E: Matched-Time (t_K192) grouped bars across all 4 brutal tiers
    ax_e = fig.add_subplot(gs[1, 0:3])
    tiers = ["tier1_mined_deep", "tier2_top95_hard", "tier3_top95_extreme", "tier4_world5_and_hardest"]
    t_lbls = ["Tier 1\nMined Deep", "Tier 2\ntop95 Hard", "Tier 3\ntop95 Extreme", "Tier 4\nWorld-5 + Hardest"]
    x = np.arange(len(tiers))
    bar_w = 0.125
    offs = (np.arange(len(MODEL_META)) - (len(MODEL_META) - 1) / 2.0) * bar_w

    for mi, (mkey, lbl, col, _, _) in enumerate(MODEL_META):
        means, stds = [], []
        for tier in tiers:
            rec = tm["by_tier"][tier]["t_K192"]["models"][mkey]["interp_solve_pct"]
            means.append(float(rec["mean"]) if rec else 0.0)
            stds.append(float(rec["std"]) if rec else 0.0)
        bars = ax_e.bar(x + offs[mi], means, width=bar_w * 0.90, yerr=stds, capsize=2.2, color=col, edgecolor="#222222", linewidth=0.5, alpha=0.92)
        for b, val, sd_v in zip(bars, means, stds):
            if val >= 2.0:
                ax_e.text(b.get_x() + b.get_width() / 2.0, min(val + sd_v + 1.8, 108.0), f"{val:.1f}", ha="center", va="bottom", fontsize=7.1, rotation=90)

    ax_e.set_xticks(x)
    ax_e.set_xticklabels(t_lbls, fontweight="bold")
    ax_e.set_ylim(0, 116)
    ax_e.set_ylabel("Exact 81/81 Solve Rate (%)")
    ax_e.set_title(f"E. Non-Saturating Brutal Monster Comparison at Matched Wall-Clock Time (t = {t_k192:.2f} ms/puzzle, Zero Search)", fontweight="bold", pad=8)
    ax_e.grid(True, axis="y", linestyle="--", alpha=0.25)

    # Panel F: Norm Stability out to K=192 / T=48 (480 layers!)
    ax_f = fig.add_subplot(gs[1, 3])
    for mkey, lbl, col, ls, mk in MODEL_META:
        by_d = agg[mkey]["by_tier"]["tier3_top95_extreme"]
        keys = sorted(by_d.keys(), key=int)
        lcs, logn = [], []
        for k in keys:
            nv = by_d[k]["final_state_norm"]
            lcs.append(float(by_d[k]["layer_calls"]))
            if nv == "inf" or (isinstance(nv, (int, float)) and (not math.isfinite(nv) or nv > 1e16)):
                logn.append(16.0)
            else:
                logn.append(math.log10(max(1.0, float(nv))))
        ax_f.plot(lcs, logn, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=2.0)

    ax_f.axhline(math.log10(15.0), color="#666666", linestyle=":", linewidth=1.0, alpha=0.7)
    ax_f.set_title("F. Norm Stability to 480 Layers", fontweight="bold", pad=8)
    ax_f.set_xlabel("Effective Layer Calls (K or 10·T)")
    ax_f.set_ylabel(r"$\log_{10}(\|h_{\mathrm{final}}\|_2)$ (16=inf)")
    ax_f.set_ylim(0.5, 16.9)
    ax_f.set_xlim(0, 500)
    ax_f.grid(True, linestyle="--", alpha=0.25)

    fig.suptitle(
        f"Arm 4C: Brutal 9×9 Sudoku Monster Stress Suite — 12× Depth Extrapolation ({len(seeds)} Seeds, Raw Clues, Zero Search)",
        fontsize=12.5, fontweight="bold", y=0.985,
    )
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=3, frameon=True, facecolor="white", edgecolor="#CCCCCC")
    fig.subplots_adjust(top=0.84, bottom=0.08, left=0.05, right=0.985)

    svg_p = arm_dir / "fig_arm4c_brutal_stress.svg"
    png_p = arm_dir / "fig_arm4c_brutal_stress.png"
    fig.savefig(svg_p, format="svg", metadata={"Creator": "lcgrt_v3/arm4c_brutal_sudoku_stress"})
    fig.savefig(png_p, format="png", dpi=300)
    plt.close(fig)
    return svg_p, png_p


if __name__ == "__main__":
    s, p = generate_figure(Path(__file__).resolve().parent)
    print(f"Generated {s.name} and {p.name}")

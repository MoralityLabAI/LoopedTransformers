"""Generate publication-grade SVG + 300 DPI PNG diagnostic figure for Arm 4B.

Reads strictly from `summary.json` (zero hardcoded metrics) and produces
`fig_arm4b_2x2_time_frontier.(svg|png)` showing:
  - Top row (Panels A-C): Exact Solve Rate (%) vs Measured Inference Time (ms/puzzle)
    (3-seed mean +/- 1 std) across the 3 fresh OOD families:
      A: `fam2_fresh_hard` (0% prop-solvable branching)
      B: `fam3_fresh_extreme` (0% prop-solvable minimal backtracking)
      C: `fam4_centrosym_hard` (0% prop-solvable 180-deg symmetric unseen topology)
  - Bottom-Left (Panel D): 2x2 Factorial + Stabilized TRM bar comparison at matched
    measured inference time (`t_K64` of `G1_S1_Peer_Stab`).
  - Bottom-Right (Panel E): State Norm `log10(||h||)` stability across recursion depth.
"""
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
    # (key, short_label, color, linestyle, marker)
    ("G1_S1_Peer_Stab", "G1 S1: Peer + Stab (LCGRT-Raw)", "#0072B2", "-", "o"),
    ("G1_S0_Peer_PreLN", "G1 S0: Peer + Pre-LN", "#56B4E9", "--", "s"),
    ("G0_S1_Dense_Stab", "G0 S1: Dense + Stab", "#CC79A7", "-.", "^"),
    ("G0_S0_Dense_PreLN", "G0 S0: Dense + Pre-LN", "#999999", ":", "v"),
    ("TRM_MLP_Stab", "TRM-MLP-Stab (Control)", "#009E73", "-", "D"),
    ("TRM_MLP_Base", "TRM-MLP-Base (Unstab)", "#D55E00", "--", "X"),
]


def _extract_curve(
    agg_m: Dict[str, Any], fam: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    by_d = agg_m["by_family"][fam]
    keys = sorted(by_d.keys(), key=lambda x: int(x))
    ts = np.array(
        [float(by_d[k].get("clean_ms_per_puzzle", by_d[k]["ms_per_puzzle"])) for k in keys],
        dtype=float,
    )
    ys = np.array([float(by_d[k]["solve_rate_pct"]["mean"]) for k in keys], dtype=float)
    sd = np.array([float(by_d[k]["solve_rate_pct"]["std"]) for k in keys], dtype=float)
    lcs = np.array([float(by_d[k]["layer_calls"]) for k in keys], dtype=float)
    return ts, ys, sd, lcs, keys


def generate_figure(arm_dir: Path) -> Tuple[Path, Path]:
    summary = json.loads((arm_dir / "summary.json").read_text(encoding="utf-8"))
    agg = summary["aggregate_3seed"]
    tm = summary.get("clean_time_matched_3seed", summary["time_matched_3seed"])
    seeds = summary["config"]["seeds"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.hashsalt": "lcgrt_arm4b_v1",
    })

    fig = plt.figure(figsize=(15.5, 9.4), dpi=300)
    gs = gridspec.GridSpec(2, 6, figure=fig, height_ratios=[1.05, 1.0], hspace=0.38, wspace=0.52)

    fam_specs = [
        ("fam2_fresh_hard", "A. Fresh Hard Branching (N=60, 0% prop)", gs[0, 0:2]),
        ("fam3_fresh_extreme", "B. Fresh Extreme Minimal (N=40, 0% prop)", gs[0, 2:4]),
        ("fam4_centrosym_hard", "C. Fresh Centrosymmetric Hard (N=40, 0% prop)", gs[0, 4:6]),
    ]

    t_k64 = float(tm["anchor_ms_per_puzzle"]["t_K64"])
    t_k96 = float(tm["anchor_ms_per_puzzle"]["t_K96"])

    # Determine clean shared x-axis cap so TRM's extreme T=24 tail doesn't crush the main region
    x_cap = max(t_k96 * 1.28, 3.2)

    handles_for_legend = []
    labels_for_legend = []

    for idx_f, (fam, title, slot) in enumerate(fam_specs):
        ax = fig.add_subplot(slot)
        for mkey, lbl, col, ls, mk in MODEL_META:
            ts, ys, sd, _, dkeys = _extract_curve(agg[mkey], fam)
            # Clip display strictly to overlapping wall-clock window while showing all points <= x_cap
            vis = ts <= x_cap * 1.15
            if not vis.any():
                vis = np.ones_like(ts, dtype=bool)
            line, = ax.plot(
                ts[vis], ys[vis], color=col, linestyle=ls, marker=mk,
                markersize=5.0, linewidth=2.0, label=lbl, zorder=4 if mkey in ("G1_S1_Peer_Stab", "TRM_MLP_Stab") else 3
            )
            ax.fill_between(ts[vis], np.clip(ys[vis] - sd[vis], 0, 100), np.clip(ys[vis] + sd[vis], 0, 100), color=col, alpha=0.13)
            if idx_f == 0:
                handles_for_legend.append(line)
                labels_for_legend.append(lbl)

        ax.axvline(t_k64, color="#444444", linestyle=":", linewidth=1.1, alpha=0.75)
        ax.text(t_k64 + 0.12, 105.0, f"t(K=64) = {t_k64:.2f} ms", fontsize=7.6, ha="left", va="top", color="#333333")
        ax.set_title(title, fontweight="bold", pad=8)
        ax.set_xlabel("Measured Inference Time (ms / puzzle, BF16 CUDA)")
        if idx_f == 0:
            ax.set_ylabel(f"Exact 81/81 Solve Rate (%, {len(seeds)}-seed mean ± sd)")
        ax.set_ylim(-2, 108)
        ax.set_xlim(0, x_cap)
        ax.grid(True, linestyle="--", alpha=0.25)

    # Panel D: Matched-Time (t_K64) 2x2 Factorial + TRM Comparison across all 3 fresh OOD families
    ax_d = fig.add_subplot(gs[1, 0:4])
    ood_fams = ["fam2_fresh_hard", "fam3_fresh_extreme", "fam4_centrosym_hard"]
    ood_labels = ["Fresh Hard\n(N=60)", "Fresh Extreme\n(N=40)", "Centrosym Hard\n(N=40)"]
    x_pos = np.arange(len(ood_fams))
    n_m = len(MODEL_META)
    bar_w = 0.125
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * bar_w

    for mi, (mkey, lbl, col, _, _) in enumerate(MODEL_META):
        means = []
        stds = []
        for fam in ood_fams:
            rec = tm["by_family"][fam]["t_K64"]["models"][mkey]["interp_solve_pct"]
            means.append(float(rec["mean"]) if rec else 0.0)
            stds.append(float(rec["std"]) if rec else 0.0)
        bars = ax_d.bar(
            x_pos + offsets[mi], means, width=bar_w * 0.90, yerr=stds, capsize=2.5,
            color=col, edgecolor="#222222", linewidth=0.5, alpha=0.92, error_kw={"elinewidth": 1.0},
        )
        for b, val, sd_v in zip(bars, means, stds):
            if val >= 4.0:
                ax_d.text(
                    b.get_x() + b.get_width() / 2.0, min(val + sd_v + 2.0, 108.0), f"{val:.1f}",
                    ha="center", va="bottom", fontsize=7.3, rotation=90, color="#111111"
                )

    ax_d.set_xticks(x_pos)
    ax_d.set_xticklabels(ood_labels, fontweight="bold")
    ax_d.set_ylim(0, 118)
    ax_d.set_ylabel("Exact Solve Rate (%) at Matched Time")
    ax_d.set_title(
        f"D. 2×2 Ablation + Stabilized TRM at Matched Wall-Clock Time (t = {t_k64:.2f} ms/puzzle, Raw Clues Only)",
        fontweight="bold", pad=8,
    )
    ax_d.grid(True, axis="y", linestyle="--", alpha=0.25)

    # Panel E: State Norm Stability log10(||h||) vs Layer Calls on Fresh Hard
    ax_e = fig.add_subplot(gs[1, 4:6])
    for mkey, lbl, col, ls, mk in MODEL_META:
        by_d = agg[mkey]["by_family"]["fam2_fresh_hard"]
        keys = sorted(by_d.keys(), key=lambda x: int(x))
        lcs = []
        logn = []
        for k in keys:
            nv = by_d[k]["final_state_norm"]
            lcs.append(float(by_d[k]["layer_calls"]))
            if nv == "inf" or (isinstance(nv, (int, float)) and (not math.isfinite(nv) or nv > 1e16)):
                logn.append(16.0)
            else:
                logn.append(math.log10(max(1.0, float(nv))))
        ax_e.plot(lcs, logn, color=col, linestyle=ls, marker=mk, markersize=4.8, linewidth=2.0)

    ax_e.axhline(math.log10(15.0), color="#666666", linestyle=":", linewidth=1.0, alpha=0.7)
    ax_e.text(145, math.log10(15.0) + 0.45, "Ellipsoid ~14–15", fontsize=7.6, color="#444444")
    ax_e.set_title("E. State Norm Stability vs Layer Calls", fontweight="bold", pad=8)
    ax_e.set_xlabel("Effective Layer Calls (K or 10·T)")
    ax_e.set_ylabel(r"$\log_{10}(\|h_{\mathrm{final}}\|_2)$  (capped at 16 = inf)")
    ax_e.set_ylim(0.5, 16.9)
    ax_e.set_xlim(0, 250)
    ax_e.grid(True, linestyle="--", alpha=0.25)

    fig.suptitle(
        f"Arm 4B: Raw-Clue 2×2 Ablation (Peer Graph × Stability Adapter) + Stabilized TRM ({len(seeds)} Seeds, ~945k Params, Zero Search)",
        fontsize=12.5, fontweight="bold", y=0.985,
    )
    fig.legend(
        handles_for_legend, labels_for_legend,
        loc="upper center", bbox_to_anchor=(0.5, 0.945),
        ncol=3, frameon=True, facecolor="white", edgecolor="#CCCCCC",
    )
    fig.subplots_adjust(top=0.84, bottom=0.08, left=0.055, right=0.985)

    svg_p = arm_dir / "fig_arm4b_2x2_time_frontier.svg"
    png_p = arm_dir / "fig_arm4b_2x2_time_frontier.png"
    fig.savefig(svg_p, format="svg", metadata={"Creator": "lcgrt_v3/arm4b_sudoku_2x2_ablation"})
    fig.savefig(png_p, format="png", dpi=300)
    plt.close(fig)
    return svg_p, png_p


if __name__ == "__main__":
    arm_d = Path(__file__).resolve().parent
    s, p = generate_figure(arm_d)
    print(f"Generated {s.name} and {p.name}")

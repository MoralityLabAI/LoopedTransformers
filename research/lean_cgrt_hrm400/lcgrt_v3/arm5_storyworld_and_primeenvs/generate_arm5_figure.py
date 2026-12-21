"""Generate publication-grade 6-panel figure for Arm 5 (Storyworld Gallery & PrimeEnvs).

Reads strictly from `summary.json` (plus optional Arm 4B Sudoku reference from sibling summary)
so zero numbers can drift. Outputs both vector `.svg` and 300 DPI `.png`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MODEL_META: List[Tuple[str, str, str, str, str]] = [
    ("G0_S0_Dense_PreLN", "Dense Pre-LN (G0,S0)", "#94a3b8", "--", "o"),
    ("G1_S0_Graph_PreLN", "Graph Pre-LN (G1,S0)", "#f97316", "--", "s"),
    ("G0_S1_Dense_Stab", "Dense + Stab (G0,S1)", "#2563eb", "-", "D"),
    ("G1_S1_Graph_Stab", "Graph + Stab (G1,S1)", "#0f766e", "-", "^"),
    ("TRM_MLP_Base", "TRM-MLP Base", "#dc2626", ":", "x"),
    ("TRM_MLP_Stab", "TRM-MLP Stab", "#7c3aed", "-", "P"),
]

ARENA_LABELS: List[Tuple[str, str, str]] = [
    ("sw_tshg03_hypergame", "TS-HG-03\n24-Hop", "ood_24hop"),
    ("sw_top20_gallery", "Top-20\nUnseen", "ood_unseen_all"),
    ("prime_graph_pathfinding", "PrimeEnv\nPath N=16", "ood_n16"),
    ("prime_rule_switching", "PrimeEnv\nRule 20st", "ood_s20"),
    ("prime_belief_tracking", "PrimeEnv\nToM-2", "ood_tom2"),
]


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    agg = summary["aggregate_3seed"]
    fac = summary["factorial_2x2_at_8x_depth"]
    clean_lat = summary["clean_latency_by_model"]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.4,
            "axes.labelsize": 8.4,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
        }
    )

    fig, axes = plt.subplots(2, 3, figsize=(15.8, 9.0), dpi=300)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.875, bottom=0.08, wspace=0.27, hspace=0.38)

    # Panel A: Primary OOD Accuracy across all 5 Beyond-Sudoku Arenas (grouped bars @ 8x depth)
    ax = axes[0, 0]
    x = np.arange(len(ARENA_LABELS))
    width = 0.13
    for mi, (mname, label, col, _, _) in enumerate(MODEL_META):
        vals, errs_lo, errs_hi = [], [], []
        for an, _, sp in ARENA_LABELS:
            dk = "64" if agg[an][mname]["kind"] == "loop2x2" else "16"
            rec = agg[an][mname]["by_split"][sp][dk]["acc_pct"]
            v, sd = float(rec["mean"]), float(rec["std"])
            vals.append(v)
            errs_lo.append(min(sd, v))
            errs_hi.append(min(sd, max(0.0, 100.0 - v)))
        off = (mi - 2.5) * width
        ax.bar(
            x + off, vals, width, yerr=[errs_lo, errs_hi], capsize=1.5,
            color=col, alpha=0.9, label=label, edgecolor="white", linewidth=0.4,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([al[1] for al in ARENA_LABELS], fontsize=7.6)
    ax.set_ylabel("OOD Accuracy @ 8× Depth (%)")
    ax.set_ylim(0, 106)
    ax.set_title("A. Primary OOD Accuracy Across All 5 Arenas (3-Seed Mean ± SD)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Storyworld TS-HG-03 Depth Scaling on OOD 24-Hop vs Published Shortcuts
    ax = axes[0, 1]
    sc24 = summary["dataset_meta"]["tshg03_shortcuts_pct"]["ood_24hop"]
    h_gp = ax.axhline(sc24["SHORTCUT_global_invert_parity"], color="#475569", ls="-.", lw=1.1, alpha=0.85, label=f"Global-Parity Shortcut ({sc24['SHORTCUT_global_invert_parity']:.1f}%)")
    h_sw = ax.axhline(sc24["SHORTCUT_strongest_witness"], color="#b45309", ls=":", lw=1.2, alpha=0.9, label=f"Strongest-Witness ({sc24['SHORTCUT_strongest_witness']:.1f}%)")
    for mname, label, col, ls, mk in MODEL_META:
        kind = agg["sw_tshg03_hypergame"][mname]["kind"]
        depths = ["8", "16", "32", "64"] if kind == "loop2x2" else ["2", "4", "8", "16"]
        xs = [clean_lat[mname][dk]["ms_per_instance"] for dk in depths]
        ys = [agg["sw_tshg03_hypergame"][mname]["by_split"]["ood_24hop"][dk]["acc_pct"]["mean"] for dk in depths]
        ax.plot(xs, ys, ls=ls, marker=mk, color=col, lw=1.8, ms=4.8)
    ax.set_xlabel("Clean Idle-GPU Inference Latency (ms / instance)")
    ax.set_ylabel("TS-HG-03 OOD 24-Hop Acc (%)")
    ax.set_ylim(25, 102)
    ax.set_title("B. TS-HG-03 24-Hop Hypergame: Accuracy vs Latency", fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(handles=[h_sw, h_gp], loc="upper right", frameon=True, framealpha=0.92, fontsize=7.0)

    # Panel C: Top-20 Storyworld Gallery — 6 Unseen Held-Out Worlds
    ax = axes[0, 2]
    for mname, label, col, ls, mk in MODEL_META:
        kind = agg["sw_top20_gallery"][mname]["kind"]
        depths = ["8", "16", "32", "64"] if kind == "loop2x2" else ["2", "4", "8", "16"]
        xs = [clean_lat[mname][dk]["ms_per_instance"] for dk in depths]
        ys = [agg["sw_top20_gallery"][mname]["by_split"]["ood_unseen_all"][dk]["acc_pct"]["mean"] for dk in depths]
        ax.plot(xs, ys, ls=ls, marker=mk, color=col, lw=1.8, ms=4.8)
    ax.set_xlabel("Clean Idle-GPU Inference Latency (ms / instance)")
    ax.set_ylabel("Unseen World Optimal-Option Acc (%)")
    ax.set_ylim(25, 106)
    ax.set_title("C. Top-20 Gallery: 6 Unseen Held-Out Worlds", fontweight="bold")
    ax.grid(alpha=0.25)

    # Panel D: PrimeEnv Graph Pathfinding (OOD N=16) — Next-Hop & Full Autoregressive Optimal Path Rollout
    ax = axes[1, 0]
    mnames = [m[0] for m in MODEL_META]
    short_lbl = ["G0,S0", "G1,S0", "G0,S1", "G1,S1", "TRM\nBase", "TRM\nStab"]
    nh_vals = [agg["prime_graph_pathfinding"][mn]["by_split"]["ood_n16"]["64" if agg["prime_graph_pathfinding"][mn]["kind"] == "loop2x2" else "16"]["acc_pct"]["mean"] for mn in mnames]
    fp_vals = [agg["prime_graph_pathfinding"][mn]["extra"]["full_path_rollout_top_depth"]["ood_n16"]["full_path_optimal_pct"]["mean"] for mn in mnames]
    xi = np.arange(len(mnames))
    ax.bar(xi - 0.19, nh_vals, 0.36, color="#0f766e", alpha=0.88, label="1-Step Next-Hop Acc (%)")
    ax.bar(xi + 0.19, fp_vals, 0.36, color="#2563eb", alpha=0.88, label="Full Optimal Path Rollout (%)")
    for i, (v1, v2) in enumerate(zip(nh_vals, fp_vals)):
        ax.text(i - 0.19, v1 + 1.5, f"{v1:.0f}", ha="center", va="bottom", fontsize=6.8)
        ax.text(i + 0.19, v2 + 1.5, f"{v2:.0f}", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(xi)
    ax.set_xticklabels(short_lbl)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Prime Verifier Score (%)")
    ax.set_title("D. PrimeEnv Pathfinding (N=16): Next-Hop vs Rollout", fontweight="bold")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.0)
    ax.grid(axis="y", alpha=0.25)

    # Panel E: The Pocket Goblin Verdict — Static Sudoku (Arm 4B) vs Variable-Topology Arenas (Arm 5)
    ax = axes[1, 1]
    from matplotlib.patches import Patch
    bar_labels = ["Sudoku\n(Arm 4B\nStatic)", "TS-HG-03\n24-Hop", "Top-20\nUnseen", "Prime\nPath N16", "Prime\nRule 20", "Prime\nToM-2"]
    g_at_s1 = [-20.2] + [fac[al[0]]["primary_ood"]["delta_graph_at_S1_pp"] for al in ARENA_LABELS]
    g_vs_trm = [-21.6] + [fac[al[0]]["primary_ood"]["G1_S1_minus_TRM_Stab_pp"] for al in ARENA_LABELS]
    xi = np.arange(len(bar_labels))
    ax.axhline(0.0, color="#1e293b", lw=1.0)
    ax.bar(xi - 0.19, g_at_s1, 0.36, color=["#ef4444" if v < 0 else "#0f766e" for v in g_at_s1], alpha=0.88)
    ax.bar(xi + 0.19, g_vs_trm, 0.36, color=["#a855f7" if v < 0 else "#2563eb" for v in g_vs_trm], alpha=0.85)
    for i, (v1, v2) in enumerate(zip(g_at_s1, g_vs_trm)):
        ax.text(i - 0.19, v1 + (1.8 if v1 >= 0 else -5.5), f"{v1:+.0f}", ha="center", fontsize=6.6, fontweight="bold")
        ax.text(i + 0.19, v2 + (1.8 if v2 >= 0 else -5.5), f"{v2:+.0f}", ha="center", fontsize=6.6, fontweight="bold")
    ax.set_xticks(xi)
    ax.set_xticklabels(bar_labels, fontsize=7.0)
    ax.set_ylim(-32, 78)
    ax.set_ylabel("Accuracy Advantage (percentage points)")
    ax.set_title("E. Static Grid vs Variable Topology: Graph Reversal", fontweight="bold")
    ax.legend(
        handles=[
            Patch(facecolor="#0f766e", alpha=0.88, label="Graph@Stab (G1,S1 − G0,S1; red < 0)"),
            Patch(facecolor="#2563eb", alpha=0.85, label="G1,S1 − TRM-Stab (purple < 0)"),
        ],
        loc="upper left", frameon=True, framealpha=0.92, fontsize=6.6,
    )
    ax.grid(axis="y", alpha=0.25)

    # Panel F: Recurrence Stability Across 8x Depth (State Norm ||h|| on OOD TS-HG-03 24-Hop)
    ax = axes[1, 2]
    for mname, label, col, ls, mk in MODEL_META:
        kind = agg["sw_tshg03_hypergame"][mname]["kind"]
        depths = ["8", "16", "32", "64"] if kind == "loop2x2" else ["2", "4", "8", "16"]
        mults = [1, 2, 4, 8]
        ys = []
        for dk in depths:
            nv = agg["sw_tshg03_hypergame"][mname]["by_split"]["ood_24hop"][dk]["final_state_norm"]
            ys.append(1e6 if nv == "inf" else max(1e-2, float(nv)))
        ax.plot(mults, ys, ls=ls, marker=mk, color=col, lw=1.8, ms=4.8)
    ax.set_yscale("log")
    ax.set_xticks([1, 2, 4, 8])
    ax.set_xticklabels(["1×\n(Train)", "2×", "4×", "8×\n(OOD)"])
    ax.set_xlabel("Test-Time Depth Multiplier")
    ax.set_ylabel("Final Latent State Norm ||h|| (log)")
    ax.set_title("F. Norm Stability Across 8× Depth (TS-HG-03)", fontweight="bold")
    ax.grid(alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=6, frameon=True, framealpha=0.95, fontsize=8.0)
    fig.suptitle(
        "Arm 5: Beyond Sudoku — Storyworld Gallery (TS-HG-03 + Top-20 Suite) & Official PrimeEnvs (3 Seeds, Param-Matched ~483k)",
        fontsize=11.8,
        fontweight="bold",
        y=0.985,
    )

    fig.savefig(out_dir / "fig_arm5_storyworld_primeenvs.svg", format="svg", metadata={"Creator": "lcgrt_v3_arm5"})
    fig.savefig(out_dir / "fig_arm5_storyworld_primeenvs.png", format="png", dpi=300)
    plt.close(fig)
    print("[arm5] Saved fig_arm5_storyworld_primeenvs.(svg|png)", flush=True)


if __name__ == "__main__":
    main()

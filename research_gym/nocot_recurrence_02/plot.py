"""Plot direct, trace, and matched-control task readouts from evidence/cells.csv."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    root = Path(__file__).parent / "evidence"
    with (root / "cells.csv").open() as f:
        data = list(csv.DictReader(f))
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.2), constrained_layout=True)
    panels = [
        (
            "Compressed symbolic student · seed 163",
            [
                ("SLM/compress/compute", "163", a, label)
                for a, label in [
                    ("dense", "Dense direct"),
                    ("bpd_keep", "BPD rank 8"),
                    ("svd_keep", "SVD rank 8"),
                    ("reset", "Reset"),
                ]
            ],
        ),
        (
            "Trace-trained symbolic students",
            [
                ("SLM/trace/compute", s, a, f"{name} · {s}")
                for a, name in [
                    ("dense", "Direct"),
                    ("trace", "Explicit trace"),
                    ("filler", "Filler"),
                ]
                for s in ("151", "163")
            ],
        ),
        (
            "Pretrained Sudoku · exact board",
            [
                ("Sudoku/" + m, "released", a, f"{label} · {m}")
                for a, label in [
                    ("dense", "Dense"),
                    ("reset", "Reset"),
                    ("bpd_keep", "BPD rank 8"),
                ]
                for m in ("gaoxin492", "yagizdevre")
            ],
        ),
        (
            "Tiny Aleph · indexed recall",
            [
                ("Aleph/continued/synthetic_indexed_recall7", s, a, f"{label} · {s}")
                for a, label in [
                    ("baseline", "Dense"),
                    ("bpd_selective", "BPD subspace"),
                ]
                for s in ("151", "163")
            ],
        ),
        (
            "Hybrid skill packages · dense",
            [
                ("Hybrid/" + m, "released", "dense", m.title())
                for m in ("curation", "retrieval", "repair", "deduction", "stopping")
            ],
        ),
        (
            "Deuterium synthetic pilot · seed 997",
            [
                ("Deuterium/followup-pilot", "997", a, label)
                for a, label in [
                    ("dense", "Dense"),
                    ("vpd", "Readout VPD edit"),
                    ("reset", "Reset"),
                ]
            ],
        ),
    ]
    colors = ["#126a73", "#bb4d24", "#7056a0", "#458241", "#274a70", "#975974"]
    for ax, (title, series) in zip(axes.flat, panels, strict=True):
        for i, (checkpoint, seed, arm, label) in enumerate(series):
            rows = sorted(
                (
                    r
                    for r in data
                    if (r["checkpoint"], r["seed"], r["arm"]) == (checkpoint, seed, arm)
                ),
                key=lambda r: int(r["depth"]),
            )
            assert len(rows) == 7, (checkpoint, arm)
            ax.plot(
                [int(r["depth"]) for r in rows],
                [100 * int(r["correct"]) / int(r["n"]) for r in rows],
                label=label,
                color=colors[i],
                marker=("o", "s", "^", "D", "+", "x")[i],
                markersize=4,
                linewidth=1.6,
                linestyle=("-", "--", "-.", ":", "--", "-")[i],
            )
        ax.set_xscale("log", base=2)
        ax.set_xticks(
            [1, 2, 3, 4, 6, 8, 16], labels=["1", "2", "3", "4", "6", "8", "16"]
        )
        ax.set_ylim(-5, 105)
        ax.set_title(title, loc="left", fontsize=11, weight="bold")
        ax.set_xlabel("Native recurrence depth")
        ax.set_ylabel("Exact task accuracy (%)")
        ax.grid(axis="y", alpha=0.2)
        ax.legend(fontsize=8, loc="best", framealpha=0.85)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(root / "recurrence.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()

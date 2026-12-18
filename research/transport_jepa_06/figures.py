"""Rebuild report charts from the raw per-fit development curves (matplotlib)."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt

from analyse import read, score

E = Path("evidence")
COLORS = ["#354b64", "#007b6d", "#bd6322", "#76558b"]
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.labelcolor": "#354b64",
        "text.color": "#142d41",
        "xtick.color": "#354b64",
        "ytick.color": "#354b64",
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#e2e6eb",
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.axisbelow": True,
    }
)


def chart(data, arms, labels, target, title):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.35))
    for i, (arm, label) in enumerate(zip(arms, labels, strict=True)):
        runs = [d["rows"][1:] for (s, a), d in data.items() if a == arm]
        acc = np.array([[score(row) * 100 for row in run] for run in runs])
        times = np.array([[row["seconds"] for row in run] for run in runs])
        grid = [r["step"] for r in runs[0]]
        axes[0].plot(grid, acc.mean(0), lw=2.4, color=COLORS[i], label=label)
        # Only draw the elapsed curve where all fits have at least one recorded grid point.
        ts = np.linspace(times[:, 0].max(), times[:, -1].min(), 200)
        elapsed = np.array(
            [
                v[np.searchsorted(t, ts, side="right") - 1]
                for v, t in zip(acc, times, strict=True)
            ]
        )
        axes[1].plot(ts, elapsed.mean(0), lw=2.4, color=COLORS[i])
    for ax, caption, xlabel in zip(
        axes,
        ("Fixed updates", "Common elapsed time"),
        ("Optimizer updates", "Training seconds"),
        strict=True,
    ):
        ax.set_title(caption, pad=10)
        ax.set_xlabel(xlabel)
        ax.set_ylim(-2, 103)
        ax.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
    axes[0].set_ylabel("Exact-set accuracy")
    fig.suptitle(title, x=0.06, y=0.97, ha="left", weight="bold", fontsize=14)
    fig.legend(loc="upper left", bbox_to_anchor=(0.055, 0.914), frameon=False, ncol=3)
    fig.subplots_adjust(wspace=0.23, left=0.09, bottom=0.16, top=0.71, right=0.98)
    fig.savefig(E / target, dpi=170)
    plt.close(fig)


def transfer_chart(tiers):
    keys = ["A1", "B1", "C1", "Cl2"]
    labels = ["AdamW", "Original Muon", "Global Muon", "Global + L2"]
    fig, axes = plt.subplots(1, len(tiers), figsize=(10, 4.5), sharey=True)
    for ax, key in zip(axes, tiers, strict=True):
        data = read(E / f"{key}.jsonl.gz")
        for arm, label, color in zip(keys, labels, COLORS, strict=True):
            runs = [d["rows"][1:] for (s, a), d in data.items() if a == arm]
            acc = np.array([[score(row) * 100 for row in run] for run in runs])
            ax.plot(
                [r["step"] for r in runs[0]],
                acc.mean(0),
                label=label,
                color=color,
                lw=2.25,
            )
        ax.set_title(f"{next(iter(data.values()))['params']:,} parameters", pad=10)
        ax.set_xlabel("Optimizer updates")
        ax.set_ylim(-1, 102)
        ax.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
    axes[0].set_ylabel("Whole-world accuracy")
    fig.suptitle(
        "Recurrent transformer transfer across six task families",
        x=0.06,
        y=0.97,
        ha="left",
        weight="bold",
        fontsize=14,
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.055, 0.914),
        frameon=False,
        ncol=4,
    )
    fig.subplots_adjust(wspace=0.2, left=0.09, bottom=0.16, top=0.71, right=0.98)
    fig.savefig(E / "transfer.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    chart(
        read(E / "mixer.jsonl.gz"),
        ["C1", "C2", "Cnoise"],
        ["Global Muon", "Frozen teacher", "Matched noise"],
        "primary.png",
        "Global Muon on the mixer  /  60 paired fits per arm",
    )
    chart(
        read(E / "replicate.jsonl.gz"),
        ["C1", "C2", "Cl2"],
        ["Global Muon", "Frozen teacher", "Activation L2"],
        "replicate.png",
        "Mixer replication  /  16 fresh paired fits per arm",
    )
    tiers = [
        str(i["width"])
        for i in json.loads(Path("transfer.json").read_text())
        if (E / f"{i['width']}.jsonl.gz").exists()
    ]
    if len(tiers) >= 2:
        transfer_chart(tiers)

"""Rebuild tabulated estimates and learning curves from a qualification run."""

from collections import defaultdict
import csv
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean

from .experiment import ARMS, TASKS, write_json
from .tasks import CLASSES


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def paired(left, right):
    if left.keys() != right.keys():
        raise ValueError("unpaired training seeds")
    diffs = [left[seed] - right[seed] for seed in sorted(left)]
    observed = abs(sum(diffs))
    return {
        "deltas": diffs, "mean": mean(diffs), "positive_seeds": sum(d > 0 for d in diffs),
        "sign_flip_p": sum(abs(sum(s * d for s, d in zip(signs, diffs))) >= observed - 1e-12
                           for signs in product((-1, 1), repeat=len(diffs))) / 2**len(diffs),
    }


def gate(dev, confirm, selection, rate):
    def subset(rows, arm, lr, metric):
        return {r["seed"]: metric(r) for r in rows
                if (r["task"], r["arm"], r["lr"]) == ("modular", arm, lr)}

    def auc(row):
        return row["dev_auc"]

    def final(row):
        return row["within_horizon"]["clean"]["4"]["accuracy"]

    comparisons = {f"common_rate_correct_vs_{arm}": paired(
        subset(dev, "correct", rate, auc), subset(dev, arm, rate, auc)
    ) for arm in ("ordinary", "shuffled", "random")}
    comparisons["selected_rate_correct_vs_ordinary"] = paired(
        subset(confirm, "correct", selection["modular"]["correct"], final),
        subset(confirm, "ordinary", selection["modular"]["ordinary"], final),
    )
    passed = all(c["mean"] >= 0.05 and c["positive_seeds"] >= 4 for c in comparisons.values())
    return {"transformer_screen_passed": passed, "accelerator_gate": "closed", "comparisons": comparisons}


def summary(dev, confirm, selection):
    result = []
    for task, arm in product(TASKS, ARMS):
        rates = sorted({r["lr"] for r in dev if r["task"] == task and r["arm"] == arm})
        for rate in rates:
            group = [r for r in dev if (r["task"], r["arm"], r["lr"]) == (task, arm, rate)]
            scores = [r for r in confirm if (r["task"], r["arm"], r["lr"]) == (task, arm, rate)]
            horizons = [r["within_horizon"] for r in scores]
            extended = [r["extended_horizon"] for r in scores if "extended_horizon" in r]
            counts = [r["dev_tokens_to_80_percent"] for r in group if r["dev_tokens_to_80_percent"] is not None]
            relative_retention = [r["retention_change"] for r in group if r["retention_change"] is not None]
            result.append({
                "task": task, "arm": arm, "lr": rate, "selected": rate == selection[task][arm],
                "n_seeds": len(group), "tokens_per_fit": group[0]["tokens"],
                "dev_auc": mean(r["dev_auc"] for r in group),
                "dev_final": mean(r["dev_final"] for r in group),
                "dev_crossed_80_percent": len(counts), "dev_mean_tokens_to_80_if_reached": mean(counts) if counts else None,
                "dev_retention_change": mean(relative_retention) if relative_retention else None,
                **{f"confirm_{kind}_{depth}": mean(r[kind][str(depth)]["accuracy"] for r in horizons)
                   for kind, depth in product(("clean", "corrupt"), (1, 4, 6, 8))},
                **{f"extended_clean_{depth}": mean(r["clean"][str(depth)]["accuracy"] for r in extended) if extended else None
                   for depth in (4, 6, 8)},
                "recovered": sum(r["recovered"] for r in horizons),
                "recoverable": sum(r["clean_correct_at_trained_depth_after_break"] for r in horizons),
                "gap_reduction": mean(r["corruption_gap_change"] for r in horizons),
                "seconds_per_fit": mean(r["seconds"] for r in group),
                "aux_forward_seconds_per_fit": mean(r.get("auxiliary_forward_seconds", 0) for r in group),
            })
    return result


def plot(out, dev, selection):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.8), layout="constrained")
    for task, ax in zip(TASKS, axes.flat):
        ceiling = 1 / CLASSES[task]
        for arm in ARMS:
            curves = defaultdict(list)
            for r in dev:
                if (r["task"], r["arm"], r["lr"]) == (task, arm, selection[task][arm]):
                    for p in r["dev_curve"]:
                        curves[p["tokens"]].append(p["accuracy"])
            tokens = sorted(curves)
            line, = ax.plot(tokens, [mean(curves[t]) for t in tokens], label=arm)
            ax.fill_between(tokens, [min(curves[t]) for t in tokens], [max(curves[t]) for t in tokens],
                            alpha=0.07, color=line.get_color())
            ceiling = max(ceiling, *(max(v) for v in curves.values()))
        ax.axvline(0.6 * tokens[-1], linestyle=":", color="0.35")
        ax.axhline(1 / CLASSES[task], linestyle="--", color="0.65", linewidth=0.9)
        ax.set_title(task.upper() if task == "lbf" else task.title())
        ax.set(xlabel="Processed tokens", ylabel="Dev exact accuracy", ylim=(0, math.ceil(10 * ceiling) / 10 + 0.02))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=0.16)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside upper center", ncols=6, frameon=False)
    fig.savefig(out / "learning-curves.png", dpi=155)
    plt.close(fig)


def report(out: Path):
    protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
    selected = json.loads((out / "selection.json").read_text(encoding="utf-8"))
    dev, confirm = (rows(out / name) for name in ("development.jsonl", "confirmation.jsonl"))
    expected = set(product(protocol["tasks"], protocol["arms"], protocol["seeds"], protocol["rates"]))
    for records in (dev, confirm):
        if len(records) != len(expected) or {(r["task"], r["arm"], r["seed"], r["lr"]) for r in records} != expected:
            raise ValueError("incomplete or duplicate qualification cells")
    estimates = summary(dev, confirm, selected)
    with (out / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(estimates[0]))
        writer.writeheader()
        writer.writerows(estimates)
    if not protocol["smoke"]:
        write_json(out / "gate.json", gate(dev, confirm, selected, min(protocol["rates"])))
    plot(out, dev, selected)

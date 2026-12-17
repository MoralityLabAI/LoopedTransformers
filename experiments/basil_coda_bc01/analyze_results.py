"""Recompute descriptive BC01 tables and a figure from saved raw receipts."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def analyze(folder: Path) -> dict:
    rows = read(folder / "raw.jsonl")
    prefixes = {(r["case_id"], r["stage"]): r for r in rows if r["arm"] == "prefix"}
    cases = sorted({case for case, stage in prefixes})
    output = {"n_cases": len(cases), "n_pair_ids": len({r["root_id"] for r in rows}),
              "prefix": [], "patches": [], "single_drop": []}
    for k in range(8):
        rr = [prefixes[c, k] for c in cases]
        full = [prefixes[c, 7] for c in cases]
        output["prefix"].append({"k": k, "correct": sum(r["correct"] for r in rr),
            "digit_correct": sum(r["digit_correct"] for r in rr),
            "wins_vs_full": sum(r["correct"] and not b["correct"] for r,b in zip(rr,full)),
            "losses_vs_full": sum(b["correct"] and not r["correct"] for r,b in zip(rr,full)),
            "mean_gold_probability": statistics.mean(r["gold_probability"] for r in rr)})
    for k in [0, 3, 5]:
        for arm in ["self_patch", "donor_patch", "shuffled_delta"]:
            rr = [r for r in rows if r["arm"] == arm and r["stage"] == k]
            if not rr:
                continue
            out = {"stage": k, "arm": arm, "n_cases": len(rr),
                "recipient_correct": sum(r["correct"] for r in rr),
                "donor_answer_hits": sum(r["donor_answer_full_correct"] for r in rr),
                "median_dose_l2": statistics.median(r["dose_l2"] for r in rr),
                "mean_recipient_minus_donor_margin": statistics.mean(r["gold_counterfactual_margin"] for r in rr)}
            if arm == "shuffled_delta":
                ratios = [r["dose_l2"]/r["donor_dose_l2"] for r in rr if r["donor_dose_l2"]]
                out["dose_ratio_min"] = min(ratios)
                out["dose_ratio_max"] = max(ratios)
            output["patches"].append(out)
    for block in range(7):
        rr = [r for r in rows if r["arm"] == "single_drop" and r["stage"] == block]
        if rr:
            output["single_drop"].append({"coda_block": block+1,
                "correct": sum(r["correct"] for r in rr),
                "wins_vs_full": sum(r["correct"] and not prefixes[r["case_id"],7]["correct"] for r in rr),
                "losses_vs_full": sum(prefixes[r["case_id"],7]["correct"] and not r["correct"] for r in rr)})
    fixture = {r["root_id"]:r for r in json.loads((folder / "fixtures.json").read_text())}
    output["last_block_overwrites"] = []
    for c in cases:
        a,b = prefixes[c,6], prefixes[c,7]
        if a["correct"] and not b["correct"]:
            output["last_block_overwrites"].append({"case_id":c,
                "prompt":fixture[a["root_id"]][a["side"]+"_prompt"], "answer":a["answer"],
                "six_blocks":a["predicted_text"], "seven_blocks":b["predicted_text"],
                "p6":a["gold_probability"], "p7":b["gold_probability"]})
    return output


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).parent)
    args = p.parse_args()
    output = {name:analyze(args.root / "results" / name) for name in ["pilot32", "stress32"]}
    for name in ["rollout_elementary", "rollout_stress"]:
        path = args.root / "results" / name / "summary.json"
        if path.exists():
            output[name] = json.loads(path.read_text())
    outdir = args.root / "analysis"
    outdir.mkdir(exist_ok=True)
    (outdir / "summary.json").write_text(json.dumps(output, indent=2, sort_keys=True)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.labelcolor":"#253247","text.color":"#253247"})
    fig, axes = plt.subplots(1, 2, figsize=(12.4,4.8), constrained_layout=True)
    for name, label, color in [("pilot32","Elementary (64 cases)","#175a90"),
                                ("stress32","Harder arithmetic (64 cases)","#d17329")]:
        data=output[name]["prefix"]
        axes[0].plot([x["k"] for x in data],[100*x["correct"]/64 for x in data],
                     marker="o",linewidth=2.2,label=label,color=color)
    axes[0].set(xlabel="Coda blocks before the fixed readout",ylabel="Correct first answer token (%)",
                title="Answer readout becomes useful late",xticks=range(8),ylim=(-3,105))
    axes[0].legend(frameon=False,loc="upper left")
    axes[0].grid(axis="y",alpha=.18)
    patch=output["pilot32"]["patches"]
    for arm,label,color in [("donor_patch","Counterfactual answer state","#175a90"),
                            ("shuffled_delta","Shuffled delta at matched dose","#7a8694")]:
        rr=[x for x in patch if x["arm"]==arm]
        axes[1].plot([x["stage"] for x in rr],[100*x["donor_answer_hits"]/x["n_cases"] for x in rr],
                     marker="o",linewidth=2.2,label=label,color=color)
    axes[1].set(xlabel="Boundary used for the answer-position patch",ylabel="Counterfactual answer emitted (%)",
                title="Donor information controls the late answer",xticks=[0,3,5],ylim=(-3,105))
    axes[1].legend(frameon=False,loc="upper left",fontsize=9)
    axes[1].grid(axis="y",alpha=.18)
    fig.suptitle("Basil-1B coda pilot | one initial-noise call, fixed answer prefix",fontsize=14,fontweight="bold")
    fig.savefig(outdir / "coda_pilot.png",dpi=180,bbox_inches="tight")
    fig.savefig(outdir / "coda_pilot.svg",bbox_inches="tight")
    svg = outdir / "coda_pilot.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines())+"\n")
    print(json.dumps({"output":str(outdir),"summaries":list(output)}))


if __name__=="__main__":
    main()

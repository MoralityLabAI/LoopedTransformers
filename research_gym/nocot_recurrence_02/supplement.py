"""Preserve non-accuracy endpoints and same-budget paired effects in public receipts."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def main(result_dir, out):
    rng = np.random.default_rng(281001)
    routing = []
    transfer = []
    benchmark = []
    student = []
    cost = []

    def paired(name, seed, first, second):
        assert first.keys() == second.keys()
        delta = np.array([int(first[k]) - int(second[k]) for k in sorted(first)])
        boot = rng.choice(delta, size=(4000, len(delta))).mean(axis=1)
        low, hi = np.quantile(boot, [0.025, 0.975])
        return dict(
            comparison=name,
            seed=seed,
            n=len(delta),
            correct_a=sum(first.values()),
            correct_b=sum(second.values()),
            repairs=int((delta > 0).sum()),
            regressions=int((delta < 0).sum()),
            difference=delta.mean(),
            lo95=low,
            hi95=hi,
        )

    for vf in sorted(result_dir.glob("*/*/verified.json")):
        base = vf.parent
        if (base / "routing-mass.json").exists():
            d = json.loads((base / "routing-mass.json").read_text())
            routing.append(d)
        if (base / "procedural.json").exists():
            d = json.loads((base / "procedural.json").read_text())
            groups = defaultdict(dict)
            for r in d["rows"]:
                key = (r["recipe"], r["mode"])
                groups[key][r["root"]] = r["correct"]
            transfer.append(
                paired(
                    "procedural latent and halt vs final-only",
                    d["seed"],
                    groups["procedural_latent_halt", "learned_halt"],
                    groups["terminal", "scheduled"],
                )
            )
        for p in base.glob("*/probe.json"):
            d = json.loads(p.read_text())
            worker = base / (p.parent.name + ".worker.log")
            benchmark.append(
                dict(
                    artifact=json.loads(vf.read_text())["id"],
                    draw=p.parent.name,
                    worker_outcome=(
                        worker.read_text().strip().splitlines()[-1]
                        if worker.exists() and worker.stat().st_size
                        else None
                    ),
                    **d,
                )
            )
        if (base / "capture.json").exists():
            d = json.loads((base / "capture.json").read_text())
            if "recipe" in d:
                groups = defaultdict(dict)
                for r in d["rows"]:
                    groups[r["arm"], r["depth"]][r["root"]] = r["correct"]
                if groups:
                    for control in (
                        "dense",
                        "random_keep",
                        "svd_keep",
                        "rotated_keep",
                        "shuffled_keep",
                    ):
                        student.append(
                            dict(
                                recipe=d["recipe"],
                                budget=d["budget"],
                                **paired(
                                    "BPD keep vs " + control + " at R3",
                                    d["seed"],
                                    groups["bpd_keep", 3],
                                    groups[control, 3],
                                ),
                            )
                        )
            if d.get("model") and "development" in d:
                stop = [
                    r
                    for r in d["development"]
                    if r["arm"] == "adaptive_valid" and r["stopped"]
                ]
                cost.append(
                    dict(
                        model=d["model"],
                        n=len(stop),
                        correct=sum(r["correct"] for r in stop),
                        mean_visits=np.mean([r["visits"] for r in stop]),
                        max_visits=max(r["visits"] for r in stop),
                    )
                )
    for name, data in [
        ("language-development", benchmark),
        ("routing-mass", routing),
        ("procedural-transfer", transfer),
        ("matched-selection", student),
        ("sudoku-stopping", cost),
    ]:
        (out / (name + ".json")).write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))

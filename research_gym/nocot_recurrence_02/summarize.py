"""Summarize digest-verified Actions captures, conditioned on fitted checkpoint."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import runpy
from collections import defaultdict
from fractions import Fraction
from math import sqrt
from pathlib import Path

import numpy as np


def csv_file(path, rows):
    with path.open("w") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def digest(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


def analyze(results, output, power_script):
    output.mkdir(exist_ok=True, parents=True)
    points = defaultdict(dict)
    gates, costs = [], defaultdict(list)
    registry, models = [], []
    raw = []
    for vfile in sorted(results.glob("*/*/verified.json")):
        d = vfile.parent
        artifact = json.loads(vfile.read_text())
        url = f"https://github.com/MoralityLabAI/{artifact['repo']}/actions/runs/{artifact['run']}/artifacts/{artifact['id']}"
        registry.append(dict(**artifact, url=url))

        def gate(label, seed, passed, correct, total, chance, threshold, **extra):
            gates.append(
                dict(
                    checkpoint=label,
                    seed=seed,
                    passed=bool(passed),
                    correct=correct,
                    n=total,
                    chance=chance,
                    threshold=threshold,
                    artifact=artifact["id"],
                    **extra,
                )
            )

        def ingest(label, seed, rows):
            for r in rows:
                arm, depth = r["arm"], r.get("depth", r.get("consumed_operations"))
                root = str(r.get("root", r.get("root_id")))
                cluster = str(r.get("cluster", root))
                if label.startswith("Hybrid/"):
                    cluster = root.split("/")[-1]
                if arm == "adaptive_valid" and not r["stopped"]:
                    continue
                if arm == "adaptive_valid":
                    depth = 16  # one final response at the maximum allowed budget
                key = (label, str(seed), arm, depth)
                rid = digest(root)
                assert rid not in points[key], (key, root)
                ok = int(r["correct"])
                points[key][rid] = (digest(cluster), ok)
                cost = [
                    r.get("visits", r.get("observed_visits")),
                    r.get("generated_tokens", r.get("text_cot_tokens")),
                    r.get("latency_ms"),
                    r.get("peak_rss_kib"),
                    r.get("core_matmul_flops"),
                ]
                costs[key].append(cost)
                raw.append(
                    [
                        artifact["id"],
                        label,
                        seed,
                        arm,
                        depth,
                        rid,
                        digest(cluster),
                        ok,
                        *cost,
                    ]
                )

        for file in sorted(d.glob("*.json")):
            if file.name == "verified.json":
                continue
            z = json.loads(file.read_text())
            if not isinstance(z, dict):
                continue
            seed = z.get("seed", "released")
            for name in (
                "training",
                "factor_source",
                "factors",
                "checkpoint_sha256",
                "sha256",
                "original_evidence",
            ):
                if name in z:
                    models.append(
                        dict(
                            artifact=artifact["id"],
                            file=file.name,
                            field=name,
                            value=z[name],
                        )
                    )
            if file.name == "extra.json":
                ingest(z["checkpoint"], seed, z["rows"])
            elif "model" in z and "development" in z:
                label = "Sudoku/" + z["model"]
                gate(
                    label,
                    seed,
                    z["qualified"],
                    sum(r["correct"] for r in z["qualification"]),
                    8,
                    z["chance"],
                    z["threshold"],
                )
                ingest(label, seed, z["development"])
            elif "fit_relative_output_residual" in z:
                label = "Sudoku/" + d.name.split("-")[2]
                models.append(
                    dict(
                        artifact=artifact["id"],
                        file=file.name,
                        field="factor_fit",
                        value=z,
                    )
                )
                for f in sorted(d.glob("*.jsonl")):
                    ingest(label, seed, map(json.loads, f.open()))
            elif "recipe" in z:
                label = "SLM/" + z["recipe"] + "/" + z["budget"]
                q = z["qualification"]
                for mode in ("direct", "trace"):
                    gate(
                        label,
                        seed,
                        q["passed_" + mode],
                        q[mode],
                        q["n"],
                        q["chance"],
                        32,
                        mode=mode,
                        query_copy=q["copy_query"],
                    )
                ingest(label, seed, z["rows"])
            elif "package" in z or "qualification" in z:
                label = "Hybrid/" + z["skill"] if "package" in z else z["gym"]
                q = z["qualification"]
                gate(
                    label,
                    seed,
                    q["passed"],
                    q["correct"],
                    q["n"],
                    q.get("chance", q.get("uniform_chance")),
                    q.get("threshold", "32 and >= constant + 7"),
                    constant=q.get("constant_correct"),
                )
                ingest(label, seed, z["rows"])
            elif "stages" in z:
                for s in z["stages"]:
                    g = s["gate"]
                    label = (z.get("gym") or "Aleph") + "/" + s["stage"]
                    models.append(
                        dict(
                            artifact=artifact["id"],
                            file=file.name,
                            field=label,
                            value={
                                k: v for k, v in s.items() if k not in ("rows", "gate")
                            },
                        )
                    )
                    if "counts" in g:
                        for domain, n in g["counts"].items():
                            gate(
                                label + "/" + domain,
                                seed,
                                domain in g["qualified"],
                                n,
                                g["n_per_domain"],
                                g["chance"],
                                g["threshold"],
                            )
                            ingest(
                                label + "/" + domain,
                                seed,
                                (r for r in s["rows"] if r["domain"] == domain),
                            )
                    else:
                        gate(
                            label,
                            seed,
                            g["passed"],
                            g["correct"],
                            g["n"],
                            g["uniform_chance"],
                            "32 and >= constant + 7",
                            constant=g["constant_correct"],
                            unique_predictions=len(set(g["predictions"])),
                        )
                        ingest(label, seed, s["rows"])
            elif "entries" in z:
                for e in z["entries"]:
                    label = (
                        d.name.split("-469")[0].removeprefix("historical-")
                        + "/"
                        + e["arm"]
                    )
                    gate(
                        label,
                        e["seed"],
                        e["correct"] >= e["threshold"],
                        e["correct"],
                        e["n"],
                        e.get("uniform_chance", e.get("chance")),
                        e["threshold"],
                        weight_sha256=e["sha256"],
                    )
                    if z["kind"] == "clock":
                        for metric in ("terminal", "prefix"):
                            ingest(
                                label + "/" + metric,
                                e["seed"],
                                (
                                    dict(
                                        r,
                                        correct=r["prediction"]
                                        == r[metric + "_target"],
                                    )
                                    for r in e["rows"]
                                ),
                            )
                    else:
                        ingest(label, e["seed"], e["rows"])
            elif file.name == "delay.json":
                for seed in z["diagnostics"]["engineering_seeds"]:
                    ingest(
                        "RP03/consumed-delay",
                        seed,
                        (r for r in z["rows"] if r["seed"] == seed),
                    )
    with (
        gzip.GzipFile(
            output / "paired-observations.csv.gz", mode="wb", mtime=0
        ) as compressed,
        io.TextIOWrapper(compressed, newline="") as f,
    ):
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "artifact_id",
                "checkpoint",
                "seed",
                "arm",
                "budget",
                "root_sha256",
                "cluster_sha256",
                "correct",
                "visits",
                "generated_tokens",
                "latency_ms",
                "peak_rss_kib",
                "core_matmul_flops",
            ]
        )
        w.writerows(raw)
    for fn, obj in [("artifacts", registry), ("checkpoint-metadata", models)]:
        (output / (fn + ".json")).write_text(json.dumps(obj, indent=1) + "\n")
    csv_file(output / "qualification.csv", gates)
    cells, contrasts, power = [], [], []
    preflight = runpy.run_path(str(power_script))["preflight"]
    planned = (
        36  # two primary contrasts across all eighteen initially eligible model cells
    )
    for key, values in sorted(points.items()):
        label, seed, arm, depth = key
        count = sum(v for _, v in values.values())
        names = dict(checkpoint=label, seed=seed, arm=arm, depth=depth)
        summary = {}
        for i, k in enumerate(
            (
                "visits",
                "generated_tokens",
                "latency_ms",
                "peak_rss_kib",
                "core_matmul_flops",
            )
        ):
            x = [a[i] for a in costs[key] if a[i] is not None]
            if x:
                summary["max_" + k if i == 3 else "median_" + k] = float(
                    max(x) if i == 3 else np.median(x)
                )
        independent = len({u for u, _ in values.values()})
        if independent == len(values):
            n = len(values)
            phat = count / n
            z = 1.959964
            center = (phat + z * z / (2 * n)) / (1 + z * z / n)
            radius = (
                z * sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / (1 + z * z / n)
            )
            summary.update(
                wilson95_low=max(0, center - radius),
                wilson95_high=min(1, center + radius),
            )
        cells.append(
            dict(**names, correct=count, n=len(values), clusters=independent, **summary)
        )
        if depth == 1:
            continue
        base = "baseline" if label.startswith("Aleph") else "dense"
        first = points.get((label, seed, arm, 1), {})
        if first.keys() != values.keys():
            continue
        d1, dd = (points.get((label, seed, base, i), {}) for i in (1, depth))
        for interaction in (False, True):
            if interaction and (
                arm == base or dd.keys() != values.keys() or d1.keys() != values.keys()
            ):
                continue
            clusters = defaultdict(list)
            repairs = regressions = 0
            for r, (c, y) in values.items():
                delta = y - first[r][1]
                repairs += delta > 0
                regressions += delta < 0
                if interaction:
                    delta -= dd[r][1] - d1[r][1]
                clusters[c].append(delta)
            samples = np.array([np.mean(x) for x in clusters.values()])
            rng = np.random.default_rng(int(digest((key, interaction))[:16], 16))
            boots = rng.choice(samples, size=(2000, len(samples))).mean(axis=1)
            lo, hi = np.quantile(boots, [0.025, 0.975])
            contrasts.append(
                dict(
                    **names,
                    estimand="interaction" if interaction else "recurrence",
                    effect=samples.mean(),
                    lo95=lo,
                    hi95=hi,
                    n=len(values),
                    independent_clusters=len(samples),
                    within_arm_repairs=repairs,
                    within_arm_regressions=regressions,
                )
            )
            if (
                interaction
                and depth == 3
                and arm == "bpd_keep"
                and (label.startswith("SLM/") or label.startswith("Sudoku/"))
            ):
                controls = [
                    a
                    for a in (
                        "random_keep",
                        "rand_keep",
                        "shuffled_keep",
                        "rotated_keep",
                        "svd_keep",
                    )
                    if (label, seed, a, 1) in points
                ]
                pilot = []
                for r in sorted(values):
                    null = [
                        str(
                            Fraction(
                                points[label, seed, a, 3][r][1]
                                - points[label, seed, a, 1][r][1]
                                - dd[r][1]
                                + d1[r][1],
                                2,
                            )
                        )
                        for a in controls
                    ]
                    pilot.append(
                        dict(
                            unit_id=r,
                            paired_effect=str(
                                Fraction(
                                    values[r][1] - first[r][1] - dd[r][1] + d1[r][1], 2
                                )
                            ),
                            sham_effects=null,
                        )
                    )
                spec = dict(
                    schema_version=1,
                    experiment_id=f"{label}/{seed}/R3",
                    independent_unit="development graph or puzzle",
                    alpha=".05",
                    scientific_min_effect=".05",
                    target_effect=".10",
                    measurement_resolution=str(Fraction(1, 2 * len(values))),
                    sham_quantile=".95",
                    sham_confidence=".95",
                    planned_comparisons=(
                        4
                        if label.startswith("Sudoku/")
                        else 40
                        if "gradient_" in label
                        else planned
                    ),
                    confirm_units_planned=len(values),
                    pilot=pilot,
                    pilot_from_development_only=True,
                    heldout_sealed=False,
                    units_independent=True,
                )
                power.append(
                    dict(
                        controls=controls,
                        normalization="one half of accuracy difference-in-differences",
                        result=preflight(spec),
                    )
                )
    csv_file(output / "cells.csv", cells)
    csv_file(output / "paired-effects.csv", contrasts)
    (output / "power.json").write_text(json.dumps(power, indent=1) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("results", "output", "power_script"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    analyze(args.results, args.output, args.power_script)

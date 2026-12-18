"""Descriptive, post-registration decompositions and trajectory summaries."""

import math
from pathlib import Path
from statistics import mean, median

import analyse as a


def describe(data):
    out = {}
    for arm in a.SCREEN:
        docs = [data[seed, arm] for seed in range(601, 613)]
        rows = [doc["rows"][6] for doc in docs]
        metrics = {}
        for i in (0, 1):
            items = [r["matrices"][i] for r in rows]
            metrics[str(i)] = {
                "median_rms_ratio": median(r["rms"] / r["adam"] for r in items),
                "cosine": mean(r["cos"] for r in items),
                "spectral_norm": mean(r["sv"][0] for r in items),
                "stable_rank": mean(
                    sum(s * s for s in r["sv"]) / r["sv"][0] ** 2 for r in items
                ),
            }
        grads = [r["alignment"] for r in rows if "alignment" in r]
        out[arm] = {
            "matrices": metrics,
            "aux_cosine": mean(grads) if grads else None,
            "cache": docs[0]["cache_bytes"],
            "shadow": docs[0]["shadow_bytes"],
            "state": docs[0]["optimizer_bytes"],
            "shadow_s": mean(x["shadow_moment_proposal_s"] for x in docs),
        }
    return out


def paths(data, arm, n):
    out = []
    for ix in range(13):
        rows = [data[s, arm]["rows"][ix] for s in range(601, 601 + n)]
        row = {
            "step": rows[0]["step"],
            "arm": arm,
            "seconds": mean(r["seconds"] for r in rows),
            "native": mean(a.score(r) for r in rows),
            "n": n,
        }
        if "states" in rows[0]:
            for key in ("variance", "rank", "entropy", "grad_rms", "drift", "cos"):
                xs = [r["states"][-1][key] for r in rows]
                row[key] = mean(xs)
            row["grad_ratio"] = median(
                r["states"][0]["grad_rms"] / max(1e-20, r["states"][-1]["grad_rms"])
                for r in rows
            )
            row["jacobian_max"] = median(
                r["states"][-1]["jacobian_sv"][0] for r in rows
            )
        out.append(row)
    return out


def compute(data):
    contrasts = {}
    for arm, base in [
        ("C1", "B1"),
        ("C1", "A1"),
        ("D1", "C1"),
        ("E1", "C1"),
        ("P1", "E1"),
        ("Csplit", "C2"),
        ("C2", "A2"),
        ("A2", "A1"),
        ("C2", "C1"),
    ]:
        records = a.pair_rows(data, [arm, base], range(601, 613), 150, base)
        contrasts[arm + "-" + base] = a.summarize(records)[arm]
    interaction = contrasts["C2-C1"]["gain"] - contrasts["A2-A1"]["gain"]
    return {
        "matrix_at_150": describe(data),
        "contrasts": contrasts,
        "interaction": interaction,
        "curves": {k: paths(data, k, 60 if k in a.PRIMARY else 12) for k in a.SCREEN},
    }


def matching(matches):
    if not matches:
        return {"n": 0}
    return {
        "n": len(matches),
        "gap": mean(r["cal_gap"] for r in matches),
        "interaction": mean(r["interaction"] for r in matches),
        "sham": mean(r["sham"] for r in matches),
        "max_sham": max(abs(r["sham"]) for r in matches),
        "coverage": 1 - math.pow(0.95, len(matches)),
        **{
            arm: {k: mean(r[arm][k] for r in matches) for k in matches[0][arm]}
            for arm in ("arm", "base")
        },
    }


if __name__ == "__main__":
    folder = Path("evidence")
    obj = compute(a.read(folder / "mixer.jsonl.gz"))
    a.write(folder / "diagnostics.json", obj)

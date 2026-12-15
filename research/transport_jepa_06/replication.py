"""Aggregate the independent development replication and transfer tiers."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

from analyse import (
    bundle,
    choose,
    export_csv,
    match,
    pair_rows,
    rate,
    read,
    summarize,
    write,
)


def check(data, arms, seeds, width, steps):
    assert set(data) == {(s, a) for a in arms for s in seeds}
    counts = set()
    for doc in data.values():
        if width:
            assert doc["tokens"] == steps * 24 * 6 * 3 and doc["width"] == width
            counts.add(doc["params"])
        for r in doc["rows"]:
            assert math.isfinite(r.get("loss", 0.0))
            for item in r["matrices"]:
                assert len(item["sv"]) == min(item["shape"])
                assert math.isclose(
                    sum(v * v for v in item["sv"]) / math.prod(item["shape"]),
                    item["rms"] ** 2,
                    rel_tol=0.0001,
                    abs_tol=1e-17,
                )
    if width:
        assert len(counts) == 1


def transfer(data, chosen, group):
    width = group["width"]
    seeds = group["seeds"]
    # Early wrap-up cut. Only the first eight complete 288 blocks were available.
    if width == 288 and len(data) == 48:
        assert seeds[:8] == list(range(721, 729))
        seeds = seeds[:8]
    arms = ["A1", "B1", "C1", chosen]
    if width in (96, 288):
        arms.extend(["Cpre", "C2"])
    check(data, arms, seeds, width, group["steps"])
    records = pair_rows(data, arms, seeds, group["steps"] // 2)
    summary = summarize(records)
    for arm in arms:
        docs = [data[s, arm] for s in seeds]
        x = summary[arm]
        x["params"] = docs[0]["params"]
        x["tokens"] = docs[0]["tokens"]
        x["tokens_s"] = x["tokens"] / x["seconds"]
        x["rss_max"] = max(r["rss"] for doc in docs for r in doc["rows"])
        x["optimizer_bytes"] = docs[0]["optimizer_bytes"]
        for panel in ("dev", "depth", "size", "reverse"):
            panels = [d["rows"][-1][panel] for d in docs]
            x[panel] = {
                k: mean(rate(p["native"][k]) for p in panels)
                for k in panels[0]["native"]
            }
            x[panel + "_macro"] = mean(x[panel].values())
            x[panel + "_tokens"] = [
                mean(col) for col in zip(*(p["tokens"] for p in panels), strict=True)
            ]
    return {"arms": summary, "matches": match(data, seeds, chosen)}, records


def replication(data, chosen):
    arms = list(dict.fromkeys(["C1", "C2", chosen]))
    seeds = range(801, 817)
    check(data, arms, seeds, 0, 300)
    rows = pair_rows(data, arms, seeds, 150)
    out = summarize(rows)
    choose(out, [chosen])
    return out, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "source",
        type=Path,
        help="Directory with per-tier output folders or archived .jsonl.gz files",
    )
    parser.add_argument("folder", type=Path)
    parser.add_argument("tiers", nargs="+")
    parser.add_argument("--selection", type=Path, default=Path("evidence/summary.json"))
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    selected = json.loads(args.selection.read_text())["selected"]
    for key in args.tiers:
        name = key + ".jsonl.gz"
        data = read(
            args.source / key if (args.source / key).is_dir() else args.source / name
        )
        if key == "replicate":
            out, rows = replication(data, selected)
        else:
            group = next(
                x
                for x in json.loads(Path("transfer.json").read_text())
                if x["width"] == int(key)
            )
            out, rows = transfer(data, selected, group)
        write(args.folder / (key + ".json"), out)
        export_csv(args.folder / (key + ".csv"), rows)
        bundle(data, args.folder / name)
        print(key, len(data), "fits verified")


if __name__ == "__main__":
    main()

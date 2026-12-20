"""Exploratory projection for an MCP caller who already has the theorem statement."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import torch

from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.lean_router.split import read

from .assess import document, metric, scope
from .data import dump, mentions, read_lines
from .model import MODES, Experts


def projected(row, order):
    """Only for the request to supply *additional names*. Visible names can still prove a goal."""
    allowed = {c["name"] for c in row["candidates"]}
    if len(set(order)) != len(order) or not set(order) <= allowed:
        raise ValueError("Invalid ranking")
    present = set(mentions(row, row["header"]))
    residual = allowed - present
    return [n for n in order if n in residual]


def generate(folder):
    from .service import OPTIONS, choose, requested

    torch.set_num_threads(2)
    model = Experts(folder / "weights")
    rows = read_lines(folder / "queries.jsonl")
    if sha(folder / "queries.jsonl") != read(folder / "freeze.json")["files"]["queries.jsonl"]:
        raise ValueError("Changed queries")
    out = []
    for q, r in zip(rows, read_lines(folder / "orders.jsonl"), strict=True):
        full = model.orders(q)
        if q["key"] != r["key"] or {m: v[:3] for m, v in full.items()} != r["orders"]:
            raise ValueError("Changed ranking")
        methods = {}
        for m in OPTIONS:
            selected = requested(q, full, m, True)
            pack = choose(q, selected)
            methods[m] = {
                "names": [c["name"] for c in pack["packet"]],
                "typed": [c["name"] for c in pack["packet"] if "signature" in c],
                "bytes": pack["evidence_bytes"],
            }
        out.append({"key": q["key"], "methods": methods})
    return out


def compare(folder, out):
    qs = read_lines(folder / "queries.jsonl")
    refs = read_lines(folder / "labels.jsonl")
    rows = []
    for q, y, r in zip(qs, refs, out, strict=True):
        if q["key"] != y["key"] or q["key"] != r["key"]:
            raise ValueError("Wrong scope")
        labels = scope(q, y["labels"]).get("novel")
        if not labels:
            continue
        scores = {}
        for m, data in r["methods"].items():
            scores[m] = {
                **metric(labels, data["names"]),
                "typed": metric(labels, data["typed"])["any3"],
                "bytes": data["bytes"],
            }
        rows.append({"key": q["key"], "module": q["module"], "scores": scores})
    stats = {}
    for m in rows[0]["scores"]:
        groups = defaultdict(list)
        for r in rows:
            groups[r["module"]].append(r["scores"][m]["first"])
        stats[m] = {
            "top1": sum(r["scores"][m]["first"] for r in rows),
            "top3": sum(r["scores"][m]["any3"] for r in rows),
            "macro_top1": mean(mean(g) for g in groups.values()),
            "typed": sum(r["scores"][m]["typed"] for r in rows),
            "mean_bytes": mean(r["scores"][m]["bytes"] for r in rows),
            "mean_recall": mean(r["scores"][m]["recall"] for r in rows),
        }
    return {"cases": len(rows), "stats": stats}, rows


def run(folder, check=False):
    out = generate(folder)
    baseline = [{"key": r["key"], "methods": {k: r["methods"][k] for k in MODES}} for r in out]
    if (folder / "additional.jsonl").is_file() and read_lines(folder / "additional.jsonl") != baseline:
        raise ValueError("Original policies changed")
    if check:
        if read_lines(folder / "hybrid.jsonl") != out:
            raise ValueError("Changed incremental context")
    else:
        with (folder / "hybrid.jsonl").open("x", encoding="utf8", newline="\n") as stream:
            for row in out:
                dump(stream, row)
    report, _ = compare(folder, out)
    document(folder / "hybrid.json", report, check)
    for m, r in report["stats"].items():
        print(m, r["top1"], r["top3"], round(r["mean_recall"], 3), round(r["mean_bytes"], 1))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("folder", type=Path)
    a.add_argument("--check", action="store_true")
    run(**vars(a.parse_args()))

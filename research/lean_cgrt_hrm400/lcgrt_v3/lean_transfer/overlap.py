"""Audit header repeats in addition to the module split. This is not semantic equivalence."""

import argparse
from pathlib import Path

from lcgrt_v3.lean_guidance.split import digest
from lcgrt_v3.lean_router.split import read

from .assess import document, retrieval
from .data import read_lines
from .model import MODES


def body(row):
    text = row["header"] if "header" in row else "\n".join(row["prefix"].splitlines()[row["line"] - 1 :])
    return " ".join(text.split(row["name"], 1)[-1].split())


def run(root, folder, check=False):
    prior = [
        *read(root / "route/dev.json"),
        *read(root / "route/train.json"),
        *read_lines(folder / "fit.jsonl"),
        *read(root / "branch24/training.json"),
    ]
    bodies = {body(r) for r in prior}
    names = {r["name"].split(".")[-1] for r in prior}
    report = {}
    blocked = set()
    for tag, rows in (
        ("proof", read(folder / "panel.json")),
        ("retrieval", read_lines(folder / "queries.jsonl")),
        ("coverage", read(folder / "coverage/dev.json")),
    ):
        exact = {r["key"]: digest(body(r)) for r in rows if body(r) in bodies}
        same = [r["key"] for r in rows if r["name"].split(".")[-1] in names]
        report[tag] = {
            "n": len(rows),
            "exact": exact,
            "same_short_name": same,
            "within_repeats": len(rows) - len({body(r) for r in rows}),
        }
        if tag == "retrieval":
            blocked.update(same)
            blocked.update(exact)
    _, panels = retrieval(folder)
    clean = [r for r in panels["novel"] if r["key"] not in blocked]
    report["stricter"] = {
        "cases": len(clean),
        "top1": {m: sum(r["scores"][m]["first"] for r in clean) for m in MODES},
    }
    document(folder / "overlap.json", report, check)
    print(report["stricter"])


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("folder", type=Path)
    a.add_argument("--check", action="store_true")
    run(**vars(a.parse_args()))

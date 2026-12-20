"""Reveal syntactic labels after freezing all choices. Keep kernel outcomes separate."""

import argparse
from pathlib import Path

from lcgrt_v3.lean_guidance.split import save
from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.lean_router.split import read
from lcgrt_v3.lean_transfer.data import dump, read_lines

from .corpus import applications, statements, target_args
from .data import eligible
from .plan import FILES


def check_lock(folder):
    expected = {f: sha(folder / f) for f in FILES}
    if read(folder / "freeze.json") != {"files": expected}:
        raise ValueError("Changed result inputs")
    metadata = read(folder / "data.json")
    if any(sha(folder / key) != value for key, value in metadata["files"].items()):
        raise ValueError("Different source data")


def readout(root, folder):
    check_lock(folder)
    metadata = read(folder / "data.json")
    source = root / "resolution-dev.json"
    split = root / "transfer/split.json"
    if sha(source) != metadata["source"] or sha(split) != metadata["meta"]:
        raise ValueError("Changed development source")
    rows = read_lines(folder / "queries.jsonl")
    files = read(source)
    actual = (x for x in statements(files, read(split)["new"], False) if eligible(x[1]))
    with (folder / "labels.jsonl").open("x", encoding="utf8", newline="\n") as stream:
        for rec, (p, row, body) in zip(rows, actual, strict=True):
            if row != rec["row"]:
                raise ValueError("Changed statement")
            pairs = {c["name"]: args for c, args in applications(row, body)}
            dump(stream, {"key": p.key, "labels": pairs})
    report = evaluate(folder)
    save(folder / "arguments.json", report)
    for name, sub in report["summary"].items():
        print(
            name,
            sub["calls"],
            sub["modules"],
            sub["retrieved"],
            {k: v for k, v in sub["correct"].items() if "_" not in k or k == "two_state"},
        )


def predictions(folder):
    raw = read_lines(folder / "decisions.jsonl")
    by_key = {r["key"]: r["predictions"] for r in raw}
    if len(by_key) != len(raw):
        raise ValueError("Duplicated prediction")
    return by_key


def evaluate(folder):
    check_lock(folder)
    records = read_lines(folder / "queries.jsonl")
    choices = predictions(folder)
    if [x["row"]["key"] for x in records] != list(choices):
        raise ValueError("Incorrect prediction order")
    cases = []
    for rec, lab in zip(records, read_lines(folder / "labels.jsonl"), strict=True):
        row = rec["row"]
        k = row["key"]
        if lab["key"] != k:
            raise ValueError("Changed label order")
        packet = {c["name"] for c in rec["packet"]["packet"] if c.get("signature")}
        for name, actual in lab["labels"].items():
            if not actual or not set(actual) <= dict(target_args(row)).keys():
                raise ValueError("Unknown argument label")
            scores = {mode: int(pred == actual) for mode, pred in choices[k][name].items()}
            cases.append(
                {
                    "key": k + "/" + name,
                    "module": row["module"],
                    "term": rec["term"],
                    "duplicate": rec["duplicate"],
                    "multi": len(target_args(row)) > 1,
                    "arity": len(actual),
                    "retrieved": name in packet,
                    "scores": scores,
                }
            )
    subsets = {
        "all": cases,
        "choice": [x for x in cases if x["multi"] and not x["duplicate"]],
        "received": [x for x in cases if x["multi"] and not x["duplicate"] and x["retrieved"]],
        "term": [x for x in cases if x["term"] and not x["duplicate"]],
        "multiple_slots": [x for x in cases if x["arity"] > 1 and not x["duplicate"]],
    }
    summary = {}
    for tag, sub in subsets.items():
        summary[tag] = {
            "calls": len(sub),
            "modules": len({x["module"] for x in sub}),
            "statements": len({x["key"].split("/")[0] for x in sub}),
            "retrieved": sum(x["retrieved"] for x in sub),
            "correct": {k: sum(x["scores"][k] for x in sub) for k in cases[0]["scores"]},
        }
    return {"summary": summary, "cases": cases}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("folder", type=Path)
    readout(**vars(ap.parse_args()))

"""Freeze all argument choices and finite proof budgets before label readout."""

import argparse
from pathlib import Path

import torch

from lcgrt_v3.lean_compose.rules import Plan
from lcgrt_v3.lean_guidance.split import problems, save
from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.lean_router.split import read
from lcgrt_v3.lean_transfer.data import dump, query, read_lines
from lcgrt_v3.lean_transfer.plan import bundle
from lcgrt_v3.lean_transfer.specialize import propose
from lcgrt_v3.leandojo_gym.bridge import AntiCheatFilter

from .corpus import target_args
from .data import eligible, inputs
from .pointer import MODES, Ensemble

FILES = (
    "fit.jsonl",
    "queries.jsonl",
    "panel.json",
    "data.json",
    "weights/manifest.json",
    "decisions.jsonl",
    "schedules.json",
    "jobs.jsonl",
)


def score_all(model, records):
    tasks = [inputs(rec["row"], c) for rec in records for c in eligible(rec["row"])]
    choices = {}
    for start in range(0, len(tasks), 128):
        part = tasks[start : start + 128]
        for t, pred in zip(part, model.predict(part), strict=True):
            choices.setdefault(t["key"], {})[t["lemma"]["name"]] = pred
    return choices


def combine(*groups):
    unique = {}
    for group in groups:
        for p in group:
            if len(p.proof) != 1 or len(p.proof[0]) > 500 or AntiCheatFilter.violation(p.proof[0]):
                continue
            unique.setdefault(p.proof, p)
    return list(unique.values())[:3]


def strategies(p, rec, decisions):
    row = rec["row"]
    if row != query(p) or rec["packet"]["key"] != p.key:
        raise ValueError("Mismatched theorem or packet")
    names = []
    signatures = {c["name"]: c["signature"] for c in row["candidates"]}
    packet = rec["packet"]["packet"]
    for item in packet:
        name = item["name"]
        if (
            name in names
            or name not in signatures
            or item["source"] != "local"
            or item.get("signature", signatures[name]) != signatures[name]
        ):
            raise ValueError("Mismatched evidence")
        if name in decisions and item.get("signature"):
            names.append(name)
    basic = [Plan("basic", (s,)) for s in ("rfl", "assumption", "simp_all")]
    apply = [Plan("apply", (f"apply {n} <;> assumption",), (n,)) for n in names]
    elim = [Plan("elim", ("solve_by_elim [" + ", ".join(names) + "]",), tuple(names))] if names else []
    schedules = {
        "basic": basic,
        "apply": combine(apply, basic),
        "classical": combine(elim, apply, basic),
        "strict": combine(propose(p, packet), apply, basic),
    }
    for mode in ("greedy", *MODES):
        primary = []
        extras = []
        for name in names:
            args = decisions[name][mode]

            def insert(group, seq, name=name):
                if not seq or not set(seq) <= dict(target_args(row)).keys():
                    raise ValueError("Unbound argument")
                group.append(Plan("supply", ("simpa using " + name + " " + " ".join(seq),), (name,)))

            insert(primary, args)
            more = [n for n, _ in target_args(row) if n not in args]
            if 1 <= len(more) <= 2:
                insert(extras, args + more)
        schedules[mode] = combine(primary[:1], extras[:1], primary[1:], apply, basic)
        schedules[mode + "_mix"] = combine(primary[:1], elim, basic)
    return schedules


def jobs(folder, records, choices):
    pending = {p.key: p for p in problems(folder / "panel.json").values()}
    by_key = {r["row"]["key"]: r for r in records}
    for k, p in pending.items():
        runs = strategies(p, by_key[k], choices[k])
        yield p, runs, bundle(p, runs)


def freeze(folder):
    torch.set_num_threads(2)
    meta = read(folder / "data.json")
    if any(sha(folder / f) != v for f, v in meta["files"].items()):
        raise ValueError("Unexpected data")
    records = read_lines(folder / "queries.jsonl")
    if {x["row"]["module"] for x in records} & {t["module"] for t in read_lines(folder / "fit.jsonl")}:
        raise ValueError("Module overlap")
    decisions = score_all(Ensemble(folder), records)
    print("predictions", len(decisions), sum(map(len, decisions.values())), flush=True)
    with (folder / "decisions.jsonl").open("x", encoding="utf8", newline="\n") as stream:
        for k, v in decisions.items():
            dump(stream, {"key": k, "predictions": v})
    schedules = []
    with (folder / "jobs.jsonl").open("x", encoding="utf8", newline="\n") as stream:
        for p, runs, (job, schedule, plans) in jobs(folder, records, decisions):
            dump(stream, job)
            schedules.append(schedule)
            print(p.name, len(plans), flush=True)
    save(folder / "schedules.json", schedules)
    save(folder / "freeze.json", {"files": {f: sha(folder / f) for f in FILES}})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    freeze(ap.parse_args().folder)

"""Freeze the proof trial, its dependency hashes and all reference-independent ranking decisions."""

import argparse
import asyncio
from pathlib import Path
from time import perf_counter

import torch

from lcgrt_v3.lean_guidance.split import problems, save
from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.lean_router.split import read
from lcgrt_v3.lean_transfer.data import dump, read_lines
from lcgrt_v3.lean_transfer.model import Experts
from lcgrt_v3.lean_transfer.plan import bundle

from .policy import MODES, merge, parent_query, strategy
from .service import client, fetch, models

FILES = (
    "split.json",
    "fit.jsonl",
    "queries.jsonl",
    "corpus.json",
    "panel.json",
    "weights/manifest.json",
    "packets.jsonl",
    "schedules.json",
    "jobs.jsonl",
)


def frozen(folder):
    return {
        "files": {k: sha(folder / k) for k in FILES},
        "local": sha(folder.parent / "transfer/weights/manifest.json"),
    }


def check(folder):
    if read(folder / "proof-freeze.json") != frozen(folder) or read(folder / "freeze.json") != {
        **frozen(folder),
        "orders": sha(folder / "orders.jsonl"),
    }:
        raise ValueError("Changed inputs or schedules")


def run(p, rec):
    if rec["key"] != p.key or rec["mode"] != "all" or set(rec["evidence"]) != set(MODES):
        raise ValueError("Invalid paired evidence")
    portfolio = {m: strategy(p, rec["evidence"][m]) for m in MODES}
    return portfolio, bundle(p, portfolio)


def validate_data(folder):
    meta = read(folder / "corpus.json")
    for f in FILES[:5]:
        if f != "corpus.json" and meta[f.split(".")[0]]["sha256"] != sha(folder / f):
            raise ValueError("Unrecognized data file")
    split = read(folder / "split.json")
    panel = problems(folder / "panel.json")
    expected = {p.key: parent_query(p) for p in panel.values()}
    if (
        set(split["fit"]) & set(split["new"])
        or set(split["skipped_panels"]) & set(split["new"])
        or len({p.module for p in panel.values()}) != len(panel)
    ):
        raise ValueError("Duplicate or overlapping panel")
    if any(set(v) & set(split["parents"]) for v in split["parents"].values()):
        raise ValueError("A target was included in another context")
    for r in read_lines(folder / "queries.jsonl"):
        if r["module"] not in split["new"] or "labels" in r:
            raise ValueError("Invalid evaluation query")
        if r["key"] in expected and r != expected.pop(r["key"]):
            raise ValueError("Incorrect parent pool")
    if expected:
        raise ValueError("Missing panel entry")
    return panel


async def prepare(folder):
    workers = models(folder)
    cases = validate_data(folder)
    schedules = []
    with (
        (folder / "packets.jsonl").open("x", encoding="utf8", newline="\n") as receipts,
        (folder / "jobs.jsonl").open("x", encoding="utf8", newline="\n") as out,
    ):
        async with client(folder) as session:
            for p in cases.values():
                t = perf_counter()
                rec = await fetch(session, p, workers, "all")
                dump(receipts, {**rec, "seconds": perf_counter() - t})
                _, (job, sched, plans) = run(p, rec)
                dump(out, job)
                schedules.append(sched)
                print(p.key, len(plans), len(job["context"]), flush=True)
    save(folder / "schedules.json", schedules)
    save(folder / "proof-freeze.json", frozen(folder))


def rank_all(folder, verify=False):
    if read(folder / "proof-freeze.json") != frozen(folder):
        raise ValueError("Freeze proof inputs first")
    model = Experts(folder / "weights")
    orders = []
    for r in read_lines(folder / "queries.jsonl"):
        ranks = model.orders(r)
        ranks["mesh"] = merge(ranks)
        orders.append({"key": r["key"], "orders": ranks})
    if verify:
        if read_lines(folder / "orders.jsonl") != orders:
            raise ValueError("Wrong ranking replay")
        check(folder)
    else:
        with (folder / "orders.jsonl").open("x", encoding="utf8", newline="\n") as out:
            for item in orders:
                dump(out, item)
        save(folder / "freeze.json", {**frozen(folder), "orders": sha(folder / "orders.jsonl")})
    print("ranked", len(orders))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("folder", type=Path)
    a.add_argument("--rank", action="store_true")
    a.add_argument("--verify", action="store_true")
    args = a.parse_args()
    torch.set_num_threads(2)
    if args.rank or args.verify:
        rank_all(args.folder, args.verify)
    else:
        asyncio.run(prepare(args.folder))

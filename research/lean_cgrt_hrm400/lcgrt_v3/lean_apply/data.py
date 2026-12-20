"""Build separate fit and evaluation inputs. Keep evaluation application labels out of search."""

import argparse
import re
from dataclasses import asdict
from pathlib import Path

from lcgrt_v3.lean_guidance.split import digest, problems, save
from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.lean_router.split import read
from lcgrt_v3.lean_transfer.data import dump, read_lines
from lcgrt_v3.lean_transfer.model import Experts
from lcgrt_v3.lean_transfer.panel import partition
from lcgrt_v3.lean_transfer.service import answer
from lcgrt_v3.lean_transfer.specialize import binders

from .corpus import MAX_ARGS, TOKEN, applications, statements, target_args


def inputs(row, c):
    return {
        "key": row["key"],
        "module": row["module"],
        "header": row["header"],
        "name": row["name"],
        "lemma": c,
    }


def eligible(row):
    return [
        c
        for c in row["candidates"]
        if c["kind"] in ("lemma", "theorem") and 1 <= len(binders(c["signature"])) <= MAX_ARGS
    ]


def rank(row, packet):
    """Prefer short inputs with similar result tokens and some plausibly fillable slots."""
    available = target_args(row)
    head = set(TOKEN.findall(row["header"].partition(row["name"])[2]))
    quality = []
    for c in eligible(row):
        if not any(x["name"] == c["name"] for x in packet):
            continue
        args = binders(c["signature"])
        if len(args) > len(available) + 1:
            continue
        names = set(TOKEN.findall(c["signature"]))
        types = {t for _, t in available}
        quality.append(
            len(names & head) / max(1, len(names | head))
            + 0.25 * sum(t in types for _, t in args) / len(args)
        )
    return max(quality, default=0.0)


def prepare(root, out):
    folder = root / "transfer"
    meta = read(folder / "split.json")
    source = root / "resolution-dev.json"
    if sha(source) != meta["source"]:
        raise ValueError("Expected the registered development source")
    files = read(source)
    graph, _, train, new, _ = partition(root, files)
    if sorted(train) != meta["fit"] or sorted(new) != meta["new"] or train & new:
        raise ValueError("Bad partition")
    out.mkdir(parents=True, exist_ok=False)
    seen = set()
    with (out / "fit.jsonl").open("x", encoding="utf8", newline="\n") as stream:
        for p, row, body in statements(files, train, True):
            seen.add(" ".join(p.header.split()))
            for c, args in applications(row, body):
                dump(stream, {**inputs(row, c), "actual": args})
    print("training applications", len(read_lines(out / "fit.jsonl")), flush=True)
    model = Experts(folder / "weights")
    manifest = sha(folder / "weights/manifest.json")
    pool = []
    old = {p.header for p in problems(folder / "panel.json").values()}
    with (out / "queries.jsonl").open("x", encoding="utf8", newline="\n") as stream:
        for p, row, body in statements(files, new, False, graph):
            if not eligible(row):
                continue
            reply = answer(model, row, "hybrid", manifest, additional_only=True)
            term = not re.match(r"by\b", body)
            duplicate = " ".join(p.header.split()) in seen
            score = rank(row, reply["packet"])
            dump(
                stream,
                {
                    "row": row,
                    "packet": reply,
                    "term": term,
                    "duplicate": duplicate,
                    "length": len(p.prefix),
                    "score": score,
                },
            )
            if term and not duplicate and p.header not in old and len(p.prefix) <= 90000 and score > 0:
                pool.append((-score, digest("term-panel/" + p.key), p))
    panel = {}
    for _, _, p in sorted(pool):
        panel.setdefault(p.module, p)
    selected = list(panel.values())[:12]
    save(out / "panel.json", [asdict(p) for p in selected])
    if list(problems(out / "panel.json").values()) != selected:
        raise ValueError("Panel roundtrip failed")
    save(
        out / "data.json",
        {
            "candidates": len(pool),
            "modules": len(panel),
            "keys": [p.key for p in selected],
            "source": sha(source),
            "meta": sha(folder / "split.json"),
            "premises": manifest,
            "files": {f: sha(out / f) for f in ("fit.jsonl", "queries.jsonl", "panel.json")},
        },
    )
    print(
        "queries",
        len(read_lines(out / "queries.jsonl")),
        "pool",
        len(pool),
        len(panel),
        "selected",
        len(selected),
        "contexts",
        sum(len(p.prefix) for p in selected),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    prepare(**vars(parser.parse_args()))

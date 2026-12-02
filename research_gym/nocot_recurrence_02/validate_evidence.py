"""Check the committed snapshot against the registered joins and scientific gates."""

import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent
EVIDENCE = BASE / "evidence"


def read(name):
    return json.loads((EVIDENCE / name).read_text())


def main():
    artifacts = {r["id"]: r for r in read("artifacts.json")}
    runs = {r["id"]: r for r in read("runs.json")}
    for r in artifacts.values():
        assert r["digest"].startswith("sha256:") and len(r["digest"]) == 71
        assert r["run"] in runs and str(r["id"]) in r["url"]
    cells = defaultdict(lambda: [0, 0, set()])
    with gzip.open(EVIDENCE / "paired-observations.csv.gz", "rt") as stream:
        for row in csv.DictReader(stream):
            assert row["artifact_id"] in artifacts
            key = tuple(row[k] for k in ("checkpoint", "seed", "arm", "budget"))
            c = cells[key]
            c[0] += int(row["correct"])
            c[1] += 1
            c[2].add(row["cluster_sha256"])
    with (EVIDENCE / "cells.csv").open() as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[k] for k in ("checkpoint", "seed", "arm", "depth"))
            c = cells.pop(key)
            assert (c[0], c[1], len(c[2])) == tuple(
                int(row[k]) for k in ("correct", "n", "clusters")
            )
    assert not cells
    language = read("language-development.json")
    votes = Counter(r["lbf21_wire"] for d in language for r in d["draws"])
    assert votes == {"blind": 8, "missing": 2}
    assert all(d["ncri"] is None and d["ncki"] is None for d in language)
    assert all(
        r["result"]["decision"] == "REDESIGN_OR_PILOT_ONLY" for r in read("power.json")
    )
    corpus = gzip.decompress((EVIDENCE / "procedural-train.jsonl.gz").read_bytes())
    assert (
        hashlib.sha256(corpus).hexdigest()
        == "5413eb0d79b8ec43208854b1c30e5cb4f7d2085df54faf0d83df406e60979d95"
    )
    assert len(corpus.splitlines()) == 4096
    reports = read("finite-sample.json")
    assert len(reports) == 4 and all(not r["sealed_readout"] for r in reports)
    transfer = read("procedural-transfer.json")
    assert [r["correct_a"] for r in transfer] == [256, 256] and {
        r["correct_b"] for r in transfer
    } == {26, 30}
    gates = list(csv.DictReader((EVIDENCE / "qualification.csv").open()))
    assert (
        len(
            [
                r
                for r in gates
                if r["checkpoint"] == "SLM/gradient_bpd/compute"
                and r["mode"] == "direct"
            ]
        )
        == 4
    )
    for fam in ("BPD", "DataGoblin", "HybridTRMLDT", "LoopedTransformers"):
        folder = BASE / "inventory"
        meta = json.load(gzip.open(folder / f"{fam}.json.gz", "rt"))
        with gzip.open(folder / f"{fam}.actions.jsonl.gz", "rt") as stream:
            assert sum(1 for _ in stream) == meta["actions_listed"]
    print(
        f"Validated {len(artifacts)} verified ZIP registry entries and {len(gates)} qualification records."
    )


if __name__ == "__main__":
    main()

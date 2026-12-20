"""Build supervised retrieval examples only from the earlier import library."""

import random
import sys
from pathlib import Path

import torch

from .host import line, rows, save
from .index import DIM, Index, export


def make(root):
    export(root)
    ix = Index(root)
    training = list(rows(root / "teachers.jsonl"))
    random.Random(23911).shuffle(training)
    records = []
    # One query per theorem. Always exclude the query declaration from the pool.
    x = torch.zeros(2048, 26, DIM)
    y = torch.zeros(2048, 26)
    valid = torch.zeros(2048, 26, dtype=torch.bool)
    seen = set()
    scanned = 0
    for n, head, uses in training:
        if n not in ix.items or n in seen:
            continue
        scanned += 1
        seen.add(n)
        opts = ix.candidates(ix.raw[n], exclude=n)
        mask = [(k, name) for _, (k, name), _ in opts]
        hits = [int(lemma in uses) for _, lemma in mask]
        if not any(hits) or len(opts) < 2:
            continue
        i = len(records)
        size = len(opts)
        x[i, :size] = torch.tensor([r[2] for r in opts])
        valid[i, :size] = True
        y[i, :size] = torch.tensor(
            [2 if k == "apply" and a == head else h for (k, a), h in zip(mask, hits, strict=True)]
        )
        records.append([n, mask, hits])
        if len(records) % 256 == 0:
            print("Train", len(records), "scanned", scanned, flush=True)
        if len(records) == 2048:
            break
    if len(records) != 2048:
        raise ValueError("Training pool exhausted")
    save(root / "labels.jsonl", "".join(line(r) + "\n" for r in records))
    print(len(ix.items), len({ix.items[n].module for n, _, _ in records}), scanned)
    return x, y, valid


if __name__ == "__main__":
    root = Path(sys.argv[1])
    with (root / "examples.pt").open("xb") as f:
        torch.save(make(root), f)

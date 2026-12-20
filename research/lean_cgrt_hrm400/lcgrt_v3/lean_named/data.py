"""Disjoint training and descriptive readout blocks. Only positives for retrieval."""

import sys
from pathlib import Path

from lcgrt_v3.lean_frame.problems import problem
from lcgrt_v3.lean_order.emit import TAIL, dump, save

from .emit import IMPORT, render
from .solve import curate, solve


def sample(train):
    n0, count, start = (2, 384, 115000) if train else (4, 64, 181000)
    for n in (n0, n0 + 1):
        kept = 0
        for j in range(10000):
            seed = start + (n - n0) * 10000 + j
            t = problem(seed, n, n + 1, bool(j % 2))
            if solve(t).proved:
                yield seed, t
                kept += 1
                if kept == count:
                    break
        if kept != count:
            raise ValueError("Exhausted block")


def require(condition):
    if not condition:
        raise ValueError("Replay failed")


def verify(root, stem, names):
    lines = (root / (stem + ".txt")).read_text().splitlines()
    for name, line in zip(names, lines, strict=True):
        require(
            line
            in {
                f"'Race.Batch.{name}' depends on axioms: [{deps}]"
                for deps in ("propext", "propext, Classical.choice, Quot.sound", "propext, Quot.sound")
            }
            | {f"'Race.Batch.{name}' does not depend on any axioms"}
        )


def teach(root, check=False):
    root.mkdir(exist_ok=True, parents=True)
    rows, proofs, names = [], [], []
    for seed, t in sample(True):
        ids, r, _ = curate(t)
        name = f"teacher{seed}"
        rows.append({"seed": seed, "task": t, "support": ids})
        names.append(name)
        proofs.append(render(r, name))
    save(root / "train.jsonl", dump(rows))
    save(root / "NamedTeachers.lean", IMPORT + "".join(proofs) + TAIL)
    if check:
        verify(root, "NamedTeachers", names)
    return rows


if __name__ == "__main__":
    print(len(teach(Path(sys.argv[1]))))

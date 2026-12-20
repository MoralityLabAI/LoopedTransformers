"""Ground every retained training task in a Lean certificate."""

import json
import sys
from pathlib import Path

from lcgrt_v3.lean_order.emit import TAIL, dump, save
from lcgrt_v3.lean_order.fit import Models

from .engine import IMPORT, script, teach
from .problems import dataset


def record(root, weights):
    root.mkdir(exist_ok=True, parents=True)
    models = Models(weights)
    rows = []
    proofs = []
    for seed, t in dataset(True):
        cert, examples, xy = teach(t, models, t.n + 4)
        i = None
        if cert is not None:
            i = len(proofs)
            proofs.append(script(t, cert, i))
        elif examples:
            raise ValueError("Unreachable training state")
        rows.append(
            {"seed": seed, "task": t, "certificate": i, "answer": cert, "choices": examples, "terminal": xy}
        )
    save(root / "practice.jsonl", dump(rows))
    save(root / "Practice.lean", IMPORT + "\n".join(proofs) + TAIL)
    print(len(proofs), "certificates", sum(len(r["choices"]) for r in rows), "training decisions")


def read(root, name):
    return [json.loads(s) for s in (root / name).read_text().splitlines()]


def require(ok):
    if not ok:
        raise ValueError("Incomplete or inconsistent replay")


def check(root, stem, answers):
    lines = (root / (stem + ".txt")).read_text().splitlines()
    for i, (line, ans) in enumerate(zip(lines, answers, strict=True)):
        require(ans["status"] in ("proved", "refuted"))
        name = "path" if ans["status"] == "proved" else "counter"
        require(line == f"'Race.Batch.{name}{i}' depends on axioms: [propext, Classical.choice, Quot.sound]")


def verified(root):
    rows = read(root, "practice.jsonl")
    certs = []
    proofs = []
    for row, (seed, t) in zip(rows, dataset(True), strict=True):
        require(seed == row["seed"] and json.loads(json.dumps(t)) == row["task"])
        if row["answer"] is not None:
            require(len(certs) == row["certificate"])
            proofs.append(script(t, row["answer"], len(certs)))
            certs.append(row["answer"])
        else:
            require(not row["choices"])
    require((root / "Practice.lean").read_bytes() == (IMPORT + "\n".join(proofs) + TAIL).encode())
    check(root, "Practice", certs)
    return rows


if __name__ == "__main__":
    record(Path(sys.argv[1]), Path(sys.argv[2]))

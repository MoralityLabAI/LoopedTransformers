"""Check the saved experiment offline. Recompiling with Lean remains a separate step."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .batch import MODES, collect, validate
from .emit import HERE, certificate, training
from .rank import METHODS, Ranker
from .sharp import append
from .solve import read, solve


def audit(root, rerank=False):
    rows = read(root)
    worker = Ranker(root)
    if rerank:
        for r in rows:
            for k in METHODS:
                if worker.search(r["start"], r["goal"], k) != r["plans"][k]["path"]:
                    raise ValueError("Ranking mismatch")
    data = json.loads((root / "batch.json").read_text())
    for k in MODES:
        samples = data["seconds"][k]
        packet = data["packets"][k]
        if len(samples) != 9 or min(samples) < 0 or collect(worker.models["loop"], k) != packet:
            raise ValueError("Batch mismatch")
        validate(packet, k)
    with TemporaryDirectory() as temp:
        stage = Path(temp)
        for n in ("routes.jsonl", "director.jsonl"):
            (stage / n).write_bytes((root / n).read_bytes())
        training(stage)
        solve(stage)
        for name in ("LeanOrbit.lean", "Teacher.lean", "Direct.lean", "train.json", "summary.json"):
            if (stage / name).read_bytes() != (root / name).read_bytes():
                raise ValueError("Changed artifact " + name)
        certificate(stage, validate(data["packets"]["dual"], "dual"))
        append(stage)
        source = (stage / "LeanOrbit.lean").read_bytes()
        if (
            source != (root / "LeanOrbit.lean").read_bytes()
            or source != (HERE / "LeanOrbit.lean").read_bytes()
        ):
            raise ValueError("Batched and sequential proofs differ")
    names = ["transformation_bound", "orbit_bound", "Example.sharp", "exact_test"]
    expected = [
        f"'TwoClosures.{n}' depends on axioms: [propext, Classical.choice, Quot.sound]" for n in names
    ]
    if (root / "axioms.txt").read_text().splitlines() != expected:
        raise ValueError("Unexpected Lean report")
    print(
        "Checked training, proof routes, controller records, batch decisions, source files and saved axioms."
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]), "--rerank" in sys.argv[2:])

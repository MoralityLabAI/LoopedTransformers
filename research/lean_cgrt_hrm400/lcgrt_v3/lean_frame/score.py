"""Replay transcripts and require checked Lean receipts before counting decisions."""

import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

from lcgrt_v3.lean_order.emit import digest, dump, save

from .matrices import emit as tables
from .traces import check, read, require, verified
from .trial import ARMS, emit


def tally(root):
    training = verified(root)
    rows = read(root, "trials.jsonl")
    certs = read(root, "certificates.jsonl")
    check(root, "Verdicts", [c["answer"] for c in certs])
    count = tables(root)
    checks = (root / "Tables.txt").read_text().splitlines()
    require(len(checks) == count)
    for i, line in enumerate(checks):
        require(line == f"'Race.Batch.table{i}' depends on axioms: [propext, Classical.choice, Quot.sound]")
    dims = Counter(
        c["matrix"]["points"] if c["matrix"] else 0 for c in certs if c["answer"]["status"] == "refuted"
    )
    used = set()
    for row in rows:
        for idx in [row["oracle"]] + [r["certificate"] for r in row["runs"].values()]:
            if idx is not None:
                require(certs[idx]["seed"] == row["seed"])
                used.add(idx)
    require(used == set(range(len(certs))))

    def solved(r, k):
        return r["runs"][k]["certificate"] is not None

    def overview(k):
        runs = [r["runs"][k] for r in rows]
        return {
            "proofs": sum(x["status"] == "proved" for x in runs),
            "refutations": sum(x["status"] == "refuted" for x in runs),
            "solved": sum(solved(r, k) for r in rows),
            "tight": sum(solved(r, k) and r["runs"][k]["expanded"] < r["budget"] for r in rows),
            "by_depth": [sum(solved(r, k) for r in rows if r["budget"] == b) for b in (6, 7)],
            "cyclic": sum(solved(r, k) for r in rows if r["seed"] % 2),
            "expanded": sum(x["expanded"] for x in runs),
            "candidates": sum(x["candidates"] for x in runs),
            "retained": sum(x["retained"] for x in runs),
            "first_forward": sum(x["dirs"].startswith("0") for x in runs),
            "used_both": sum(len(set(x["dirs"])) == 2 for x in runs),
        }

    pairs = [
        {
            "case_id": str(r["seed"]),
            "root_id": "conditional-frame",
            "candidate_correct": int(solved(r, "double")),
            "control_correct": int(solved(r, "narrow")),
        }
        for r in rows
    ]
    report = {
        "train": dict(Counter((r["answer"] or {}).get("status", "unknown") for r in training)),
        "training_choices": sum(len(r["choices"]) for r in training),
        "certificates": len(certs),
        "matrix_sizes": dict(sorted(dims.items())),
        "oracle": sum(r["oracle"] is not None for r in rows),
        "outcomes": digest(root / "trials.jsonl"),
        "methods": {k: overview(k) for k in ARMS},
    }
    save(root / "paired.jsonl", dump(pairs))
    save(root / "report.json", json.dumps(report, indent=2) + "\n")
    for k, result in report["methods"].items():
        print(k, *list(result.values())[:7])
    print("Training", report["train"], "oracle", report["oracle"])


if __name__ == "__main__":
    p = Path(sys.argv[1])
    asyncio.run(emit(p, Path(sys.argv[2]), None))
    tally(p)

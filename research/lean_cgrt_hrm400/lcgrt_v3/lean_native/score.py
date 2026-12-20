"""Require kernel receipts for every distinct completed proof before reporting."""

import asyncio
import json
import re
import sys
from hashlib import sha256
from pathlib import Path

from lcgrt_v3.lean_order.emit import digest, dump, save

from .examples import controls, examples
from .trial import ARMS, GOALS, REFS, run

CORRECTED = {"exchange", "dual"}


def require(condition):
    if not condition:
        raise ValueError("Protocol or dependency mismatch")


def first_pass(root):
    # The two dual-order corrections must be the only differences. In
    # particular, restoring the initial wording must restore every path.
    for name, expected in [
        ("Queries.lean", "7102743b752296f2d47768c67ffddc79fe2ac379da405027367f473699b16f67"),
        ("Proofs.lean", "e95a7cd85316748d2d1bd3708906f463d1abd952c88deeb366718a653c45cf5d"),
    ]:
        src = (root / name).read_text(encoding="utf8")
        for arg in ("(c s)", "w", "t", "v"):
            src = src.replace(f"OrderDual.ofDual (i {arg})", f"i {arg}")
        require(sha256(src.encode()).hexdigest() == expected)


def verify(root, rows):
    first_pass(root)
    logs = (root / "Proofs.txt").read_text().splitlines()
    masks = (root / "Masks.txt").read_text().splitlines()
    guard = (root / "Guards.txt").read_text().splitlines()
    require(guard[0] == "MATCH Guards.dependencyPositive closure_inter_subset reused=true")
    expected = (
        "stale",
        "wrongWay",
        "dualRegression",
        "reverseFalse",
        "unrelatedFalse",
        "strongFalse",
        "boundsFalse",
    )
    for name, line in zip(expected, guard[1:], strict=True):
        require(
            re.fullmatch(
                rf"'Guards\.{name}' (does not depend on any axioms|depends on axioms: \[(propext|Classical\.choice|Quot\.sound)(, (propext|Classical\.choice|Quot\.sound))*\])",
                line,
            )
        )
    require(len(masks) == sum(len(r["leaves"]) for r in rows))
    for i, line in enumerate(masks):
        require(line == f"'ContextTrial.filter{i}' depends on axioms: [propext]")
    reused = set()
    count = 0
    for i, (r, g) in enumerate(zip(rows, GOALS, strict=True)):
        require(r["case"] == i and r["name"] == g.name)
        for tag in dict.fromkeys(r["proofs"].values()):
            if tag is None:
                continue
            count += 1
            require(
                logs.pop(0)
                == f"'NativeTrial.{tag}' depends on axioms: [propext, Classical.choice, Quot.sound]"
            )
            if g.name in REFS:
                front = f"MATCH NativeTrial.{tag} {g.name} reused="
                line = logs.pop(0)
                require(line in (front + "true", front + "false"))
                if line.endswith("true"):
                    reused.add(tag)
    require(not logs)
    return count, reused


def summarize(root):
    rows = [json.loads(x) for x in (root / "routes.jsonl").read_text().splitlines()]
    n, reused = verify(root, rows)
    lib = rows[: len(REFS)]
    longer = rows[len(REFS) : -len(controls())]
    neg = rows[-len(controls()) :]
    require(len(longer) == len(examples()))

    def solved(r, k):
        return r["proofs"][k] is not None

    def tally(group, k):
        leaves = [l for r in group for l in r["leaves"]]
        return {
            "proved": sum(solved(r, k) for r in group),
            "no_reuse": sum(solved(r, k) and r["proofs"][k] not in reused for r in group),
            "expanded": sum(l["runs"][k]["expanded"] for l in leaves),
            "candidates": None if k == "resolve" else sum(l["runs"][k]["branches"] for l in leaves),
        }

    report = {
        "routes_sha256": digest(root / "routes.jsonl"),
        "certificates": n,
        "leaves": sum(len(r["leaves"]) for r in rows),
        "reused": [r["name"] for r in lib if reused.intersection(r["proofs"].values())],
        "library_misses": [r["name"] for r in lib if not solved(r, "resolve")],
    }
    for section, group in [("mathlib", lib), ("examples", longer), ("controls", neg)]:
        leaves = [l for r in group for l in r["leaves"]]
        report[section] = {
            "cases": len(group),
            "leaves": len(leaves),
            "raw_facts": sum(len(l["task"][-1]) for l in leaves),
            "retained": sum(len(l["ids"]) for l in leaves),
            "methods": {k: tally(group, k) for k in ARMS},
            "fallback": sum(l["runs"]["resolve"]["route"] == "saturation" for l in leaves),
        }
    require(not any(solved(r, k) for r in neg for k in ARMS))
    for label, changes in [("paired", set()), ("initial", CORRECTED)]:
        pairs = [
            {
                "case_id": r["name"],
                "root_id": "native-order",
                "candidate_correct": int(r["name"] not in changes and solved(r, "single_filtered")),
                "control_correct": int(r["name"] not in changes and solved(r, "single")),
            }
            for r in longer
        ]
        report[label] = [sum(p[k] for p in pairs) for k in ("candidate_correct", "control_correct")]
        save(root / (label + ".jsonl"), dump(pairs))
    save(root / "report.json", json.dumps(report, indent=2) + "\n")
    print(report["examples"], report["reused"], report["library_misses"], report["initial"], report["paired"])


if __name__ == "__main__":
    root = Path(sys.argv[1])
    asyncio.run(run(root, Path(sys.argv[2]), None))
    summarize(root)

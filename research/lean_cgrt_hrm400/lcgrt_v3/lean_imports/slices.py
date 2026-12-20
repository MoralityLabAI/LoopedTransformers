"""Secondary diagnostic with fewer earlier declarations and unchanged Lean attempts."""

import argparse
from pathlib import Path

from lcgrt_v3.lean_compose.evaluate import standalone
from lcgrt_v3.lean_guidance.split import digest
from lcgrt_v3.lean_router.ledger import axiom_check
from lcgrt_v3.lean_transfer.assess import document
from lcgrt_v3.lean_transfer.data import dump, read_lines
from lcgrt_v3.lean_transfer.prop_slice import reduce_props
from lcgrt_v3.lean_transfer.retry import reduce

from .measure import receipts


def jobs(folder):
    for p, runs, plans, job, _, _ in receipts(folder, False):
        intermediate, info = reduce(p, job)
        cut, props = reduce_props(intermediate, p.key)
        if cut["attempts"] != job["attempts"] or cut["reduced"] is not None:
            raise ValueError("Altered proof attempt")
        yield (
            p,
            runs,
            plans,
            cut,
            {
                "removed_theorems": len(info["removed"]),
                "removed_props": props,
                "original_bytes": len(job["context"].encode()),
                "bytes": len(cut["context"].encode()),
            },
        )


def prepare(folder):
    out = folder / "slice"
    out.mkdir(exist_ok=False)
    with (out / "jobs.jsonl").open("x", encoding="utf8", newline="\n") as stream:
        for p, _, _, job, info in jobs(folder):
            print(p.key, info["original_bytes"], info["bytes"], flush=True)
            dump(stream, job)


def measure(folder, check=False):
    out = folder / "slice"
    files = {}
    records = []
    for (p, runs, plans, job, info), sent, trace in zip(
        jobs(folder), read_lines(out / "jobs.jsonl"), read_lines(out / "trace.jsonl"), strict=True
    ):
        if (
            sent != job
            or trace["key"] != job["key"]
            or trace["lean"] != "4.33.1"
            or trace["reduced"] is not False
            or type(trace["context_ns"]) is not int
            or trace["context_ns"] < 0
        ):
            raise ValueError("Changed slice or receipt")
        accepted = []
        if trace["error"]:
            if trace["results"] or not trace["error"].startswith("error "):
                raise ValueError("Invalid context failure")
        else:
            for i, (attempt, (message, ns)) in enumerate(zip(job["attempts"], trace["results"], strict=True)):
                if type(ns) is not int or ns < 0:
                    raise ValueError("Invalid clock")
                if axiom_check(p.name, message) is not None:
                    source = "import Mathlib\n" + job["context"] + attempt
                    accepted.append((len(source), digest(source), i, source))
        if accepted:
            _, key, _, src = min(accepted)
            files[p.key + "-" + key[:12]] = src
        solved = [plans[i] for _, _, i, _ in accepted]
        records.append(
            {
                "key": p.key,
                "name": p.name,
                "module": p.module,
                "error": trace["error"],
                "ns": trace["context_ns"],
                **info,
                "accepted": [i for _, _, i, _ in accepted],
                "runs": {k: any(x in solved for x in seq) for k, seq in runs.items()},
                "witness": min(accepted)[1] if accepted else None,
            }
        )
    summary = {
        "solved": len(files),
        "loaded": sum(not r["error"] for r in records),
        "original": sum(r["original_bytes"] for r in records),
        "retained": sum(r["bytes"] for r in records),
        "context_s": sum(r["ns"] for r in records) / 1e9,
        "scores": {k: sum(r["runs"][k] for r in records) for k in records[0]["runs"]},
    }
    document(out / "outcomes.json", {"summary": summary, "panel": records}, check)
    dest = out / "proofs"
    if check:
        if {f.stem: f.read_bytes() for f in dest.glob("*.lean")} != {k: s.encode() for k, s in files.items()}:
            raise ValueError("Incorrect sliced proof")
        if files:
            standalone(out, files)
    else:
        dest.mkdir(exist_ok=False)
        for k, s in files.items():
            (dest / (k + ".lean")).write_bytes(s.encode())
    print(summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("phase", choices=("prepare", "score", "check"))
    args = ap.parse_args()
    if args.phase == "prepare":
        prepare(args.folder)
    else:
        measure(args.folder, args.phase == "check")

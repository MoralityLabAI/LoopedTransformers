"""Development retrieval metrics against textual reference names."""

import argparse
import json
from pathlib import Path

from .context import SLICE, Problem, dag, declarations, rs
from .models import POLICIES, load_model
from .policy import advise
from .train import sha


def retrieval(weights, limit):
    meta = json.loads(weights.with_name("training.json").read_text(encoding="utf8"))
    if sha(weights) != meta["weights_sha256"] or sha(SLICE) != meta["dataset_sha256"]:
        raise ValueError("Checkpoint or corpus mismatch")
    model = load_model(weights)
    records = []
    for t in rs.load_resolutions_leaf_slice(SLICE, split="dev_val"):
        p = Problem.from_task(t)
        if p.module in meta["controller_modules"] + meta["worker_modules"]:
            raise ValueError("Module overlap")
        _, binders = dag._extract_theorem_header_and_binders(p.header, p.name)
        by_line = {d.line: d.name for d in declarations(p)}
        for mode in POLICIES:
            reply = advise(model, p, p.header, binders, [], mode, limit)
            chosen = []
            for e in reply["packet"]:
                source = e["source"]
                if source.startswith((p.module + ":", "line ")):
                    line = int(source.removeprefix(p.module + ":").removeprefix("line "))
                    chosen.append(by_line[line])
            # Compare only after retrieval. These are textual references, not proof certificates.
            relevant = set(t.used_in_file_decls)
            records.append(
                {
                    "task": p.key,
                    "module": p.module,
                    "mode": mode,
                    "packet": reply["packet"],
                    "evidence_bytes": reply["evidence_bytes"],
                    "references": sorted(relevant),
                    "recovered": sorted(set(chosen) & relevant),
                }
            )
    return records


def retrieval_summary(rows):
    out = {}
    for mode in POLICIES:
        group = [r for r in rows if r["mode"] == mode]
        eligible = [r for r in group if r["references"]]
        out[mode] = {
            "tasks": len(group),
            "with_references": len(eligible),
            "hit": sum(bool(r["recovered"]) for r in eligible),
            "references": sum(len(r["references"]) for r in group),
            "recovered": sum(len(r["recovered"]) for r in group),
            "bytes": sum(r["evidence_bytes"] for r in group),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--byte-limit", type=int, default=1200)
    opts = ap.parse_args()
    records = retrieval(opts.weights, opts.byte_limit)
    print(json.dumps(retrieval_summary(records)), flush=True)
    with opts.out.open("x", encoding="utf8") as f:
        for r in records:
            print(json.dumps(r, ensure_ascii=False, allow_nan=False), file=f)


if __name__ == "__main__":
    main()

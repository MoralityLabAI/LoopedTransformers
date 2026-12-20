"""Run offline from cached Mathlib packages, or audit an existing replay."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

from study import HERE, METHODS, PIN, digest, first_valid, read_rows, write


def audit(data, run):
    summary = json.loads((run / "summary.json").read_text())
    if summary["revision"] != PIN or summary["receipts_sha256"] != digest(data):
        raise ValueError("receipt snapshot mismatch")
    raw = {r["query"]["caller"]: r for r in read_rows(data)}
    dev = {r["caller"]: r for r in read_rows(run / "dev.jsonl")}
    if set(dev) != {k for k, v in raw.items() if v["query"]["module"].rsplit(".", 1)[0]
                    in {"Mathlib.Data.Finset", "Mathlib.Data.Multiset", "Mathlib.Data.Fintype"}}:
        raise ValueError("development cohort mismatch")
    seen = set()
    costs = {m: [] for m in METHODS}
    for result in read_rows(run / "replay.jsonl"):
        caller = result["caller"]
        if caller in seen or sorted(t["arm"] for t in result["results"]) != list(range(len(METHODS))):
            raise ValueError("duplicate replay or missing method")
        seen.add(caller)
        d, orig = dev[caller], raw[caller]
        candidates = {c["name"]: c for c in orig["candidates"]}
        gold = {k: c["valid"] for k, c in candidates.items()}
        for t in result["results"]:
            m = METHODS[t["arm"]]
            names = d["orders"][m]
            rank = first_valid(names, gold)
            winner = names[rank-1]
            packet = t["packet"]
            if (rank != t["checks"] or rank != d["ranks"][m] or packet["name"] != winner
                    or packet["query"] != orig["query"]
                    or packet["requires"] != candidates[winner]["requires"]
                    or candidates[winner]["bytes"] + 512 > 4096):
                raise ValueError(f"replay disagreement for {caller} and {m}")
            costs[m].append(t["check_ns"])
    if not seen or seen != set(dev) or len(seen) != summary["dev"]:
        raise ValueError("incomplete replay")
    with (run / "scores.tsv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["caller", "source", "scope", "candidates", *METHODS])
        for k, d in sorted(dev.items()):
            writer.writerow([k, d["source"], d["scope"], len(d["orders"]["exact"]),
                             *(d["ranks"][m] for m in METHODS)])
    report = {}
    for m, values in costs.items():
        ranks = [d["ranks"][m] for d in dev.values()]
        if (sum(ranks) != summary["metrics"][m]["checks"]
                or ranks.count(1) != summary["metrics"][m]["top1"]):
            raise ValueError("summary totals disagree")
        report[m] = dict(verified=len(values), checks=sum(ranks), first=ranks.count(1),
                         median_kernel_us=statistics.median(values)/1000,
                         total_kernel_ms=sum(values)/1e6)
    write(run / "audit.json", report)
    return report


def lean_env(packages, lean):
    """No Lake update, toolchain installation or dependency fetching."""
    mathlib = packages / "mathlib"
    head = subprocess.check_output(["git", "-C", str(mathlib), "rev-parse", "HEAD"], text=True)
    if head.strip() != PIN:
        raise ValueError("expected the pinned Mathlib checkout")
    if not lean.is_file() or subprocess.check_output(
            [str(lean), "--version"], text=True).find("version 4.35.0,") < 0:
        raise ValueError("expected the installed Lean 4.35.0 binary")
    env = os.environ.copy()
    env["PATH"] = str(lean.parent) + os.pathsep + env["PATH"]
    env["LEAN_SYSROOT"] = str(lean.parent.parent)
    paths = sorted(p / ".lake" / "build" / "lib" / "lean" for p in packages.iterdir() if p.is_dir())
    env["LEAN_PATH"] = os.pathsep.join(str(p) for p in paths if p.is_dir())
    for name in (HERE / "modules.txt").read_text().splitlines():
        obj = mathlib / ".lake/build/lib/lean" / (name.replace(".", "/") + ".olean")
        if not obj.exists():
            raise FileNotFoundError(obj)
    return env


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--packages", type=Path, help="existing .lake/packages containing mathlib")
    p.add_argument("--lean", type=Path, help="installed 4.35.0 binary")
    p.add_argument("--audit-only", action="store_true")
    args = p.parse_args()
    root = args.output.resolve()
    raw, run = root / "raw.jsonl", root / "run"
    if not args.audit_only:
        if args.packages is None or args.lean is None:
            p.error("full run requires --lean and --packages")
        lean = args.lean.resolve()
        env = lean_env(args.packages.resolve(), lean)
        root.mkdir(parents=True, exist_ok=False)
        cmd = [str(lean), "--run", "Extract.lean", "modules.txt"]
        subprocess.run([*cmd, str(raw)], env=env, cwd=HERE, check=True)
        subprocess.run([sys.executable, "study.py", str(raw), str(run)], cwd=HERE, check=True)
        subprocess.run([*cmd, str(run / "replay.jsonl"), str(run / "orders.jsonl")],
                       env=env, cwd=HERE, check=True)
    print(json.dumps(audit(raw, run), indent=2))


if __name__ == "__main__":
    main()

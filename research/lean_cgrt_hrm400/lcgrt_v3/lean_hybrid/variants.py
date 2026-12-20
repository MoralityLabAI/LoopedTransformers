"""Post-hoc checks on accepted instance applications. Never score these as new tasks."""

import argparse
import itertools
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from lcgrt_v3.lean_guidance.mine import config
from lcgrt_v3.lean_guidance.split import save
from lcgrt_v3.lean_mesh.audit import check, read
from lcgrt_v3.lean_mesh.search import accept, source_for
from lcgrt_v3.leandojo_gym import LeanDojoPantographGym

from .alignment import propose
from .score import queries


def design(folder):
    tasks = queries(folder)
    packets = read(folder / "typed-coverage/predictions.json")
    results = read(folder / "instances/summary.json")
    jobs = {}
    for row in results:
        if not row["proof"]:
            continue
        k = row["task"]
        by_mode = {r["mode"]: r for r in packets if r["key"] == k}
        r = by_mode["loop"]
        p = tasks[r["group"]][k]
        scripts = {}

        def add(label, tactic, group=scripts):
            group.setdefault(tactic, []).append(label)

        for mode, record in by_mode.items():
            for item in propose(p.header, record["items"]):
                add(mode, item["tactic"])
        chosen = next(c["proposal"] for c in row["certificates"] if c["matched"])
        eqs = [a["name"] for a in chosen["rewrites"]]
        rest = chosen["tactic"].split(" using ", 1)[1]
        for n in range(len(eqs) + 1):
            for subset in itertools.combinations(eqs, n):
                add("only(" + ",".join(subset) + ")", "simpa only [" + ", ".join(subset) + "] using " + rest)
        jobs[k] = (p, scripts)
    return jobs


def run(folder, out):
    jobs = design(folder)
    out.mkdir(parents=True, exist_ok=False)
    save(out / "plan.json", {k: v[1] for k, v in jobs.items()})
    rows = []
    with LeanDojoPantographGym(config()) as gym:
        gym.ping()
        for key, (p, scripts) in jobs.items():
            for tactic, labels in scripts.items():
                proof = [tactic]
                result = gym.certify_proof(
                    "", proof, prefix_code=p.prefix, theorem_name=p.name, imports=p.imports
                )
                source = source_for(p, proof)
                valid = accept(result, source)
                record = {"key": key, "labels": labels, "tactic": tactic, "matched": valid, **asdict(result)}
                if valid:
                    (out / f"{key}-{len(rows)}.lean").write_bytes(source.encode())
                rows.append(record)
                print(labels, valid, result.reason[:100], flush=True)
    save(out / "summary.json", rows)


def audit(folder, out):
    jobs = design(folder)
    check(read(out / "plan.json") == {k: v[1] for k, v in jobs.items()}, "Wrong ablation")
    expected = [(key, p, t, labels) for key, (p, scripts) in jobs.items() for t, labels in scripts.items()]
    results = read(out / "summary.json")
    check(len(results) == len(expected), "Missing variant")
    for i, (r, (k, p, t, labels)) in enumerate(zip(results, expected, strict=True)):
        check((r["key"], r["tactic"], r["labels"]) == (k, t, labels), "Wrong proof variant")
        source = source_for(p, [t])
        check(accept(SimpleNamespace(**r), source) == r["matched"], "Unverified result")
        if r["matched"]:
            check((out / f"{k}-{i}.lean").read_bytes() == source.encode(), "Wrong Lean file")
    print("Checked", len(results), "distinct scripts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    (audit if args.audit else run)(args.folder, args.out)

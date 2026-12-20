"""Offline audit of source identities and disjointness, plus optional FSI-01 comparisons."""

import argparse
import json
from pathlib import Path

from lcgrt_v3.lean_guidance.split import problems, save

from .actions import fix_scope
from .evaluate import run
from .ledger import lines
from .ledger import main as audit_ledger
from .split import read


def provenance(folder):
    train = problems(folder / "train.json")
    dev = problems(folder / "dev.json")
    selection = read(folder / "split.json")
    proxy = read(folder / "imitation.json")
    train_modules = {p.module for p in train.values()}
    dev_modules = {p.module for p in dev.values()}
    if (
        dev_modules & set(selection["prior"])
        or train_modules & dev_modules
        or set(train) & set(dev)
        or dev_modules != set(selection["eval_dependencies"])
        or any(dev_modules.intersection(v) for v in selection["eval_dependencies"].values())
        or (train_modules | dev_modules) & {r["module"] for r in proxy}
        or (set(train) | set(dev)) & {r["key"] for r in proxy}
    ):
        raise ValueError("Overlapping modules or tasks")
    if not all(k in selection["inputs"] for k in train_modules | dev_modules):
        raise ValueError("Missing source record")
    jobs = [j for i in (0, 1, 2) for j in lines(folder / f"jobs{i}.jsonl")]
    if jobs != lines(folder / "cases.jsonl") or [j["key"].split("-")[0] for j in jobs] != [*train, *dev]:
        raise ValueError("Wrong execution inputs")
    if (folder / "rechecked.jsonl").exists():
        new = []
        for old in jobs:
            row = fix_scope(old)
            if old != row:
                for x, y in zip(old["attempts"], row["attempts"], strict=True):
                    for variant in ["context", "reduced"]:
                        if old[variant] is not None and old[variant] + x != row[variant] + y:
                            raise ValueError("Source changed")
                new.append(row)
        if new != lines(folder / "scoped.jsonl"):
            raise ValueError("Different boundary repair")
    print(len(train), len(dev), len(proxy), "source boundaries and module lists verified")


def gates(folder, out):
    from research_gym.scripts.evalmath_fsi_gate import score

    rows = read(out / "rollouts.json")
    tasks = problems(folder / "dev.json")
    base = read(out / "scope.json")
    contrasts = [
        ("loop", "single"),
        ("loop", "prior"),
        ("loop", "controller"),
        ("cascade", "controller"),
        ("mesh", "single_mesh"),
        ("loop", "marginal"),
    ]
    for a, b in contrasts:
        name = f"{a}-vs-{b}"
        if (a, b) == contrasts[0]:
            dest = out
        else:
            dest = out / name
            dest.mkdir(exist_ok=False)
            save(dest / "scope.json", {**base, "experiment_id": name, "planned_comparisons": len(contrasts)})
            with (dest / "paired.jsonl").open("x", encoding="utf8", newline="\n") as log:
                for key, p in tasks.items():
                    pair = {
                        "case_id": key,
                        "root_id": p.module,
                        "candidate_correct": int(bool(rows[key][a]["winner"])),
                        "control_correct": int(bool(rows[key][b]["winner"])),
                    }
                    print(json.dumps(pair), file=log)
        report = score(dest / "paired.jsonl", dest / "scope.json")
        save(dest / "fsi.json", report)
        print(name, report["verdict"], report["candidate_only"], report["baseline_only"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--gates", action="store_true")
    a = parser.parse_args()
    destination = a.folder / "scores"
    if a.gates:
        gates(a.folder, destination)
    else:
        provenance(a.folder)
        for tag in ("train", "dev"):
            audit_ledger(a.folder, a.root, tag, check=True)
        run(a.root, a.folder, a.folder / "weights", destination, check=True)

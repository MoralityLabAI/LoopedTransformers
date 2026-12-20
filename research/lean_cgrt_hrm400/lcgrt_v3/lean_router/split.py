"""Prepare declaration-only endpoints with disjoint modules. No reference tactics enter search."""

import argparse
import json
import re
from dataclasses import asdict, replace
from pathlib import Path

from lcgrt_v3.lean_guidance.split import digest, problems, save
from lcgrt_v3.lean_hybrid.corpus import IMPORT_LINE, dependency_map, path
from lcgrt_v3.lean_mesh.context import Problem, rs

SIMPLE = re.compile(r"^(?:lemma|theorem) [a-zA-Z_][a-zA-Z_0-9']*(?:\.[a-zA-Z_][a-zA-Z_0-9']*)*\s")


def read(f):
    return json.loads(f.read_bytes())


def hierarchy(deps):
    done = {}
    while True:
        size = len(done)
        for m, parents in sorted(deps.items()):
            if m not in done and parents <= done.keys():
                chain = []
                for p in sorted(parents):
                    chain.extend([*done[p], p])
                done[m] = list(dict.fromkeys(chain))
        if size == len(done):
            return done


def past(root):
    old = set()
    for f in ("fresh/training", "branch24/training", "fresh/queries", "branch24/search"):
        for x in read(root / (f + ".json")):
            old.add(x.get("problem", x)["module"])
    meta = read(root / "fit17/training.json")
    return old | set(meta["worker_modules"] + meta["controller_modules"])


def assemble(t, ancestors, files):
    p = Problem.from_task(t)
    # Recreate dependency order and file-local sections. Retain actual target statement verbatim.
    pre = "import Mathlib\n\n"
    for i, m in enumerate(ancestors):
        body = IMPORT_LINE.sub("", files[path(m)]).strip()
        pre += f"section RouterParent{i}\n{body}\nend RouterParent{i}\n\n"
    body = IMPORT_LINE.sub("", p.prefix).rstrip("\n")
    if not body.endswith(p.header):
        raise ValueError("Changed declaration")
    head = pre + body[: -len(p.header)]
    x = replace(p, imports=("Mathlib",), line=head.count("\n") + 1, prefix=pre + body)
    if p.header != x.header:
        raise ValueError("Mismatched target")
    return x


def candidates(m, files, parents, training):
    tasks = rs.extract_tactic_theorems_from_source(
        path(m), files[path(m)], split="dev_train" if training else "dev_val"
    )
    for task in sorted(tasks, key=lambda t: digest("route-v1/" + t.task_id)):
        if not 1 <= len(task.ground_truth_tactics) <= 4 or not task.prefix_code.rstrip().endswith(":= by"):
            continue
        p = assemble(task, parents, files)
        if not SIMPLE.match(p.header) or len(p.header) > 1500 or p.header.count(":= by") != 1:
            continue
        before = p.prefix[: -len(p.header)].rstrip()
        if before.endswith("]") and before.splitlines()[-1].startswith("@["):
            continue
        yield p


def build(root, files, out):
    deps = hierarchy(dependency_map(files))
    trained = past(root)
    prior = trained.union(*(set(deps.get(m, ())) for m in trained))
    training = {r["module"] for r in read(root / "branch24/training.json")}
    old = {
        p.module
        for src in ("fresh/queries.json", "branch24/search.json")
        for p in problems(root / src).values()
    }
    # A parent of an earlier module cannot be a fresh target. Avoid using a new target
    # module as context in a different new module. Earlier theorems in one module remain visible.
    selected = set()
    dev = []
    for m, parents in sorted(deps.items(), key=lambda item: (len(item[1]), digest("route-panel/" + item[0]))):
        if m in prior or not 1 <= len(parents) <= 6 or selected.intersection(parents):
            continue
        items = list(candidates(m, files, parents, False))[:3]
        if items:
            selected.add(m)
            dev += items
        if len(selected) >= 36:
            break
    if len(selected) < 12:
        raise ValueError(f"Insufficient modules {len(selected)}")
    train = []
    for m in sorted(training - old, key=lambda x: digest("route-training/" + x)):
        if m not in deps or deps[m]:
            continue
        train += list(candidates(m, files, [], True))[:5]
    names = {p.name for p in dev}
    train = [p for p in train if p.name not in names]
    if {p.module for p in train} & selected or prior & selected:
        raise ValueError("Overlap")
    out.mkdir(exist_ok=False, parents=True)
    for tag, rows in [("train", train), ("dev", dev)]:
        save(out / (tag + ".json"), [asdict(p) for p in rows])
        assert list(problems(out / (tag + ".json"))) == [p.key for p in rows]
        print(tag, len(rows), len({p.module for p in rows}), sum(len(p.prefix) for p in rows))
    save(
        out / "split.json",
        {
            "prior": sorted(prior),
            "eval_dependencies": {m: deps[m] for m in sorted(selected)},
            "inputs": {
                m: digest(files[path(m)])
                for m in sorted({p.module for p in train + dev}.union(*(deps[m] for m in selected)))
            },
        },
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    for name in ("root", "source", "out"):
        a.add_argument(name, type=Path)
    opt = a.parse_args()
    build(opt.root, read(opt.source), opt.out)

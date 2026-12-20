"""Build a separate, import-disjoint development panel and retrieval training labels."""

import argparse
import json
import re
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path

from lcgrt_v3.lean_guidance.library import IDENT, entries
from lcgrt_v3.lean_guidance.split import digest, problems, save
from lcgrt_v3.lean_mesh.context import Problem, SealGuard, rs
from lcgrt_v3.lean_mesh.train import sha

from .extract import BAD, FILTER, IMPORT

IMPORT_LINE = re.compile(r"^[ \t]*import[ \t]+[\w.]+[ \t]*$", re.MULTILINE)


def path(m):
    return m.replace(".", "/") + ".lean"


def dependency_map(files):
    result = {}
    guard = SealGuard()
    for f, src in files.items():
        guard.assert_allowed_task("", f, "dev_train")
        if not (
            re.fullmatch(r"Desingularization/[\w/]+\.lean", f)
            and not FILTER.search(f)
            and not BAD.search(src)
        ):
            raise ValueError(f"Invalid development file {f}")
        imports = IMPORT.findall(src)
        if not imports or any(not (m == "Mathlib" or m.startswith("Desingularization.")) for m in imports):
            raise ValueError("Unexpected imports")
        result[f[:-5].replace("/", ".")] = set(imports) - {"Mathlib"}
    return result


def independent(deps, exclude):
    keep = set()
    while True:
        candidate = {k for k, v in deps.items() if k not in exclude and v <= keep}
        if candidate == keep:
            return keep
        keep = candidate


def descendants(deps, m):
    result = {m}
    while True:
        old = len(result)
        result |= {k for k, v in deps.items() if v & result}
        if len(result) == old:
            return old


def inlined(task, parent):
    p = Problem.from_task(task)
    body = IMPORT_LINE.sub("", parent).strip()
    head = IMPORT_LINE.sub("", p.prefix)
    if IMPORT.search(body) or IMPORT.search(head) or BAD.search(body + head):
        raise ValueError("Could not isolate development imports")
    # Close parent-local variables, options and namespace opens before the child.
    prefix = "import Mathlib\n\nsection LeanHybridParent\n" + body + "\nend LeanHybridParent\n\n"
    result = replace(p, imports=("Mathlib",), line=p.line + prefix.count("\n"), prefix=prefix + head)
    if result.header != p.header:
        raise ValueError("Statement changed")
    return result


def select(files, deps, old, count):
    choices = defaultdict(list)
    for m, parents in deps.items():
        if len(parents) != 1 or parents & old:
            continue
        parent = next(iter(parents))
        if deps.get(parent) != set():
            continue
        options = [
            t
            for t in rs.extract_tactic_theorems_from_source(path(m), files[path(m)])
            if len(t.ground_truth_tactics) <= 8 and t.prefix_code.rstrip().endswith(":= by")
        ]
        if options:
            task = min(options, key=lambda t: digest("branch-v1/" + t.task_id))
            choices[parent].append((descendants(deps, m), digest(m), task))
    # A smaller import cone preserves more unrelated data for training.
    picked = sorted((min(items), parent) for parent, items in choices.items())[:count]
    if len(picked) != count:
        raise ValueError("Insufficient distinct roots")
    return [(inlined(t, files[path(parent)]), parent) for (_, _, t), parent in picked]


def clean_actions(actions):
    text = "\n".join(actions)
    return re.sub(r"/-.*?-/|--[^\n]*", " ", text, flags=re.DOTALL)


def labels(text, admitted):
    return sorted({w for w in IDENT.findall(text) if "." in w and w in admitted})


def signature(t):
    return " ".join(t.prefix_code.splitlines()[t.line - 1 :])


def build(files, old, index, out, count=24):
    deps = dependency_map(files)
    prior = problems(old)
    previous = {p.module for p in prior.values()}
    chosen = select(files, deps, previous, count)
    forbidden = previous | {p.module for p, _ in chosen}
    fit = independent(deps, forbidden)
    blocked = {p.name.split(".")[-1] for p in [*prior.values(), *(p for p, _ in chosen)]}
    names = {name for name, _, _ in entries(index)}
    records = []
    for m in sorted(fit):
        for t in rs.extract_tactic_theorems_from_source(path(m), files[path(m)], split="dev_train"):
            short = t.decl_name.split(".")[-1]
            if short in blocked or not t.prefix_code.rstrip().endswith(":= by"):
                continue
            text = clean_actions(t.ground_truth_tactics)
            refs = labels(text, names)
            records.append(
                {"key": t.task_id, "module": m, "name": short, "header": signature(t), "references": refs}
            )
    out.mkdir(exist_ok=False, parents=True)
    save(out / "queries.json", [asdict(p) for p, _ in chosen])
    save(out / "training.json", records)
    plan = {
        "scope": "unsealed development only",
        "selection": "one task per parent, one to eight blocks",
        "parents": {p.key: parent for p, parent in chosen},
        "query_modules": [p.module for p, _ in chosen],
        "excluded_prior_modules": sorted(previous),
        "eligible_sources": len(files),
        "permitted_modules": len(fit),
        "training_modules": len({r["module"] for r in records}),
        "training_rows": len(records),
        "positive_rows": sum(bool(r["references"]) for r in records),
        "references": sum(len(r["references"]) for r in records),
        "training_sha": sha(out / "training.json"),
        "queries_sha": sha(out / "queries.json"),
        "index_sha": sha(index),
        "source_hashes": {
            k: digest(v) for k, v in files.items() if k[:-5].replace("/", ".") in fit | forbidden
        },
    }
    save(out / "split.json", plan)
    print({k: v for k, v in plan.items() if not isinstance(v, (list, dict))})


def load(panel):
    plan = json.loads((panel / "split.json").read_bytes())
    if sha(panel / "queries.json") != plan["queries_sha"]:
        raise ValueError("Queries changed")
    tasks = problems(panel / "queries.json")
    if (
        list(tasks) != list(plan["parents"])
        or len(set(plan["parents"].values())) != len(tasks)
        or [p.module for p in tasks.values()] != plan["query_modules"]
    ):
        raise ValueError("Wrong panel")
    return tasks


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("sources", "old", "index", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    build(json.loads(args.sources.read_bytes()), args.old, args.index, args.out)

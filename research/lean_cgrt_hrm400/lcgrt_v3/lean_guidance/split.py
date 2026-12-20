"""Create a development set of statement-only queries, one per fresh module."""

import argparse
import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path

from lcgrt_v3.lean_mesh.context import SLICE, Problem, SealGuard, rs
from lcgrt_v3.lean_mesh.train import sha

BAD = re.compile(
    r"\b(?:axiom|sorry|admit|native_decide|elab|run_cmd|macro|unsafe|partial|extern)\b|#eval|#print"
)


def digest(x):
    return hashlib.sha256(x.encode()).hexdigest()


def save(path, data):
    with path.open("x", encoding="utf8", newline="\n") as out:
        print(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), file=out)


def prepare(sources, out, modules=24):
    if modules < 1:
        raise ValueError("Positive module count required")
    old = {t.rel_path for t in rs.load_resolutions_leaf_slice(SLICE)}
    choices = {}
    pool = {}
    guard = SealGuard()
    for path, src in sorted(sources.items()):
        guard.assert_allowed_task("", path, "dev_train")
        if path in old or not path.startswith("Desingularization/") or not path.endswith(".lean"):
            continue
        if rs._IMP_RE.findall(src) != ["Mathlib"] or BAD.search(src):
            continue
        tasks = rs.extract_tactic_theorems_from_source(path, src, split="dev_train")
        if not tasks:
            continue
        pool[path] = tasks
        # Use proof length only for stratification. No proof labels are emitted to search.
        eligible = [t for t in tasks if 2 <= len(t.ground_truth_tactics) <= 6 and t.in_file_preceding_decls]
        if eligible:
            choices[path] = min(eligible, key=lambda t: digest("query-v1/" + t.task_id))
    if len(choices) < modules:
        raise ValueError(f"Only {len(choices)} eligible modules")
    val = sorted(choices, key=lambda k: digest("module-v1/" + k))[:modules]
    train = []
    for path in sorted(pool.keys() - set(val)):
        for t in pool[path]:
            p = Problem.from_task(t)
            train.append({"problem": asdict(p), "actions": t.ground_truth_tactics})
    queries = []
    for path in val:
        t = choices[path]
        p = Problem.from_task(t)
        queries.append(asdict(p))
    out.mkdir(parents=True, exist_ok=False)
    save(out / "queries.json", queries)
    save(out / "training.json", train)
    stats = {
        "label": "development only",
        "excluded_pilot_modules": len(old),
        "eligible_modules": len(choices),
        "query_modules": len(queries),
        "training_modules": len(pool) - len(queries),
        "training_theorems": len(train),
        "training_actions": sum(len(t["actions"]) for t in train),
        "query_sha256": sha(out / "queries.json"),
        "train_sha256": sha(out / "training.json"),
    }
    save(out / "split.json", stats)
    print(json.dumps(stats))


def problems(path):
    result = {}
    for rec in json.loads(Path(path).read_text(encoding="utf8")):
        p = Problem(**{**rec, "imports": tuple(rec["imports"])})
        SealGuard().assert_allowed_task(p.name, p.path, "dev_val")
        if (
            p.key in result
            or p.imports != ("Mathlib",)
            or not p.header.rstrip().endswith(":= by")
            or BAD.search(p.prefix)
        ):
            raise ValueError("Invalid development task")
        result[p.key] = p
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prepare(json.loads(args.sources.read_text(encoding="utf8")), args.out)

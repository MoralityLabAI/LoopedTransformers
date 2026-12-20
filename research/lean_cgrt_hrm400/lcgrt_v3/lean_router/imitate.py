"""Distill tactic usage from earlier development modules. No proof bodies in the resulting file."""

import argparse
import re
from collections import Counter
from pathlib import Path

from lcgrt_v3.lean_guidance.split import save
from lcgrt_v3.lean_hybrid.corpus import clean_actions, path, signature
from lcgrt_v3.lean_mesh.context import SealGuard, rs

from .split import dependency_map, hierarchy, read

TOKENS = {
    "simp": r"\b(?:simp|simp_all|simpa|dsimp)\b",
    "grind": r"\bgrind\b",
    "aesop": r"\baesop\b",
    "rfl": r"\brfl\b",
    "elim": r"\b(?:solve_by_elim|assumption|apply_assumption)\b|\bexact\s+h\w*\s*$",
    "ext": r"\b(?:ext|funext)\b",
    "ring": r"\b(?:ring|ring_nf)\b",
    "omega": r"\bomega\b",
    "continuity": r"\b(?:fun_prop|continuity|measurability)\b",
    "rewrite": r"\b(?:rw|rwa|rewrite|simp_rw)\b",
    "arithmetic": r"\b(?:linarith|nlinarith|norm_num)\b",
    "induct": r"\b(?:induction|cases|rcases|obtain)\b",
    "construct": r"\b(?:refine|use|constructor)\b",
    "transform": r"\b(?:convert|congr|change)\b",
    "intro": r"\b(?:intro|intros|rintro)\b",
}


def prepare(root, source, folder):
    files = read(source)
    graph = hierarchy(dependency_map(files))
    panels = [*read(folder / "train.json"), *read(folder / "dev.json")]
    blocked = {x["module"] for x in panels}
    names = {x["name"].split(".")[-1] for x in panels}
    previous = {r["key"]: r for r in read(root / "branch24/training.json")}
    rows = []
    for m in sorted({r["module"] for r in previous.values()} - blocked):
        if m not in graph or set(graph[m]) & blocked:
            continue
        SealGuard().assert_allowed_task("", path(m), "dev_train")
        for task in rs.extract_tactic_theorems_from_source(path(m), files[path(m)], split="dev_train"):
            if task.task_id not in previous or task.decl_name.split(".")[-1] in names:
                continue
            row = previous[task.task_id]
            if row["header"] != signature(task) or row["module"] != m:
                raise ValueError("Mismatched source")
            text = clean_actions(task.ground_truth_tactics)
            labels = [name for name, regex in TOKENS.items() if re.search(regex, text, flags=re.MULTILINE)]
            rows.append(
                {
                    "key": task.task_id,
                    "module": m,
                    "name": row["name"],
                    "header": row["header"],
                    "tags": labels,
                }
            )
    save(folder / "imitation.json", rows)
    print(len(rows), len({r["module"] for r in rows}), Counter(t for r in rows for t in r["tags"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("root", "source", "folder"):
        p.add_argument(key, type=Path)
    prepare(**vars(p.parse_args()))

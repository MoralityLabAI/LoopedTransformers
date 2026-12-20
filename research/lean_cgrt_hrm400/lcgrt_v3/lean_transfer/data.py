"""Extract only local declaration signatures and separate reference-mention labels."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from lcgrt_v3.lean_guidance.split import save
from lcgrt_v3.lean_hybrid.corpus import clean_actions, path
from lcgrt_v3.lean_mesh.context import Problem, rs
from lcgrt_v3.lean_mesh.policy import SAFE
from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.lean_router.actions import context
from lcgrt_v3.lean_router.split import SIMPLE, read
from lcgrt_v3.leandojo_gym.bridge import AntiCheatFilter

from .panel import partition

START = re.compile(r"^(?:noncomputable\s+)?(lemma|theorem|def|abbrev)\s+([^\s({[:]+)\s", re.MULTILINE)
WORD = re.compile(r"[\w']+(?:\.[\w']+)*")
PARENT = re.compile(r"^end RouterParent\d+\s*$", re.MULTILINE)


def heads(before, target):
    # Ignore the inlined parent sections. Read no subsequent declarations.
    before = PARENT.split(before)[-1]
    matches = list(START.finditer(before))
    seen = set()
    items = []
    for i in reversed(range(len(matches))):
        m = matches[i]
        kind, name = m.groups()
        if name in seen or not SAFE.fullmatch(name) or name == target or len(name) > 240:
            continue
        seen.add(name)
        if AntiCheatFilter.violation(name):
            continue
        end = matches[i + 1].start() if i + 1 < len(matches) else len(before)
        # Stop at the first assignment even for a named argument. A truncated signature is permissible.
        text = before[m.end() : min(end, m.end() + 1800)]
        text = re.split(r":=|\bwhere\b|--|/-|\n(?=\S)", text, maxsplit=1)[0]
        statement = " ".join(text.split())
        if not statement or re.search(r"\bby\b", statement):
            continue
        items.append({"name": name, "kind": kind, "signature": statement})
    return items


def query(p):
    if p.prefix.startswith("import Mathlib\n"):
        prior = context(p)
    else:
        prior = "\n".join(p.prefix.splitlines()[: p.line - 1])
    return {
        "key": p.key,
        "module": p.module,
        "name": p.name,
        "header": p.header,
        "candidates": heads(prior, p.name),
    }


def mentions(row, text):
    # Exact tokens or an unambiguous unqualified suffix. These are syntactic references, not dependencies.
    tokens = set(WORD.findall(text))
    names = [c["name"] for c in row["candidates"]]
    tails = Counter(name.split(".")[-1] for name in names)
    return [
        n
        for n in names
        if n in tokens
        or (tails[n.split(".")[-1]] == 1 and len(n.split(".")[-1]) >= 3 and n.split(".")[-1] in tokens)
    ]


def examples(files, modules, tag):
    for module in sorted(modules):
        tasks = rs.extract_tactic_theorems_from_source(
            path(module), files[path(module)], split="dev_train" if tag == "fit" else "dev_val"
        )
        for t in tasks:
            if not t.prefix_code.rstrip().endswith(":= by"):
                continue
            p = Problem.from_task(t)
            if SIMPLE.match(p.header) and len(p.header) <= 1500 and p.header.count(":= by") == 1:
                row = query(p)
                if row["candidates"]:
                    yield row, t


def dump(stream, row):
    print(json.dumps(row, ensure_ascii=False, separators=(",", ":")), file=stream)


def read_lines(f):
    return [json.loads(ln) for ln in f.read_bytes().splitlines()]


def build(root, source, folder):
    meta = read(folder / "split.json")
    if sha(source) != meta["source"]:
        raise ValueError("Different development source")
    files = read(source)
    _, _, train, new, _ = partition(root, files)
    if sorted(train) != meta["fit"] or sorted(new) != meta["new"] or new & train:
        raise ValueError("Incorrect partition")
    record = {}
    existing = set()
    for tag, pool in (("fit", train), ("queries", new)):
        count = 0
        total = 0
        modules = set()
        with (folder / (tag + ".jsonl")).open("x", encoding="utf8", newline="\n") as stream:
            for row, t in examples(files, pool, tag):
                if row["key"] in existing:
                    raise ValueError("Duplicate declaration")
                existing.add(row["key"])
                if tag == "fit":
                    row["labels"] = mentions(row, clean_actions(t.ground_truth_tactics))
                    total += len(row["labels"])
                dump(stream, row)
                modules.add(row["module"])
                count += 1
        record[tag] = {"rows": count, "modules": len(modules), "sha256": sha(folder / (tag + ".jsonl"))}
        print(tag, record[tag], "training mentions" if tag == "fit" else "withheld", total, flush=True)
    save(folder / "corpus.json", record)


def reveal(source, folder):
    meta = read(folder / "split.json")
    freeze = read(folder / "freeze.json")
    if sha(source) != meta["source"] or any(sha(folder / k) != s for k, s in freeze["files"].items()):
        raise ValueError("Predictions must be frozen before scoring")
    queries = read_lines(folder / "queries.jsonl")
    with (folder / "labels.jsonl").open("x", encoding="utf8", newline="\n") as stream:
        for expected, (row, t) in zip(queries, examples(read(source), meta["new"], "queries"), strict=True):
            if expected != row:
                raise ValueError("Changed query at readout")
            dump(stream, {"key": row["key"], "labels": mentions(row, clean_actions(t.ground_truth_tactics))})


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    for k in ("root", "source", "folder"):
        a.add_argument(k, type=Path)
    args = a.parse_args()
    build(**vars(args))

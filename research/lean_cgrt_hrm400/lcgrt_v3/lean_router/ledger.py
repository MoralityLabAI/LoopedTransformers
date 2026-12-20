"""Bind traces to the precise source, actions, environment variant and axiom reports."""

import argparse
import json
import re
from pathlib import Path

from lcgrt_v3.lean_guidance.split import digest, save
from lcgrt_v3.lean_mesh.search import source_for

from .actions import MODES, fix_scope, request
from .collect import load
from .split import read

AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})


def axiom_check(name, message):
    if message.startswith("error "):
        return None
    match = re.fullmatch(
        r"'([^']+(?:'[^ ]*)*)' (?:does not depend on any axioms|depends on axioms: \[([^]]+)\])",
        " ".join(message.split()),
    )
    if not match:
        raise ValueError(f"Invalid Lean response {message[:90]!r}")
    short = name.removeprefix("_root_.")
    if match[1] != short and (name.startswith("_root_.") or not match[1].endswith("." + short)):
        raise ValueError(f"Wrong axiom target {match[1]} for {name}")
    axioms = [] if match[2] is None else match[2].split(", ")
    if not set(axioms) <= AXIOMS:
        raise ValueError(f"Unexpected axioms {axioms}")
    return axioms


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def verify(p, packet, record, tag):
    batch, scripts, reduced = request(p, packet)
    if (
        record["key"] == batch["key"]
        and record.get("kind") == "watchdog"
        and tag == "train"
        and (not record["results"] and record["error"] == "timeout" and record["lean"] is None)
    ):
        return {
            "key": p.key,
            "root": p.module,
            "tag": tag,
            "name": p.name,
            "sha256": digest(p.prefix),
            "reduced": False,
            "context_ns": record["context_ns"],
            "context_error": "timeout",
            "menu": list(scripts),
            "results": {},
        }
    if record["key"] != batch["key"] or record["lean"] != "4.33.1" or type(record["reduced"]) is not bool:
        raise ValueError("Mismatched compiler receipt")
    live = reduced if record["reduced"] else p
    if live is None:
        raise ValueError("No reduced context")
    row = {
        "key": p.key,
        "root": p.module,
        "tag": tag,
        "name": p.name,
        "sha256": digest(live.prefix),
        "reduced": record["reduced"],
        "context_ns": record["context_ns"],
        "context_error": record["error"],
        "menu": list(scripts),
        "results": {},
    }
    if record["error"]:
        if record["results"] or not record["error"].startswith("error "):
            raise ValueError("Bad context failure")
        return row
    for (worker, script), (message, ns) in zip(scripts.items(), record["results"], strict=True):
        if worker not in MODES or type(ns) is not int or ns < 0:
            raise ValueError("Invalid action statistics")
        axioms = axiom_check(p.name, message)
        row["results"][worker] = {
            "passed": axioms is not None,
            "axioms": axioms,
            "ns": ns,
            "script": script,
            "sha256": digest(source_for(live, [script])),
        }
    return row


def patched(folder, tag, receipts):
    """Support the original run plus the source-identical command-boundary corrections."""
    if not (folder / "rechecked.jsonl").exists():
        return receipts
    # The repairs file follows shard order. Never load evaluation results during training.
    raw = []
    for i in [0, 1] if tag == "train" else [2]:
        raw.extend(lines(folder / f"jobs{i}.jsonl"))
    updated = []
    with (folder / "rechecked.jsonl").open(encoding="utf8") as stream:
        if tag == "dev":
            for i in (0, 1):
                for original in lines(folder / f"jobs{i}.jsonl"):
                    if fix_scope(original) != original:
                        next(stream)
        for original, res in zip(raw, receipts, strict=True):
            if original["key"] != res["key"]:
                raise ValueError("Wrong initial attempt")
            corrected = fix_scope(original)
            if corrected != original:
                if not res["error"] or res["results"]:
                    raise ValueError("Unexpected prior proof on incomplete context")
                res = json.loads(next(stream))
                if res["key"] != corrected["key"]:
                    raise ValueError("Wrong correction")
            updated.append(res)
        if tag == "dev" and stream.read().strip():
            raise ValueError("Surplus correction")
    return updated


def read_rows(root, folder, tag):
    jobs = load(root, folder, tag)
    receipts = []
    for i in [0, 1] if tag == "train" else [2]:
        receipts.extend(lines(folder / f"trace{i}.jsonl"))
        if (folder / f"timeout{i}.jsonl").is_file():
            receipts.extend(lines(folder / f"timeout{i}.jsonl"))
            receipts.extend(lines(folder / f"resumed{i}.jsonl"))
    receipts = patched(folder, tag, receipts)
    rows = [verify(p, packet, rec, tag) for (p, packet), rec in zip(jobs, receipts, strict=True)]
    if len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Duplicate tasks")
    print(
        tag,
        "cases",
        len(rows),
        "loaded",
        sum(not r["context_error"] for r in rows),
        "hits",
        sum(any(x["passed"] for x in r["results"].values()) for r in rows),
    )
    print({w: sum(r["results"].get(w, {}).get("passed", False) for r in rows) for w in MODES})
    return rows


def main(folder, root, tag, check=False):
    rows = read_rows(root, folder, tag)
    f = folder / (tag + ".ledger.json")
    if check:
        if read(f) != rows:
            raise ValueError("Ledger mismatch")
    else:
        save(f, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("root", "folder"):
        parser.add_argument(key, type=Path)
    parser.add_argument("tag", choices=["train", "dev"])
    parser.add_argument("--check", action="store_true")
    main(**vars(parser.parse_args()))

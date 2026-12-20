"""Enumerate all hint subsets on selected training examples or the separate post-hoc panel."""

import argparse
import json
from itertools import combinations
from pathlib import Path

from lcgrt_v3.lean_guidance.split import problems, save
from lcgrt_v3.lean_mesh.search import source_for

from .actions import bind, context, scripts
from .ledger import axiom_check, lines
from .split import read


def subsets(task, packet, worker):
    full = scripts(task, packet)[worker]
    op, block = full.split(" [", 1)
    hints = block.removesuffix("]").split(", ")
    if len(hints) != 3 or worker not in ("typed", "typed_elim"):
        raise ValueError("Expected three retrieved hints")
    choices = []
    attempts = []
    for k in range(4):
        for names in combinations(hints, k):
            script = op + (" [" + ", ".join(names) + "]" if names else "")
            choices.append({"names": list(names), "script": script})
            src = source_for(task, [script])
            attempts.append(src.removeprefix("import Mathlib\n" + context(task)))
    return bind({"context": context(task), "reduced": None, "attempts": attempts}, task.key), choices


def generate(folder, dev=False):
    if dev:
        tasks = problems(folder / "dev.json")
        by_key = {e["key"]: e["info"]["packet"] for e in lines(folder / "dev.mcp.jsonl")}
        for row in read(folder / "dev.ledger.json"):
            winners = {w for w, result in row["results"].items() if result["passed"]}
            if "typed" in winners and not winners - {"typed", "typed_elim", "blend"}:
                p = tasks[row["key"]]
                if row["reduced"]:
                    raise ValueError("Require original context")
                job, options = subsets(p, by_key[p.key], "typed")
                yield p, job, options
        return
    tasks = problems(folder / "train.json")
    mcp = lines(folder / "train.mcp.jsonl")
    for entry in mcp[:110]:
        p = tasks[entry["key"]]
        if p.name in ("monomialBasis_apply", "isUnit_one_add_X"):
            mode = "typed_elim" if p.name == "monomialBasis_apply" else "typed"
            job, choices = subsets(p, entry["info"]["packet"], mode)
            yield p, job, choices


def audit(folder, result, check=False, dev=False):
    pairs = list(generate(folder, dev))
    if [job for _, job, _ in pairs] != lines(result / "inputs.jsonl") or not pairs:
        raise ValueError("Wrong ablation inputs")
    outputs = []
    for (p, job, choices), r in zip(pairs, lines(result / "lean.jsonl"), strict=True):
        if r["key"] != job["key"] or r["error"] or r["reduced"] or r["lean"] != "4.33.1":
            raise ValueError("Ablation context failed")
        for opt, (msg, _) in zip(choices, r["results"], strict=True):
            opt["passed"] = axiom_check(p.name, msg) is not None
        successful = [opt for opt in choices if opt["passed"]]
        if not choices[-1]["passed"]:
            raise ValueError("Original successful proof failed")
        code = source_for(p, [successful[0]["script"]])
        dest = result / ((p.key if dev else p.name) + ".lean")
        if check:
            if dest.read_bytes() != code.encode():
                raise ValueError("Wrong minimized proof")
        else:
            dest.write_bytes(code.encode())
        outputs.append({"key": p.key, "name": p.name, "variants": choices})
        print(p.name, successful[0], len(successful))
    if check:
        if read(result / "results.json") != outputs:
            raise ValueError("Wrong ablation table")
    else:
        save(result / "results.json", outputs)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("folder", type=Path)
    a.add_argument("result", type=Path)
    a.add_argument("step", choices=["prepare", "score", "check"])
    a.add_argument("--dev", action="store_true")
    args = a.parse_args()
    if args.step == "prepare":
        args.result.mkdir(exist_ok=False)
        with (args.result / "inputs.jsonl").open("x", encoding="utf8", newline="\n") as f:
            for _, job, _ in generate(args.folder, args.dev):
                print(json.dumps(job, ensure_ascii=False), file=f)
    else:
        audit(args.folder, args.result, args.step == "check", args.dev)

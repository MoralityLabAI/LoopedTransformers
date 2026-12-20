"""Run paired procedural comparisons, then replay against exact Lean-checked source."""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

from .corpus import (
    BUDGET,
    MODES,
    SEED,
    TRAIN,
    N,
    block,
    digest,
    examples,
    require_check,
    save,
    training_source,
)
from .logic import compile_prefix
from .search import solve


def generate(folder, verify=False):
    import torch

    from .rank import TRAINED, load

    torch.set_num_threads(2)
    settings = json.loads((folder / "settings.json").read_bytes())
    if settings != {"seed": SEED, "train": TRAIN, "per_family": N, "budget": BUDGET, "modes": list(MODES)}:
        raise ValueError("Settings changed")
    receipt = require_check(folder, "train", training_source())
    meta = json.loads((folder / "fit.json").read_bytes())
    if meta["source"] != receipt["sha256"]:
        raise ValueError("Mismatched training source")
    models = {m: load(folder, m) for m in TRAINED}
    rows = []
    blocks = ["import Init\nset_option linter.unusedVariables false\n\n"]
    prev = json.loads((folder / "runs.json").read_bytes()) if verify else []
    train = {src.split(" ", 2)[2] for _, src in examples(True)}
    seen = set()
    for k, (family, src) in enumerate(examples(False)):
        tail = src.split(" ", 2)[2]
        if tail in train or tail in seen:
            raise ValueError("Repeated statement")
        seen.add(tail)
        name = src.split()[1]
        g = compile_prefix(src)
        row = {"name": name, "source": digest(src), "family": family, "edges": len(g.edges), "runs": {}}
        variants = {}
        offset = k % len(MODES)
        for mode in MODES[offset:] + MODES[:offset]:
            t = perf_counter_ns()
            r = solve(g, mode, BUDGET, models.get(mode))
            elapsed = perf_counter_ns() - t
            if r["proof"]:
                lines = tuple(r["proof"])
                if lines not in variants:
                    n = f"{name}_w{len(variants)}"
                    variants[lines] = n
                    blocks.append(block(src.replace(name, n, 1), lines))
                witness = variants[lines]
            else:
                witness = None
            row["runs"][mode] = dict(
                **r, witness=witness, ns=prev[k]["runs"][mode]["ns"] if verify else elapsed
            )
        rows.append(row)
    source = "".join(blocks)
    if verify:
        if rows != prev:
            raise ValueError("Decision replay mismatch")
        receipt = require_check(folder, "eval", source)
        summarize(rows, folder, receipt)
    else:
        (folder / "eval.lean").write_bytes(source.encode())
        save(folder / "runs.json", rows)
        print("unique programs", len(blocks) - 1)


def summarize(rows, folder, receipt):
    names = set(receipt["axiom_free"])
    stats = {}
    for mode in MODES:
        runs = [row["runs"][mode] for row in rows]
        if any(bool(r["proof"]) != (r["witness"] in names) for r in runs):
            raise ValueError("Unverified trial")
        stats[mode] = {
            "solved": sum(bool(r["proof"]) for r in runs),
            "steps": sum(len(r["steps"]) for r in runs),
            "retained": sum(len(r["proof"]) for r in runs),
            "wall_ms": round(sum(r["ns"] for r in runs) / 1e6, 2),
            "by_family": dict(Counter(row["family"] for row in rows if row["runs"][mode]["proof"])),
        }
        print(mode, stats[mode])
    save(
        folder / "totals.json",
        {"cases": len(rows), "programs": len(names), "stats": stats, "source": receipt["sha256"]},
    )
    pairs = []
    for row in rows:
        pairs.append(
            {
                "case_id": row["name"],
                "root_id": row["family"],
                "candidate_correct": int(bool(row["runs"]["loop"]["proof"])),
                "control_correct": int(bool(row["runs"]["mlp"]["proof"])),
            }
        )
    (folder / "paired.jsonl").write_bytes("".join(json.dumps(x) + "\n" for x in pairs).encode())
    save(
        folder / "scope.json",
        {
            "schema_version": 1,
            "experiment_id": "lean-chain-v1",
            "target_population": "Procedural Lean statements across four templates, one seed, eight forward steps",
            "evaluation_mode": "sampled",
            "alpha": "0.05",
            "minimum_effect": "0.05",
            "planned_comparisons": 1,
            "hypothesis_preregistered": False,
            "sealed_readout": False,
            "clusters_independent": False,
            "exchangeable_pair_labels": False,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--verify", action="store_true")
    generate(**vars(p.parse_args()))

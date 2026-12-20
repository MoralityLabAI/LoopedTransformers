"""Paired replay of frozen schedules over isolated compiler outcomes."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

from lcgrt_v3.lean_guidance.split import digest, problems, save
from lcgrt_v3.lean_hybrid.recover import sliced
from lcgrt_v3.lean_mesh.search import source_for

from .policy import BUDGET, POLICIES, generate
from .split import read


def rollout(row, order):
    if not 0 < len(order) <= BUDGET or len(set(order)) != len(order) or set(order) - set(row["menu"]):
        raise ValueError("Invalid order")
    used = []
    winner = None
    if not row["context_error"]:
        for w in order:
            used.append(w)
            if row["results"][w]["passed"]:
                winner = w
                break
    return {"attempts": used, "winner": winner, "ns": sum(row["results"][w]["ns"] for w in used)}


def score(folder, weights, root):
    frozen = read(folder / "predictions.json")
    if frozen != generate(folder, weights):
        raise ValueError("Prediction replay mismatch")
    from .ballot import combine, verify

    votes = verify(root, folder, folder / "controller")
    truth = read(folder / "dev.ledger.json")
    tasks = problems(folder / "dev.json")
    if list(tasks) != [r["key"] for r in truth] or list(tasks) != list(frozen["orders"]):
        raise ValueError("Unpaired panel")
    paired = []
    stats = {}
    details = {}
    proofs = {}
    for row in truth:
        key = row["key"]
        p = tasks[key]
        if row["reduced"]:
            p = sliced(p)[0]
        if row["sha256"] != digest(p.prefix) or row["root"] != p.module:
            raise ValueError("Inconsistent statement")
        orders = frozen["orders"][key]
        other = combine(row["menu"], orders["loop"], votes[key]["choices"])
        data = {mode: rollout(row, order) for mode, order in {**orders, **other}.items()}
        for mode in ("controller", "cascade"):
            used = data[mode]["attempts"]
            ask = len(used) >= (1 if mode == "controller" else 3)
            data[mode]["tokens"] = votes[key]["usage"]["total_tokens"] if ask else 0
        for w, res in row["results"].items():
            if res["passed"]:
                src = source_for(p, [res["script"]])
                if res["sha256"] != digest(src):
                    raise ValueError("Wrong Lean file")
                proofs[key + "-" + w] = src
        details[key] = data
        paired.append(
            {
                "case_id": key,
                "root_id": p.module,
                "candidate_correct": int(bool(data["loop"]["winner"])),
                "control_correct": int(bool(data["single"]["winner"])),
            }
        )
    for mode in (*POLICIES, "controller", "cascade"):
        runs = [d[mode] for d in details.values()]
        stats[mode] = {
            "solved_at_k": [
                sum(bool(r["winner"]) and len(r["attempts"]) <= k for r in runs) for k in range(1, BUDGET + 1)
            ],
            "attempts": sum(len(r["attempts"]) for r in runs),
            "calls": sum(r.get("tokens", 0) > 0 for r in runs),
            "tokens": sum(r.get("tokens", 0) for r in runs),
            "replay_s": sum(r["ns"] for r in runs) / 1e9,
            "median_s": median(r["ns"] for r in runs) / 1e9,
            "winners": dict(Counter(r["winner"] for r in runs if r["winner"])),
        }
    ceilings = {
        "any": lambda w: True,
        "generic": lambda w: (
            w in {"simp", "grind", "aesop", "rfl", "elim", "ext", "ring", "omega", "continuity"}
        ),
        "without_mcp": lambda w: w not in {"typed", "typed_elim", "blend"},
    }
    upper = {
        k: sum(any(r["passed"] and keep(w) for w, r in row["results"].items()) for row in truth)
        for k, keep in ceilings.items()
    }
    result = {
        "n": len(truth),
        "modules": len({p.module for p in tasks.values()}),
        "workers": stats,
        "oracle": upper,
        "reduced": sum(r["reduced"] for r in truth),
        "context_failures": sum(bool(r["context_error"]) for r in truth),
        "context_s": sum(r["context_ns"] for r in truth) / 1e9,
        "checked_witnesses": len(proofs),
    }
    return result, details, paired, proofs


def run(root, folder, weights, out, check=False):
    summary, runs, pairs, proofs = score(folder, weights, root)
    docs = {
        "totals.json": summary,
        "rollouts.json": runs,
        "scope.json": {
            "schema_version": 1,
            "experiment_id": "lean-router-v1",
            "target_population": "Unsealed Desingularization development statements in new modules, up to three attempts",
            "evaluation_mode": "sampled",
            "alpha": "0.05",
            "minimum_effect": "0.05",
            "planned_comparisons": 6,
            "hypothesis_preregistered": False,
            "sealed_readout": False,
            "clusters_independent": False,
            "exchangeable_pair_labels": False,
        },
    }
    blob = "".join(json.dumps(p) + "\n" for p in pairs).encode()
    if check:
        if (
            any(read(out / name) != val for name, val in docs.items())
            or (out / "paired.jsonl").read_bytes() != blob
        ):
            raise ValueError("Summary mismatch")
        if {p.stem: p.read_bytes() for p in (out / "proofs").glob("*.lean")} != {
            k: v.encode() for k, v in proofs.items()
        }:
            raise ValueError("Witness mismatch")
    else:
        out.mkdir(parents=True, exist_ok=False)
        (out / "proofs").mkdir()
        for name, val in docs.items():
            save(out / name, val)
        (out / "paired.jsonl").write_bytes(blob)
        for name, src in proofs.items():
            (out / "proofs" / (name + ".lean")).write_bytes(src.encode())
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("root", "folder", "weights", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--check", action="store_true")
    run(**vars(parser.parse_args()))

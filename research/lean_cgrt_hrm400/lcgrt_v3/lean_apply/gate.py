"""Descriptive paired checks with module clusters using the repository FSI-01 bridge."""

import argparse
import json
from pathlib import Path

from lcgrt_v3.lean_guidance.split import digest, save
from lcgrt_v3.lean_router.split import read

COMPARISONS = (
    ("choice", "graph", "greedy"),
    ("choice", "graph", "single"),
    ("choice", "graph", "two_state"),
    ("choice", "greedy", "order"),
    ("proof", "graph", "strict"),
    ("proof", "graph", "greedy"),
    ("proof", "graph", "basic"),
    ("proof", "graph_mix", "classical"),
)


def run(folder, check=False):
    from research_gym.scripts.evalmath_fsi_gate import score

    datasets = {
        "choice": [c for c in read(folder / "arguments.json")["cases"] if c["multi"] and not c["duplicate"]],
        "proof": read(folder / "proofs.json")["panel"],
    }
    for kind, a, b in COMPARISONS:

        def hit(r, mode, kind=kind):
            if kind == "choice":
                return r["scores"][mode]
            return int(bool(r["runs"][mode]["winner"]))

        name = kind + "-" + a + "-vs-" + b
        rows = [
            {
                "case_id": digest(r["key"]),
                "root_id": r["module"],
                "candidate_correct": hit(r, a),
                "control_correct": hit(r, b),
            }
            for r in datasets[kind]
        ]
        dest = folder / "evidence" / name
        scope = {
            "schema_version": 1,
            "experiment_id": name,
            "target_population": "Unsealed local argument lists with at least two choices"
            if kind == "choice"
            else "Selected unsealed direct-term statements with at most three proof attempts",
            "evaluation_mode": "sampled",
            "alpha": "0.05",
            "minimum_effect": "0.05",
            "planned_comparisons": len(COMPARISONS),
            "hypothesis_preregistered": False,
            "sealed_readout": False,
            "clusters_independent": False,
            "exchangeable_pair_labels": False,
        }
        raw = "".join(json.dumps(r) + "\n" for r in rows).encode()
        if check:
            if read(dest / "scope.json") != scope or (dest / "paired.jsonl").read_bytes() != raw:
                raise ValueError("Changed paired evidence")
        else:
            dest.mkdir(exist_ok=False, parents=True)
            save(dest / "scope.json", scope)
            (dest / "paired.jsonl").write_bytes(raw)
        result = score(dest / "paired.jsonl", dest / "scope.json")
        if check:
            if read(dest / "report.json") != result:
                raise ValueError("Changed gate")
        else:
            save(dest / "report.json", result)
        print(name, result["candidate_only"], result["baseline_only"], result["verdict"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--check", action="store_true")
    run(**vars(ap.parse_args()))

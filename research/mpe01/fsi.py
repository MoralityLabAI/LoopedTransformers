"""Run the repository's FSI-01 bridge on archived MPE-01 paired correctness."""

import argparse
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .tasks import TASKS, digest, is_deeper, split_cases


def _write(path, data):
    path.write_bytes(data.encode("utf-8"))


def _binary_results(rows, task, arm, rate, seeds, count):
    results = [
        (r["seed"], r["within_horizon"]["clean"]["4"]["correctness"])
        for r in rows if (r["task"], r["arm"], r["lr"]) == (task, arm, rate)
    ]
    if sorted(seed for seed, _ in results) != sorted(seeds):
        raise ValueError(f"incomplete or duplicate pairing for {task}/{arm}")
    if any(len(bits) != count or set(bits) - {"0", "1"} for _, bits in results):
        raise ValueError(f"invalid archived correctness vector for {task}/{arm}")
    return dict(results)


def audit(archive):
    from research_gym.scripts.evalmath_fsi_gate import score

    protocol = json.loads((archive / "protocol.json").read_bytes())
    selection = json.loads((archive / "selection.json").read_bytes())
    orders = json.loads((archive / "case-order.json").read_bytes())
    with gzip.open(archive / "confirmation.jsonl.gz", "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    seeds = protocol["seeds"]
    output = {}
    with TemporaryDirectory(prefix="mpe01-fsi-") as temporary:
        source = Path(temporary) / "correctness.jsonl"
        registration = Path(temporary) / "manifest.json"
        for task in TASKS:
            roster = split_cases(task)["confirm"]
            frozen = protocol["splits"][task]["confirm"]["sha256"]
            if digest([(c.id, c.root, c.operation) for c in roster]) != frozen:
                raise ValueError(f"frozen confirmation roster changed for {task}")
            cases = [c for c in roster if not is_deeper(c)]
            if [c.id for c in cases] != orders[task]["ordinary_horizon"]:
                raise ValueError(f"archived case order changed for {task}")
            chosen = selection[task]
            candidate = _binary_results(rows, task, "correct", chosen["correct"], seeds, len(cases))
            control = _binary_results(rows, task, "ordinary", chosen["ordinary"], seeds, len(cases))
            spec = {
                "schema_version": 1,
                "experiment_id": f"MPE-01-{task}-root-readout",
                "target_population": "Frozen, within-horizon confirmation roots under the five fitted seed pairs",
                "evaluation_mode": "sampled",
                "alpha": "0.05",
                "minimum_effect": "0.05",
                "planned_comparisons": len(TASKS),
                "hypothesis_preregistered": False,
                "sealed_readout": False,
                "clusters_independent": False,
                "exchangeable_pair_labels": False,
            }
            _write(registration, json.dumps(spec, sort_keys=True) + "\n")
            receipts = [
                {
                    "case_id": f"{case.id}:{seed}", "root_id": case.root,
                    "candidate_correct": int(candidate[seed][i]), "control_correct": int(control[seed][i]),
                }
                for seed in seeds for i, case in enumerate(cases)
            ]
            _write(source, "".join(json.dumps(row, sort_keys=True) + "\n" for row in receipts))
            output[task] = {"manifest": spec, "rates": chosen, "seeds": seeds, "bridge": score(source, registration)}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Directory containing the published qualification archive")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    _write(args.output, json.dumps(audit(args.archive), indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

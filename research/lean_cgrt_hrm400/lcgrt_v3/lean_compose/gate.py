"""Post-hoc paired evidence with the source module as the clustering unit."""

import argparse
import json
from pathlib import Path

from lcgrt_v3.lean_guidance.split import save
from lcgrt_v3.lean_router.split import read


def pairs(directory, check=False):
    panel = read(directory / "dev.json")["panel"]
    scope = {
        "schema_version": 1,
        "experiment_id": "lean-compose-development",
        "target_population": "Unsealed development statements used to design rules, up to 3 attempts",
        "evaluation_mode": "sampled",
        "alpha": "0.05",
        "minimum_effect": "0.05",
        "planned_comparisons": 9,
        "hypothesis_preregistered": False,
        "sealed_readout": False,
        "clusters_independent": False,
        "exchangeable_pair_labels": False,
    }
    records = [
        {
            "case_id": r["key"],
            "root_id": r["module"],
            "candidate_correct": int(bool(r["runs"]["mesh+rules"]["winner"])),
            "control_correct": int(bool(r["runs"]["mesh"]["winner"])),
        }
        for r in panel
    ]
    blob = "".join(json.dumps(r) + "\n" for r in records).encode()
    if check:
        if read(directory / "scope.json") != scope or (directory / "paired.jsonl").read_bytes() != blob:
            raise ValueError("Wrong paired data")
    else:
        save(directory / "scope.json", scope)
        with (directory / "paired.jsonl").open("xb") as stream:
            stream.write(blob)


def gate(directory, check=False):
    from research_gym.scripts.evalmath_fsi_gate import score

    pairs(directory, check)
    report = score(directory / "paired.jsonl", directory / "scope.json")
    if check:
        if read(directory / "fsi.json") != report:
            raise ValueError("Changed gate result")
    else:
        save(directory / "fsi.json", report)
    print(report["verdict"], report["candidate_only"], report["baseline_only"])


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("directory", type=Path)
    a.add_argument("--check", action="store_true")
    gate(**vars(a.parse_args()))

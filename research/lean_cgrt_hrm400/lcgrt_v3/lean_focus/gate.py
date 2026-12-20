"""Paired FSI-01 records at the topic level. This is unsealed development data."""

import argparse
from pathlib import Path

from lcgrt_v3.lean_router.split import read

from .kernel import digest, encode
from .trial import same


def compute(root, verify=False):
    from research_gym.scripts.evalmath_fsi_gate import score

    folder = root / "focus"
    spec = read(folder / "plan.json")
    totals = read(folder / "summary.json")
    for a, b in spec["comparisons"]:
        pairs = [
            {
                "case_id": digest(t["key"]),
                "root_id": t["family"],
                "candidate_correct": int(t["key"] in totals[a]["closed"]),
                "control_correct": int(t["key"] in totals[b]["closed"]),
            }
            for t in spec["panel"]
        ]
        name = a + "-vs-" + b
        dest = folder / "evidence" / name
        if not verify:
            dest.mkdir(exist_ok=False, parents=True)
        meta = {
            "schema_version": 1,
            "experiment_id": "lean-focus-" + name,
            "target_population": "Constructed development statements in selected mathematical topics",
            "evaluation_mode": "sampled",
            "alpha": str(spec["alpha"]),
            "minimum_effect": str(spec["minimum_effect"]),
            "planned_comparisons": len(spec["comparisons"]),
            "hypothesis_preregistered": False,
            "sealed_readout": False,
            "clusters_independent": False,
            "exchangeable_pair_labels": False,
        }
        same(dest / "scope.json", meta, verify)
        data = "".join(encode(x) + "\n" for x in pairs).encode()
        path = dest / "pairs.jsonl"
        if not verify:
            with path.open("xb") as stream:
                stream.write(data)
        if path.read_bytes() != data:
            raise ValueError("Different pairs")
        report = score(path, dest / "scope.json")
        same(dest / "report.json", report, verify)
        print(name, report["candidate_only"], report["baseline_only"], report["verdict"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--verify", action="store_true")
    compute(**vars(ap.parse_args()))

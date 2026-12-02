"""Replay the repository FSI bridge for paired correctness on development roots."""

import csv
import gzip
import json
import runpy
import sys
import tempfile
from pathlib import Path


def main(evidence, bridge):
    score = runpy.run_path(str(bridge))["score"]
    specs = [
        ("SLM/compress/compute", "163", "dense", 3, "dense", 1, 36),
        ("SLM/compress/compute", "163", "bpd_keep", 3, "svd_keep", 3, 36),
        ("Sudoku/gaoxin492", "released", "dense", 16, "dense", 1, 4),
        ("Sudoku/yagizdevre", "released", "dense", 16, "dense", 1, 4),
    ]
    with gzip.open(evidence / "paired-observations.csv.gz", "rt") as f:
        choices = {(m, s) for m, s, *_ in specs}
        cases = {
            (
                r["checkpoint"],
                r["seed"],
                r["arm"],
                int(r["budget"]),
                r["root_sha256"],
            ): r
            for r in csv.DictReader(f)
            if (r["checkpoint"], r["seed"]) in choices
        }
    reports = []
    for model, seed, arm, d, control, base, count in specs:
        roots = sorted(
            root
            for (m, s, a, k, root) in cases
            if (m, s, a, k) == (model, seed, arm, d)
        )

        def tested(a, k):
            return int(cases[model, seed, a, k, root]["correct"])

        with tempfile.TemporaryDirectory() as tmp:
            reg = Path(tmp) / "development-spec.json"
            data = Path(tmp) / "development-cases.jsonl"
            declared = dict(
                schema_version=1,
                experiment_id=f"{model}/{seed}/{arm}{d}-{control}{base}",
                target_population="fresh procedural development roots conditional on this trained checkpoint",
                evaluation_mode="sampled",
                alpha="0.05",
                minimum_effect="0.10",
                planned_comparisons=count,
                hypothesis_preregistered=False,
                sealed_readout=False,
                clusters_independent=True,
                exchangeable_pair_labels=False,
                min_independent_clusters=20,
                bootstrap_resamples=2000,
                resample_seed=20261203,
            )
            reg.write_text(json.dumps(declared, sort_keys=True) + "\n")
            lines = []
            for root in roots:
                lines.append(
                    json.dumps(
                        dict(
                            case_id=root,
                            root_id=root,
                            candidate_correct=tested(arm, d),
                            control_correct=tested(control, base),
                        ),
                        sort_keys=True,
                    )
                )
            data.write_text("\n".join(lines) + "\n")
            reports.append(score(data, reg))
    (evidence / "finite-sample.json").write_text(json.dumps(reports, indent=1) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))

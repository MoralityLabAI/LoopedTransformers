"""Convert validation controls to EvalMath's model-root pilot input."""
import argparse
import json
from pathlib import Path
from statistics import mean

from .fixtures import registration


def pilot_input(rows):
    spec = registration()
    roots = []
    for seed in spec["seeds"]:
        controls = {key: mean(r["donor_exact"] for r in rows if r["seed"] == seed and r["control"] == key)
                    for key in ("pca", "shuffled", "rotation", "untouched")}
        roots.append(dict(unit_id=str(seed), paired_effect=str(controls["pca"]-controls["shuffled"]),
                          sham_effects=[str(controls[k]-controls["untouched"]) for k in ("shuffled", "rotation")]))
    return dict(schema_version=1, experiment_id="AKC-02-PCA-cross-model", independent_unit="model seed pair",
                alpha="0.05", scientific_min_effect="0.10", target_effect="0.20",
                measurement_resolution=str(max(1/r["n"] for r in rows)), sham_quantile="0.95",
                sham_confidence="0.95", planned_comparisons=1, confirm_units_planned=5,
                pilot_from_development_only=True, heldout_sealed=True, units_independent=True, pilot=roots)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("development", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.write_text(json.dumps(pilot_input(json.loads(args.development.read_bytes())), indent=2)+"\n")

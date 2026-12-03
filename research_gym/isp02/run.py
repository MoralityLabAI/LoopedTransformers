"""Run the bounded ISP-02 finite fixtures or inspect an external NPZ capture."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np

from .atlas import analyze, from_jacobians, load_products, save_products


def resource_cap():
    if platform.system() != "Linux":
        raise RuntimeError("CLI requires a Linux hard-cap wrapper; use the API inside your host resource wrapper")
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (1024**3, 1024**3))
    resource.setrlimit(resource.RLIMIT_CPU, (20, 20))


def fixtures():
    n = 16
    for name, exponent, broken in (("weak24", 24, False), ("broken", 24, True),
                                    ("input_rounding160", 160, False)):
        matrix = np.zeros((n, n))
        for i in range(n - 1):
            matrix[i + 1, i] = 2. ** (-exponent if (i + 1) % 4 == 0 else -1)
        if broken:
            matrix[8, 7] = 0
        yield name, matrix, np.eye(n)[0], n - 1, "frozen_jacobian", np.eye(n)[-1]
    # Analytic Jacobians of h -> tanh(Ah+b), along its actual finite trajectory.
    matrix = np.array([[.3, .8, 0], [0, .2, .9], [.1, 0, .4]])
    bias = np.array([.4, -.1, .2])
    state = np.array([.2, -.4, .7])
    jacobians = []
    for _ in range(7):
        state = np.tanh(matrix @ state + bias)
        jacobians.append((1 - state**2)[:, None] * matrix)
    yield "tanh_trajectory", np.asarray(jacobians), np.array([1., 0, 0]), 7, "trajectory_tangent", np.array([0., 0, 1.])
    yield "tanh_frozen_at_start", jacobians[0], np.array([1., 0, 0]), 7, "frozen_jacobian", np.array([0., 0, 1.])


def run(output: Path, capture: Path | None = None):
    output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    rows = []
    if capture is not None:
        products, metadata = load_products(capture)
        rows.append({"root_id": metadata["root_id"], "provenance": metadata,
                     "diagnostic": analyze(products), "input_sha256": hashlib.sha256(capture.read_bytes()).hexdigest()})
    else:
        for name, jacobians, source, steps, kind, target in fixtures():
            for precision in ("float32", "float64"):
                products = from_jacobians(jacobians, source, steps, kind=kind, precision=precision)
                provenance = {"root_id": "tanh" if name.startswith("tanh") else name,
                              "source": "public analytic ISP-02 fixture", "evidence_class": "synthetic diagnostic"}
                path = output / f"{name}_{precision}.npz"
                digest = save_products(path, products, provenance=provenance)
                reloaded, _ = load_products(path)
                assert np.array_equal(reloaded.raw, products.raw)
                rows.append({"case_id": f"{name}_{precision}", "root_id": provenance["root_id"],
                             "capture_sha256": digest,
                             "input_entries_rounded_to_zero": int(np.count_nonzero((jacobians != 0) & (jacobians.astype(precision) == 0))),
                             "diagnostic": analyze(products, readout=np.eye(source.size), target=target,
                                                   coefficient_bits=64)})
    import resource
    summary = {"experiment": "ISP-02", "evidence_class": "synthetic diagnostic" if capture is None else "external capture diagnostic",
               "unit": "declared analytic fixture root" if capture is None else "caller-declared capture root",
               "n_units": len({r["root_id"] for r in rows}), "n_cases": len(rows),
               "primary_contrast": "raw versus normalized tangent-column numerical rank",
               "physical_dose": "unit initial tangent; transported magnitudes retained in log2 scales",
               "scientific_variation_floor": None, "matched_sham_floor": "eight rank-matched random subspaces, descriptive only",
               "planned_comparisons": 10 if capture is None else 1, "actual_comparisons": len(rows),
               "estimated_resolution_power": "no population inference; public development fixtures",
               "readout_selection_exposure": "public analytic fixture targets; no sealed model data",
               "causal_controls": "random subspace diagnostics; no causal model intervention performed",
               "verdict": "development_only", "trained_checkpoint_evaluations": 0,
               "training_updates": 0, "hard_memory_bytes": resource.getrlimit(resource.RLIMIT_AS)[0],
               "hard_cpu_seconds": resource.getrlimit(resource.RLIMIT_CPU)[0],
               "elapsed_seconds": time.monotonic() - start,
               "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
               "source_file_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in sorted(Path(__file__).parent.glob("*.py"))},
               "cases": rows}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capture", type=Path)
    args = parser.parse_args()
    resource_cap()
    summary = run(args.output, args.capture)
    print(json.dumps({k: v for k, v in summary.items() if k != "cases"}, sort_keys=True))


if __name__ == "__main__":
    main()

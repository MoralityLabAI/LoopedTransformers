"""Bounded CPU pilot: learn a rewrite router from verified training records.

The student is a small linear softmax policy. A deterministic executor constructs
the chosen symbolic action. This measures routing on the synthetic gym. Every
arm receives the same number of parameter updates and training examples.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from .gym import FAMILIES, RULES, canonical, digest, make_tasks, oracle, rewrite, verify


def _features(task: dict) -> list[float]:
    counts = {name: 0 for name in ("zero", "identity", "transpose", "matmul", "add", "var")}

    def walk(expr):
        counts[expr["op"]] += 1
        for arg in expr.get("args", []):
            walk(arg)

    if "expression" in task:
        walk(task["expression"])
    return [1.0, *[min(counts[name], 2) / 2 for name in counts],
            float("contributions" in task), float("loops" in task), task["context_depth"] / 6]


def _action(task: dict, choice: int) -> dict:
    family = FAMILIES[choice]
    if family in RULES and "expression" in task:
        pending = [(task["expression"], [])]
        while pending:
            expr, path = pending.pop(0)
            try:
                rewrite(expr, family, [])
                return {"kind": "rewrite", "rule": family, "path": path}
            except ValueError:
                pending.extend((arg, [*path, i]) for i, arg in enumerate(expr.get("args", [])))
    if task["family"] == family and family not in RULES:
        return oracle(task)
    return {"kind": "unsupported", "predicted_family": family}


def pilot(*, seeds: tuple[int, ...] = (7, 19, 43, 67, 97), rounds: int = 30,
          batch_size: int = 10, count: int = 100) -> dict:
    import numpy as np

    if not 1 <= len(seeds) <= 20 or len(set(seeds)) != len(seeds):
        raise ValueError("one to twenty distinct initialization seeds required")
    if not 1 <= rounds <= 100 or not 1 <= batch_size <= 64 or not 10 <= count <= 200 or count % 5:
        raise ValueError("pilot exceeds frozen resource bounds")
    tasks = {split: make_tasks(split, count) for split in ("train", "dev", "test")}
    x = {split: np.asarray([_features(t) for t in group], dtype=np.float64) for split, group in tasks.items()}
    labels = {split: np.asarray([FAMILIES.index(t["family"]) for t in group]) for split, group in tasks.items()}
    for task in tasks["train"]:
        if not verify(task, oracle(task))["passed"]:
            raise ValueError("training oracle failed independent verification")
    family_rows = {i: np.flatnonzero(labels["train"] == i) for i in range(len(FAMILIES))}

    def probabilities(matrix, weights):
        logits = matrix @ weights
        logits -= logits.max(axis=1, keepdims=True)
        values = np.exp(logits)
        return values / values.sum(axis=1, keepdims=True)

    def score(split, weights):
        decisions = probabilities(x[split], weights).argmax(axis=1)
        outcomes = [{"root_id": task["root_id"], "family": task["family"],
                     "passed": verify(task, _action(task, int(choice)))["passed"]}
                    for task, choice in zip(tasks[split], decisions)]
        return {"success_rate": sum(row["passed"] for row in outcomes) / len(outcomes), "outcomes": outcomes}

    results = []
    for seed in seeds:
        initial = np.random.default_rng(seed).normal(0, 0.1, (x["train"].shape[1], len(FAMILIES)))
        for arm in ("fixed_uniform", "development_guided"):
            weights = initial.copy()
            rng = np.random.default_rng(seed + 1)
            before = score("test", weights)
            trace = []
            for step in range(rounds):
                dev_p = probabilities(x["dev"], weights)
                losses = -np.log(np.maximum(dev_p[np.arange(count), labels["dev"]], 1e-300))
                family_losses = [float(losses[labels["dev"] == f].mean()) for f in range(len(FAMILIES))]
                selected = int(np.argmax(family_losses)) if arm == "development_guided" else step % len(FAMILIES)
                indexes = rng.choice(family_rows[selected], size=batch_size, replace=True)
                p = probabilities(x["train"][indexes], weights)
                p[np.arange(batch_size), labels["train"][indexes]] -= 1
                weights -= 0.25 * (x["train"][indexes].T @ p / batch_size)
                trace.append({"round": step, "selected_family": FAMILIES[selected],
                              "development_losses": family_losses,
                              "training_root_ids": [tasks["train"][int(i)]["root_id"] for i in indexes]})
            results.append({"seed": seed, "arm": arm, "before_test": before,
                            "after_test": score("test", weights), "after_dev": score("dev", weights),
                            "updates": rounds, "training_examples": rounds * batch_size,
                            "parameters": int(weights.size), "weights_sha256": hashlib.sha256(weights.tobytes()).hexdigest(),
                            "trace": trace})
    paired = [{"seed": seed,
               "fixed": results[2 * i]["after_test"]["success_rate"],
               "adaptive": results[2 * i + 1]["after_test"]["success_rate"],
               "difference": results[2 * i + 1]["after_test"]["success_rate"] - results[2 * i]["after_test"]["success_rate"]}
              for i, seed in enumerate(seeds)]
    return {"schema": "catloop.continual.pilot.v1", "student": "numpy_linear_rewrite_router",
            "evidence_class": "public_synthetic_development_pilot", "baby_goblin_checkpoint_trained": False,
            "model_calls": 0, "count_per_split": count, "results": results, "paired": paired,
            "mean_adaptive_minus_fixed": float(np.mean([r["difference"] for r in paired])),
            "training_examples_per_arm": rounds * batch_size, "parameter_updates_per_arm": rounds,
            "split_manifest_sha256": digest(tasks), "test_used_for_selection": False,
            "scientific_scope": "Fixed synthetic task structures; final readout is public. No population or mechanism claim.",
            "evidence_contract": {"unit": "independent student initialization, conditional on shared fixture corpus",
                                  "n_units": len(seeds), "n_cases_per_arm": count,
                                  "primary_contrast": "final test verifier success, development-guided minus fixed",
                                  "physical_dose": {"updates": rounds, "examples_per_update": batch_size},
                                  "scientific_variation_floor": None, "matched_sham_floor": None,
                                  "planned_comparisons": 1, "actual_comparisons": 1,
                                  "estimated_resolution": "development pilot; prospective power not claimed",
                                  "readout_selection_exposure": "fixed public fixture test, excluded from acquisition",
                                  "causal_controls": "same initialization and update/example budget in paired arms",
                                  "verdict": "development_diagnostic", "provenance": "gym exact fixture verification"}}


def bounded_pilot(*, seeds: tuple[int, ...] = (7, 19, 43, 67, 97), rounds: int = 30,
                  batch_size: int = 10, count: int = 100) -> dict:
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    command = [sys.executable, "-m", "research.catloop.continual", "--worker", "--rounds", str(rounds),
               "--batch-size", str(batch_size), "--count", str(count), "--seeds", ",".join(map(str, seeds))]
    completed = subprocess.run(command, cwd=Path(__file__).resolve().parents[2], env=env,
                               capture_output=True, text=True, timeout=90, check=True)
    return json.loads(completed.stdout)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seeds", default="7,19,43,67,97")
    args = parser.parse_args(argv)
    options = {"seeds": tuple(int(s) for s in args.seeds.split(",")), "rounds": args.rounds,
               "batch_size": args.batch_size, "count": args.count}
    if args.worker:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
        resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
        result = pilot(**options)
        result["resource_limits"] = {"address_space_bytes": 2 * 1024**3, "cpu_seconds": 60,
                                     "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
        print(canonical(result))
        return 0
    if args.out is None:
        parser.error("--out is required")
    result = bounded_pilot(**options)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "pilot.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(canonical({k: v for k, v in result.items() if k != "results"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Execute one registered BPD gym under the native direct-answer contract."""

from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .native_contract import file_hash, object_hash, render_markdown, summarize_native
from .registry import REGISTRY, SOURCE_PINS, registration_for


def source_receipt(path, *, scope, required_pin=None, require_clean=False):
    root = Path(path).resolve()
    sha = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                         capture_output=True, text=True, check=True).stdout.strip()
    if required_pin and sha != required_pin:
        raise ValueError(f"upstream {root.name} is at {sha}; expected {required_pin}")
    dirty = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain=v1", "--untracked-files=normal", "--", *scope],
        capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    if require_clean and dirty:
        raise ValueError(f"source files must be clean in CI: {root.name}: {dirty[:8]}")
    return {"commit": sha, "source_scope": scope, "dirty_paths": dirty,
            "clean_source_required": require_clean}


def source_provenance(config):
    package = Path(__file__).resolve().parent
    root = package.parents[1]
    clean = config["require_clean_sources"]
    result = {"LoopedTransformers": source_receipt(
        root, scope=["research_gym", "lsa", "configs", ".github/workflows/nocot-bpd-gyms.yml"],
        require_clean=clean)}
    result["LoopedTransformers"]["harness_files_sha256"] = {
        str(path.relative_to(root)): file_hash(path) for path in sorted(package.glob("*.py"))
    }
    names = {"bpd_root": "BPD", "bpd_native_root": "BPD_native", "bpd_slm_root": "BPD_slm",
             "looped_slm_root": "LoopedTransformers_slm", "dg_root": "DataGoblin"}
    for key, name in names.items():
        if not config.get(key):
            continue
        scope = (["Agonist", "Aleph", "src", "scripts"] if key == "dg_root"
                 else ["research_gym", "lsa", "configs"] if key == "looped_slm_root"
                 else ["mechinterp"])
        result[name] = source_receipt(config[key], scope=scope, required_pin=SOURCE_PINS[key],
                                      require_clean=clean)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gym", required=True, choices=sorted(REGISTRY))
    parser.add_argument("--out", required=True)
    for key in SOURCE_PINS:
        parser.add_argument("--" + key.replace("_", "-"))
    parser.add_argument("--seed", type=int, default=151)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--slm-steps", type=int, default=1600)
    parser.add_argument("--eval-cases", type=int, default=32)
    parser.add_argument("--depths", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--require-clean-sources", action="store_true")
    args = parser.parse_args()
    if not (1 <= args.steps <= 128 and 1 <= args.eval_cases <= 128 and 1 <= args.threads <= 2):
        parser.error("bounded CI requires steps 1..128, evaluation cases 1..128 and threads 1..2")
    if not 1 <= args.slm_steps <= 1600:
        parser.error("SLM recipe updates must be within 1..1600")
    if not 0 <= args.seed < 2**31:
        parser.error("seed must be within 0..2**31-1")
    if not args.depths or args.depths != sorted(set(args.depths)) or any(d < 1 or d > 4 for d in args.depths):
        parser.error("depths must be distinct, increasing registered integers within 1..4")
    spec = registration_for(args.gym, eval_case_count=args.eval_cases)
    for key in spec["required_sources"]:
        if not getattr(args, key):
            parser.error(f"{args.gym} requires --{key.replace('_', '-')}")
    out = Path(args.out).resolve()
    if out.exists() and any(out.iterdir()):
        parser.error("output directory must be empty")
    out.mkdir(parents=True, exist_ok=True)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = str(args.threads)
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    config = vars(args).copy()
    config.update(train_steps=args.steps, train_roots=128, dev_roots=args.eval_cases,
                  eval_roots=args.eval_cases, batch_size=8, artifact_dir=str(out / "checkpoints"),
                  checkpoint_dir=str(out / "checkpoints"), bootstrap_reps=400,
                  registration_spec=spec)
    started = time.perf_counter()
    provenance = {}
    try:
        provenance = source_provenance(config)
        config["source_commits"] = {name: value["commit"] for name, value in provenance.items()}
        config["source_provenance"] = provenance
        (out / "registration.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
        adapter = importlib.import_module(".adapters_" + spec["group"], __package__)
        result = adapter.run(config)
        report = summarize_native(result, config)
        report.update(source_commits=config["source_commits"], source_provenance=provenance,
                      wall_seconds=time.perf_counter() - started,
                      registration_sha256=object_hash(config), requested_training_steps=args.steps,
                      requested_slm_recipe_steps=args.slm_steps if args.gym == "bpd_loop_slm" else None,
                      actual_training_steps=result.get("metadata", {}).get("train_steps"))
        rows_path = out / "rows.jsonl"
        rows_path.write_text("".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in result["rows"]))
        report["rows_sha256"] = file_hash(rows_path)
        (out / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
        markdown = render_markdown(report)
        (out / "summary.md").write_text(markdown)
        summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary_path:
            with open(summary_path, "a") as target:
                target.write(markdown)
        print("NOCOT_GYM_RESULT " + json.dumps({
            "gym": args.gym, "seed": args.seed, "status": "passed", "rows": report["validation"]["rows"],
            "actual_training_steps": report["actual_training_steps"],
            "wall_seconds": report["wall_seconds"], "source_commits": config["source_commits"],
            "cells": report["cells"], "official_ncri": None, "official_ncki": None,
        }, sort_keys=True), flush=True)
        return 0
    except Exception as error:
        failure = {"gym": args.gym, "seed": args.seed, "status": "failed", "error_type": type(error).__name__,
                   "error": str(error), "wall_seconds": time.perf_counter() - started,
                   "source_provenance": provenance, "official_ncri": None, "official_ncki": None}
        (out / "failure.json").write_text(json.dumps(failure, indent=2) + "\n")
        print("NOCOT_GYM_RESULT " + json.dumps(failure), file=sys.stderr, flush=True)
        raise


if __name__ == "__main__":
    raise SystemExit(main())

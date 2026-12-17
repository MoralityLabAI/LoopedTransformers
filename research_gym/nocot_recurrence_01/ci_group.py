"""Run every registered gym/seed capture in its own bounded CPU process."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from .registry import GROUPS, SOURCE_PINS


PACKAGE = "research_gym.nocot_recurrence_01"
LIMITS = {"seconds": 600, "address_space_gib": 8, "rss_gib": 4}


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _load_json(path):
    def reject_nonfinite(value):
        raise ValueError(f"non-finite JSON value: {value}")

    with path.open() as source:
        value = json.load(source, parse_constant=reject_nonfinite)
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path.name}")
    return value


def _validate_report_summary(report, gym):
    if report.get("gym") != gym:
        raise ValueError("report gym does not match the planned capture")
    validation = report.get("validation")
    cells = report.get("cells")
    if (not isinstance(validation, dict) or type(validation.get("rows")) is not int
            or validation["rows"] <= 0 or not isinstance(cells, list) or not cells):
        raise ValueError("report lacks validated rows or result cells")
    if not isinstance(report.get("metadata", {}), dict):
        raise ValueError("report metadata must be an object")
    for cell in cells:
        if (not isinstance(cell, dict) or not isinstance(cell.get("arm"), str)
                or type(cell.get("depth")) is not int or cell["depth"] < 1
                or type(cell.get("rows")) is not int or cell["rows"] < 1
                or type(cell.get("correct")) is not int or not 0 <= cell["correct"] <= cell["rows"]
                or not isinstance(cell.get("accuracy"), (int, float))
                or isinstance(cell["accuracy"], bool) or not math.isfinite(cell["accuracy"])
                or not 0 <= cell["accuracy"] <= 1):
            raise ValueError("report has an invalid result cell")


def _relative(path, root):
    return str(path.relative_to(root))


def _markdown_text(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def render_markdown(summary):
    lines = [f"# Native NoCoT engineering: {summary['group']}", "",
             f"Captured {summary['completed_runs']} of {summary['planned_runs']} planned runs. "
             f"Passed: {summary['passed_runs']}. Failed: {summary['failed_runs']}.", "",
             "Official NCRI and NCKI remain unmeasured for these native task receipts.", "",
             "| Gym | Seed | Status | Rows | Seconds |",
             "| --- | ---: | --- | ---: | ---: |"]
    for run in summary["runs"]:
        lines.append(f"| {run['gym']} | {run['seed']} | {run['status']} | "
                     f"{run.get('validation', {}).get('rows', 0)} | {run['wall_seconds']:.2f} |")
    for run in summary["runs"]:
        lines.extend(["", f"## {run['gym']} / seed {run['seed']}", ""])
        if run.get("error"):
            lines.extend([f"Failure: {_markdown_text(run['error'])}", ""])
        if run.get("cells"):
            lines.extend(["| Arm | Depth | Correct / rows | Accuracy | Physical visits |",
                          "| --- | ---: | ---: | ---: | --- |"])
            for cell in run["cells"]:
                lines.append(f"| {_markdown_text(cell['arm'])} | {cell['depth']} | "
                    f"{cell['correct']}/{cell['rows']} | {cell['accuracy']:.2%} | "
                    f"{_markdown_text(cell.get('observed_visit_counts', []))} |")
        lines.extend(["", f"Capture: `{run['output_path']}`. Log: `{run['log_path']}`."])
    return "\n".join(lines) + "\n"


def _worker_command(args, gym, seed, capture):
    command = [sys.executable, "-u", "-m", f"{PACKAGE}.bounded_run",
               "--seconds", str(LIMITS["seconds"]),
               "--address-space-gib", str(LIMITS["address_space_gib"]),
               "--rss-gib", str(LIMITS["rss_gib"]), "--",
               sys.executable, "-u", "-m", f"{PACKAGE}.native_suite",
               "--gym", gym, "--out", str(capture), "--seed", str(seed),
               "--steps", str(args.steps), "--slm-steps", str(args.slm_steps),
               "--eval-cases", str(args.eval_cases), "--threads", str(args.threads),
               "--depths", *map(str, args.depths)]
    for key in SOURCE_PINS:
        path = getattr(args, key)
        if path is not None:
            command.extend(["--" + key.replace("_", "-"), str(Path(path).resolve())])
    if args.require_clean_sources:
        command.append("--require-clean-sources")
    return command


def _capture(args, gym, seed, out):
    capture = out / "captures" / gym / f"seed-{seed}"
    capture.parent.mkdir(parents=True, exist_ok=True)
    log_path = out / "logs" / f"{gym}-seed-{seed}.log"
    command = _worker_command(args, gym, seed, capture)
    worker_env = os.environ.copy()
    worker_env.pop("GITHUB_STEP_SUMMARY", None)
    worker_env["PYTHONUNBUFFERED"] = "1"
    worker_env["PYTHONDONTWRITEBYTECODE"] = "1"
    started = time.perf_counter()
    run = {"gym": gym, "seed": seed, "status": "failed", "command": command,
           "output_path": _relative(capture, out), "log_path": _relative(log_path, out),
           "cells": [], "worker_result": None}
    print("NOCOT_GYM_START=" + json.dumps({"gym": gym, "seed": seed}, sort_keys=True), flush=True)
    try:
        with log_path.open("w") as log:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, bufsize=1, env=worker_env)
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
                if line.startswith("NOCOT_GYM_RESULT"):
                    payload = line[len("NOCOT_GYM_RESULT"):].lstrip("=: ")
                    try:
                        run["worker_result"] = json.loads(payload)
                    except json.JSONDecodeError:
                        run["worker_result_parse_error"] = "invalid structured result on worker stdout"
            run["returncode"] = process.wait()
    except OSError as error:
        run.update(returncode=None, error=f"could not launch capture: {error}")
    run["wall_seconds"] = time.perf_counter() - started

    report_path = capture / "report.json"
    if report_path.is_file():
        try:
            report = _load_json(report_path)
            _validate_report_summary(report, gym)
            run.update(report_path=_relative(report_path, out),
                       report_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest(),
                       cells=report["cells"], validation=report["validation"],
                       depth_effects=report.get("depth_effects", []),
                       source_commits=report.get("source_commits", {}),
                       evidence_class=report.get("evidence_class"),
                       actual_training=report.get("metadata", {}).get(
                           "recipes", report.get("actual_training_steps")),
                       official_ncri=report.get("official_ncri"),
                       official_ncki=report.get("official_ncki"))
            if run.get("returncode") == 0:
                run["status"] = "passed"
        except (OSError, ValueError, TypeError, KeyError) as error:
            run["error"] = f"invalid report: {error}"
    elif run.get("returncode") == 0:
        run["error"] = "worker exited successfully without a report.json receipt"
    failure_path = capture / "failure.json"
    if failure_path.is_file():
        try:
            failure = _load_json(failure_path)
            run["failure"] = failure
            run["error"] = failure.get("error", "worker retained a failure receipt")
            run["status"] = "failed"
        except (OSError, ValueError) as error:
            run["error"] = f"invalid failure receipt: {error}"
            run["status"] = "failed"
    if run["status"] == "failed" and "error" not in run:
        run["error"] = f"bounded worker exited with code {run.get('returncode')}"
    return run


def _checkpoint(out, group, planned, runs, *, complete):
    passed = sum(run["status"] == "passed" for run in runs)
    failed = len(runs) - passed
    summary = {"schema": "bpd-nocot-ci-group/v1", "group": group,
               "status": ("failed" if failed else "passed") if complete else "running",
               "planned_runs": len(planned), "completed_runs": len(runs),
               "passed_runs": passed, "failed_runs": failed,
               "unattempted_runs": len(planned) - len(runs), "runs": runs,
               "official_ncri": None, "official_ncki": None,
               "scientific_confirmation": False}
    _write_json(out / "group-summary.json", summary)
    (out / "group-summary.md").write_text(render_markdown(summary))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=sorted(GROUPS), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[151, 163])
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--slm-steps", type=int, default=1600)
    parser.add_argument("--eval-cases", type=int, default=32)
    parser.add_argument("--depths", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--require-clean-sources", action="store_true")
    for key in SOURCE_PINS:
        parser.add_argument("--" + key.replace("_", "-"))
    args = parser.parse_args(argv)
    if (not args.seeds or len(args.seeds) > 8 or len(set(args.seeds)) != len(args.seeds)
            or any(seed < 0 for seed in args.seeds)):
        parser.error("seeds must be 1..8 distinct nonnegative integers")
    if not (1 <= args.steps <= 128 and 1 <= args.slm_steps <= 1600
            and 1 <= args.eval_cases <= 128 and 1 <= args.threads <= 2):
        parser.error("steps1..128, slm-steps1..1600, eval-cases1..128, threads1..2 required")
    if (not args.depths or len(set(args.depths)) != len(args.depths)
            or any(depth not in range(1, 5) for depth in args.depths)):
        parser.error("depths must be distinct integers within1..4")
    out = args.out.resolve()
    if out.exists():
        parser.error("group output must be a fresh directory")
    out.mkdir(parents=True)
    (out / "logs").mkdir()
    planned = [{"gym": gym, "seed": seed} for gym in GROUPS[args.group] for seed in args.seeds]
    registration = {"schema": "bpd-nocot-ci-group-plan/v1", "group": args.group,
        "planned_captures": planned, "depths": args.depths, "steps": args.steps,
        "slm_steps_per_recipe": args.slm_steps, "eval_cases": args.eval_cases,
        "threads": args.threads, "limits_per_capture": LIMITS,
        "require_clean_sources": args.require_clean_sources, "source_pins": SOURCE_PINS,
        "source_roots": {key: str(Path(getattr(args, key)).resolve())
                         for key in SOURCE_PINS if getattr(args, key) is not None}}
    _write_json(out / "group-registration.json", registration)
    runs = []
    _checkpoint(out, args.group, planned, runs, complete=False)
    for capture in planned:
        runs.append(_capture(args, capture["gym"], capture["seed"], out))
        _checkpoint(out, args.group, planned, runs, complete=False)
    summary = _checkpoint(out, args.group, planned, runs, complete=True)
    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        with open(step_summary, "a") as target:
            target.write(render_markdown(summary))
    compact = {key: summary[key] for key in
               ("group", "status", "planned_runs", "completed_runs", "passed_runs", "failed_runs")}
    compact.update(out=str(out), official_ncri=None, official_ncki=None)
    print("NOCOT_GROUP_RESULT=" + json.dumps(compact, sort_keys=True), flush=True)
    return 1 if summary["failed_runs"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

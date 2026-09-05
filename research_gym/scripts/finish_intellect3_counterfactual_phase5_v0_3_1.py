"""Finish the frozen v0.3.1 queue; default invocation is a read-only preflight.

Training, validation and aggregation use the existing registered entry points.
This supervisor never changes training inputs or chooses runs from scores.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
EXP = Path("experiments/intellect3_reasoning_shaper_v0_3_1")
EXECUTION = EXP / "phase5_matched_execution_registration.json"
CONFIG = Path("configs/intellect3_reasoning_shaper_v0_3_1.json")
DATA = Path("data/datasets/intellect3_reasoning_shaper_counterfactual_pairs_v0_3_1.jsonl")
MANIFEST = Path("data/manifests/intellect3_reasoning_shaper_counterfactual_pairs_v0_3_1.json")
SMOKE = EXP / "phase4_smoke_receipt.json"
TRAINER = "research_gym.scripts.train_intellect3_counterfactual_candidate_reasoning_shaper_v0_3_1"
VALIDATOR = "research_gym.scripts.validate_intellect3_counterfactual_matched_run_v0_3_1"
AGGREGATOR = "research_gym.scripts.summarize_intellect3_counterfactual_phase5_v0_3_1"

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def git(*args):
    return subprocess.check_output(["git", *map(str, args)], text=True).strip()

def paths(run):
    stem = EXP / run["artifact_stem"]
    return {key: Path(str(stem) + suffix) for key, suffix in {
        "metrics": "_metrics.json", "deterministic": "_deterministic.json",
        "checkpoint": "_checkpoint.pt", "receipt": "_receipt.json",
        "stdout": "_stdout.log", "stderr": "_stderr.log",
    }.items()}

def check_receipt(run):
    p = paths(run)
    receipt = read(p["receipt"])
    if receipt["status"] != "passed" or not receipt["decision"]["run_commit_authorized"]:
        raise RuntimeError("Run receipt refused continuation")
    if (receipt["run"]["policy"], receipt["run"]["seed"]) != (run["policy"], run["seed"]):
        raise RuntimeError("Receipt identity mismatch")
    for key, artifact_key in (("metrics", "metrics"), ("deterministic", "deterministic_metrics"),
                              ("checkpoint", "checkpoint")):
        if sha(p[key]) != receipt["artifacts"][artifact_key]["sha256"]:
            raise RuntimeError("Artifact hash mismatch: " + str(p[key]))
    if not all(path.is_file() for path in p.values()):
        raise RuntimeError("Incomplete six-file artifact set")
    return p

def check_schedule(reg):
    expected = [(p, s) for p in ("tied_looped", "single_visit", "demo_output_ablated")
                for s in (251, 263, 277)]
    actual = [(r["policy"], r["seed"]) for r in reg["run_order"]]
    schedule = reg["schedule"]
    if actual != expected or [r["ordinal"] for r in reg["run_order"]] != list(range(1, 10)):
        raise RuntimeError("Execution order changed")
    if (schedule["epochs_per_run"], schedule["maximum_parallel_runs"],
        schedule["stop_or_tune_from_intermediate_results"]) != (40, 1, False):
        raise RuntimeError("Execution schedule changed")
    for r in reg["run_order"]:
        if r["artifact_stem"] != f'phase5_matched_{r["policy"]}_seed{r["seed"]}':
            raise RuntimeError("Unexpected artifact stem")
    for item in reg["frozen_inputs"].values():
        if sha(item["path"]) != item["sha256"]:
            raise RuntimeError("Frozen input hash mismatch")
    if sha(SMOKE) != reg["authorization"]["smoke_receipt_sha256"]:
        raise RuntimeError("Smoke receipt hash mismatch")

def assert_clean():
    if git("status", "--porcelain"):
        raise RuntimeError("Worktree must be clean; inspect pending files before continuing")

def source_snapshot():
    files = git("ls-files", "research_gym", "configs").splitlines()
    files += [str(p) for p in (EXECUTION, SMOKE, DATA, MANIFEST)]
    return {p: sha(p) for p in files}

def assert_sources(snapshot):
    if source_snapshot() != snapshot:
        raise RuntimeError("Source/config changed during frozen execution")

def commit_exact(files, message):
    # Refuse to absorb any unrelated staged work.
    if git("diff", "--cached", "--name-only"):
        raise RuntimeError("Index contains unrelated staged changes")
    subprocess.run(["git", "add", "--", *map(str, files)], check=True)
    staged = set(git("diff", "--cached", "--name-only").splitlines())
    if staged != {p.as_posix() for p in files}:
        raise RuntimeError("Staged file set differs from requested atomic step")
    subprocess.run(["git", "commit", "-m", message], check=True)
    assert_clean()

def call(module, args, stdout=None, stderr=None):
    subprocess.run([sys.executable, "-m", module, *map(str, args)],
                   check=True, stdout=stdout, stderr=stderr)

def common():
    return ["--config", CONFIG, "--dataset", DATA, "--manifest", MANIFEST]

def assert_no_trainer():
    if os.name != "nt":
        raise RuntimeError("This queue uses the Windows process/lock guard")
    command = "Get-CimInstance Win32_Process -Filter \"Name = 'python.exe'\" | Select-Object -ExpandProperty CommandLine"
    active = subprocess.check_output(["powershell.exe", "-NoProfile", "-Command", command],
                                     text=True)
    if TRAINER in active:
        raise RuntimeError("An existing training process is live; do not start another")

def pending_runs(reg):
    pending = []
    for run in reg["run_order"]:
        p = paths(run)
        if p["receipt"].exists():
            if pending:
                raise RuntimeError("Completed run appears after a missing predecessor")
            check_receipt(run)
            for path in p.values():
                git("ls-files", "--error-unmatch", path)
        else:
            if any(path.exists() for path in p.values()):
                raise RuntimeError("Partial or uncommitted run requires manual inspection")
            pending.append(run)
    return pending

def execute(reg, pending):
    import msvcrt
    lock_path = Path(tempfile.gettempdir()) / (
        "intellect3-phase5-" + hashlib.sha256(str(ROOT).encode()).hexdigest()[:16] + ".lock")
    with lock_path.open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            assert_clean()
            assert_no_trainer()
            snapshot = source_snapshot()
            for run in pending:
                assert_clean()
                assert_sources(snapshot)
                check_schedule(reg)
                assert_no_trainer()
                p = paths(run)
                if any(path.exists() for path in p.values()):
                    raise RuntimeError("Refusing to overwrite run artifacts")
                print(f'START ordinal={run["ordinal"]} policy={run["policy"]} seed={run["seed"]}', flush=True)
                # Exclusive creation preserves all evidence after an interrupted attempt.
                with p["stdout"].open("x") as out, p["stderr"].open("x") as err:
                    call(TRAINER, common() + ["--policy", run["policy"], "--seed", run["seed"],
                         "--epochs", 40, "--metrics-output", p["metrics"],
                         "--deterministic-metrics-output", p["deterministic"],
                         "--checkpoint-output", p["checkpoint"], "--quiet"], out, err)
                assert_sources(snapshot)
                call(VALIDATOR, common() + ["--execution-registration", EXECUTION,
                     "--smoke-receipt", SMOKE, "--policy", run["policy"], "--seed", run["seed"],
                     "--metrics", p["metrics"], "--deterministic", p["deterministic"],
                     "--checkpoint", p["checkpoint"], "--output", p["receipt"]])
                receipt = read(p["receipt"])
                if not receipt["decision"]["run_commit_authorized"]:
                    commit_exact(list(p.values()), f'Record failed matched run {run["policy"]} seed {run["seed"]}')
                    raise RuntimeError("Run integrity gate failed; queue stopped")
                check_receipt(run)
                commit_exact(list(p.values()), f'Record counterfactual matched {run["policy"]} seed {run["seed"]}')
                print(f'COMMITTED ordinal={run["ordinal"]} commit={git("rev-parse", "--short", "HEAD")}', flush=True)
            assert_clean()
            assert_sources(snapshot)
            for run in reg["run_order"]:
                check_receipt(run)
            result = EXP / "phase5_matched_result.json"
            if result.exists():
                raise RuntimeError("Aggregate already exists; inspect it without overwriting")
            call(AGGREGATOR, common() + ["--experiment-dir", EXP, "--smoke-receipt", SMOKE,
                                        "--output", result])
            commit_exact([result], "Record counterfactual matched experiment result")
            print("COMPLETE " + read(result)["status"], flush=True)
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    assert_clean()
    reg = read(EXECUTION)
    check_schedule(reg)
    pending = pending_runs(reg)
    print(json.dumps({"pending_ordinals": [r["ordinal"] for r in pending],
                      "execute": args.execute}), flush=True)
    if args.execute:
        execute(reg, pending)

if __name__ == "__main__":
    main()

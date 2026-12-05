"""SLT-BPD-03 offline export, bounded free-tier collection, and native training."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import secrets
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from statistics import mean
from threading import Lock

from .curriculum import (
    CONDITIONS,
    FAMILIES,
    Root,
    boolean_structure,
    canonical,
    certify,
    continuation,
    digest,
    lcd_source,
    suite,
    verified,
)
from .native import LR, MODEL, RANK, Native

SCHEMA = "slt-bpd03.v1"
ARMS = ("uniform", "causal", "shuffled", "difficulty", "final_only")
EFFORTS = (0.2, 0.7)
CAUSAL_EFFORT = 0.2
CAUSAL_CAP = 2048
EVAL_CAP = 2048
SEEDS = (41031, 41032)
BATCH = 8
UPDATES = 30
FLOOR = 0.05


def write(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write_rows(path, records):
    path.write_text("".join(canonical(record) + "\n" for record in records))


class Journal:
    def __init__(self, path):
        self.path = path
        self.lock = Lock()

    def emit(self, event, **payload):
        record = {"utc": datetime.now(timezone.utc).isoformat(), "event": event, **payload}
        with self.lock, self.path.open("a") as handle:
            handle.write(canonical(record) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        if event not in {"intervention", "evaluation", "operation_started"}:
            with suppress(BrokenPipeError):
                print(event, payload.get("arm", ""), payload.get("step", ""), flush=True)


def model_seed(*identity):
    return int(digest(identity)[:7], 16)


def export(root, lcd, lean):
    evidence = certify(root, lcd, lean)
    if root.split not in {"train", "revision_train"} or root.family not in FAMILIES:
        raise ValueError("verified SFT export requires a training root")
    task_digest = sha256(root.prompt.encode()).hexdigest()
    target = {"candidate": root.trajectory(), "final_answer": root.answer}
    return {"id": digest([root.id, task_digest, target]), "kind": "sft", "root": root.id,
            "family": root.family, "split": "train", "source_partition": root.split,
            "task_digest": task_digest, "semantic_task_id": root.structure,
            "input": {"task": {"task_id": root.id, "prompt": root.prompt, "prompt_sha256": task_digest},
                      "history": []}, "target": target,
            "loss": {"boundary": "response_only", "field": "target", "eligible": True},
            "source_model": {"provider": "symbolic", "model": None},
            "provider_execution_attested": False,
            "verification": {"passed": True, "verifier": f"slt_bpd03.{root.family}.v1",
                             "evidence_class": "exact_verifier", "certificate": evidence},
            "generator": f"slt_bpd03.{root.family}", "generator_version": "v1"}


def build(out, args, lcd, lean):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists() or (out / "roots.jsonl").exists():
        raise ValueError("build requires a new output directory")
    seed = args.seed if args.seed is not None else secrets.randbits(96)
    roots = suite(lcd, seed, args.train_per_family, args.calibration_per_family,
                  args.dev_per_family, revision=args.revision)
    for root in roots:
        certify(root, lcd, lean)
    write_rows(out / "roots.jsonl", [asdict(root) for root in roots])
    training = [export(root, lcd, lean) for root in roots if root.split == "train"]
    write_rows(out / "sft.jsonl", training)
    manifest = {"schema": SCHEMA, "model": MODEL, "incremental_usd": 0,
                "root_counts": Counter(root.split for root in roots), "seed": seed,
                "roots_sha256": sha256((out / "roots.jsonl").read_bytes()).hexdigest(),
                "exports": {"schema_version": "rlt_gym.aleph_corpus.v1", "split": "train",
                            "sha256": sha256((out / "sft.jsonl").read_bytes()).hexdigest(),
                            "root_count": len(training)},
                "registration": {"arms": ARMS, "efforts": EFFORTS, "primary_effort": 0.2,
                                 "primary_contrast": ["causal", "shuffled"], "floor": FLOOR,
                                 "lora_rank": RANK, "lr": LR, "batch_size": BATCH,
                                 "updates": UPDATES, "seeds": SEEDS, "causal_cap": CAUSAL_CAP,
                                 "eval_cap": EVAL_CAP, "confirmation": False}}
    write(out / "manifest.json", manifest)
    return manifest


def load_roots(path):
    manifest = json.loads((path / "manifest.json").read_text())
    raw = path / "roots.jsonl"
    if sha256(raw.read_bytes()).hexdigest() != manifest["roots_sha256"]:
        raise ValueError("root manifest digest mismatch")
    roots = [Root(**row) for row in rows(raw)]
    structural_keys = [digest(boolean_structure(r.certificate)) if r.family == "boolean" else r.structure
                       for r in roots]
    for values in ([r.id for r in roots], structural_keys, [r.prompt for r in roots]):
        if len(set(values)) != len(roots):
            raise ValueError("root, structure, or prompt collision")
    return roots, manifest


def audit(source, out, lcd, lean):
    roots, manifest = load_roots(source)
    for root in roots:
        certify(root, lcd, lean)
    exported = rows(source / "sft.jsonl")
    expected = [export(root, lcd, lean) for root in roots if root.split == "train"]
    if canonical(exported) != canonical(expected):
        raise ValueError("export replay or root custody mismatch")
    if sha256((source / "sft.jsonl").read_bytes()).hexdigest() != manifest["exports"]["sha256"]:
        raise ValueError("export digest mismatch")
    out.mkdir(parents=True, exist_ok=True)
    report = {"schema": SCHEMA, "verified_roots": len(roots), "verified_sft_rows": len(exported),
              "verified_intermediate_states": sum(len(root.states) for root in roots),
              "verified_ineffective_state_rejected": sum(len(root.dose) for root in roots),
              "roots_sha256": manifest["roots_sha256"], "exports_sha256": manifest["exports"]["sha256"]}
    write(out / "audit.json", report)
    return report


def interventions(live, sampler, roots, journal, lcd, lean, revision, workers):
    jobs = []
    for root in roots:
        for index in range(len(root.states)):
            conditions = list(CONDITIONS)
            random.Random(model_seed(root.id, index, "order")).shuffle(conditions)
            jobs.extend((root, index, arm) for arm in conditions)
    rng = random.Random(model_seed(revision, "interventions"))
    # Interleave independent roots before sending batches of requests.
    rng.shuffle(jobs)

    def run(job):
        root, index, arm = job
        seed = model_seed(root.id, index, "paired")
        prompt = continuation(root, index, arm)
        journal.emit("operation_started", operation="intervention", root=root.id, phase=index,
                     arm=arm, revision=revision, prompt_sha256=sha256(prompt.encode()).hexdigest())
        sample = live.sample(sampler, prompt, CAUSAL_EFFORT, CAUSAL_CAP, seed)
        checked = re.findall(r"(?m)^CHECK: ([0-9]{1,3})[ \t]*$", sample["text"])
        result = {"root": root.id, "split": root.split, "family": root.family, "phase": index,
                  "arm": arm, "revision": revision, "reasoning_effort": CAUSAL_EFFORT,
                  "completion_budget": CAUSAL_CAP, "sampling_seed": seed,
                  "final_correct": verified(root, sample["text"], lcd, lean),
                  "state_correct": len(checked) == 1 and int(checked[0]) == root.states[index],
                  "state_observed": len(checked) == 1, **sample}
        journal.emit("intervention", **result)
        return result

    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(run, jobs))


def contrasts(records):
    groups = {}
    for row in records:
        identity = (row["root"], row["phase"])
        group = groups.setdefault(identity, {})
        if row["arm"] in group:
            raise ValueError("repeated intervention row")
        group[row["arm"]] = row
    output = []
    for (root, phase), group in groups.items():
        if set(group) != set(CONDITIONS):
            raise ValueError("did not observe a complete intervention quartet")
        if len({r["prompt_tokens"] for r in group.values()}) != 1:
            raise ValueError("matched intervention prompt token length disagrees")
        correct, bad, sham, repaired = [int(group[a]["final_correct"]) for a in CONDITIONS]
        output.append({"root": root, "phase": phase, "family": group["correct"]["family"],
                       "split": group["correct"]["split"], "credit": (sham + repaired) / 2 - bad,
                       "treatment_effect": sham - bad, "sham_effect": correct - sham,
                       "verified_repair_effect": repaired - bad,
                       "repair": bool(group["perturbed"]["state_correct"]),
                       "corruption": bool(group["correct"]["state_observed"] and
                                          not group["correct"]["state_correct"]),
                       "root_final_repaired": bool(not bad and repaired),
                       "root_final_corrupted": bool(correct and not bad)})
    return output


def freeze_credit(contrasts_, revision, training_split):
    training = [row for row in contrasts_ if row["split"] == training_split]
    if not training:
        raise ValueError("credit estimator has no training-only intervention data")
    if training_split not in {"train", "revision_train"}:
        raise ValueError("credit can be fit only on training roots")
    prior = mean(row["credit"] for row in training)
    cells = {}
    for family in FAMILIES:
        for phase in (0, 1):
            values = [row["credit"] for row in training if (row["family"], row["phase"]) == (family, phase)]
            if not values:
                raise ValueError("missing a trained family/phase cell")
            cells[f"{family}/{phase}"] = (sum(values) + 4 * prior) / (len(values) + 4)
    return {"source_revision": revision, "training_split": training_split, "prior": prior,
            "train_root_count": len({x["root"] for x in training}), "cells": cells,
            "training_contrasts_sha256": digest(training)}


def predicted(bank, row):
    return bank["cells"][f"{row['family']}/{row['phase']}"]


def preflight(out, args, contrasts_, calibration_split):
    grouped = {}
    for row in contrasts_:
        if row["split"] == calibration_split:
            grouped.setdefault(row["root"], []).append(row)
    if not grouped:
        raise ValueError("no independent development units available for EvalMath")
    pilot = [{"unit_id": key, "paired_effect": str(mean(row["treatment_effect"] for row in group)),
              "sham_effects": [str(mean(row["sham_effect"] for row in group))]}
             for key, group in grouped.items()]
    spec = {"schema_version": 1, "experiment_id": "SLT-BPD-03-behavioral-interventions",
            "independent_unit": "fresh generator root with two paired states", "alpha": "0.05",
            "scientific_min_effect": "0.05", "target_effect": "0.10", "measurement_resolution": "0.00",
            "sham_quantile": "0.95", "sham_confidence": "0.95", "planned_comparisons": 1,
            "confirm_units_planned": 64, "pilot_from_development_only": True,
            "heldout_sealed": False, "units_independent": True, "pilot": pilot}
    inp, result = out / "evalmath-preflight-input.json", out / "evalmath-preflight.json"
    write(inp, spec)
    program = Path(args.evalmath) / "skills/evalmath-mechinterp-power/scripts/preflight.py"
    completed = subprocess.run([sys.executable, str(program), "--pilot", str(inp), "--strict",
                                "--out", str(result)], check=False)
    if completed.returncode not in (0, 2) or not result.is_file():
        raise RuntimeError("EvalMath preflight failed to produce a result")
    return json.loads(result.read_text())


def collect(live, roots, args, lcd, lean, journal, out, prefix="", source=None):
    revision = source or MODEL
    selected = [r for r in roots if r.split in {prefix + "calibration", prefix + "train"}]
    sample_client = live.sampler(source)
    records = interventions(live, sample_client, selected, journal, lcd, lean, revision, args.workers)
    results = contrasts(records)
    calibration = [r for r in results if r["split"] == prefix + "calibration"]
    bank = freeze_credit(results, revision, prefix + "train")
    prior = bank["prior"]
    fit = {"calibration_roots": len({r["root"] for r in calibration}),
           "mean_absolute_error": mean(abs(predicted(bank, r) - r["credit"]) for r in calibration),
           "constant_baseline_mae": mean(abs(prior - r["credit"]) for r in calibration),
           "direction_accuracy": mean((predicted(bank, r) > 0) == (r["credit"] > 0) for r in calibration),
           "repair_probability": mean(r["repair"] for r in results),
           "corruption_probability": mean(r["corruption"] for r in results),
           "final_repair_rate": mean(r["root_final_repaired"] for r in results),
           "final_corruption_rate": mean(r["root_final_corrupted"] for r in results),
           "final_accuracy_by_intervention": {arm: mean(r["final_correct"] for r in records if r["arm"] == arm)
                                               for arm in CONDITIONS},
           "prompt_tokens": sum(r["prompt_tokens"] for r in records),
           "completion_tokens": sum(r["completion_tokens"] for r in records),
           "requests": len(records), "incremental_usd": 0}
    write_rows(out / "contrasts.jsonl", results)
    write(out / "credit-bank.json", bank)
    write(out / "credit-report.json", fit)
    report = preflight(out, args, results, prefix + "calibration")
    journal.emit("credit_frozen", bank_sha256=digest(bank), report=fit, preflight=report["decision"])
    return bank


def smoke(live, journal):
    text = "Apply f(x)=2x+1 mod 7 to x=4. Reply only ANSWER: <integer>."
    expected = f"ANSWER: {(2 * 4 + 1) % 7}"
    model_input, _ = live.prompt(text, 0.2)
    if model_input.length != 41:
        raise ValueError("native rendering fails pinned OAI prompt-length parity")
    journal.emit("renderer_parity", prompt_tokens=model_input.length, oai_prompt_tokens=41)
    base = live.sample(live.sampler(), text, 0.2, 128, 4103)
    journal.emit("base_sample", exact_correct=base["text"] == expected, **base)
    client = live.train_client(4103)
    tokens, mask = live.rendered_sft(text, expected)
    journal.emit("operation_started", operation="optimizer_update", train_tokens=len(tokens) - 1,
                 response_tokens=sum(mask))
    result = live.update(client, [live.datum(tokens, mask)])
    journal.emit("optimizer_update", step=1, train_tokens=len(tokens) - 1, response_tokens=sum(mask), **result)
    state, sampler = live.save(client, "slt-bpd03-smoke")
    output = live.sample(live.sampler(sampler), text, 0.2, 128, 4103)
    journal.emit("adapter_sample", state=state, checkpoint=sampler,
                 exact_correct=output["text"] == expected, **output)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("build", "audit", "smoke", "collect", "train"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--input", type=Path)
    p.add_argument("--lcd", type=Path)
    p.add_argument("--lean", type=Path)
    p.add_argument("--evalmath", type=Path)
    p.add_argument("--credit", type=Path)
    p.add_argument("--training", type=Path)
    p.add_argument("--resume-training", type=Path, action="append", default=[])
    p.add_argument("--seed", type=int)
    p.add_argument("--train-per-family", type=int, default=12)
    p.add_argument("--calibration-per-family", type=int, default=4)
    p.add_argument("--dev-per-family", type=int, default=6)
    p.add_argument("--workers", type=int, default=4, choices=range(1, 7))
    p.add_argument("--revision", action="store_true")
    p.add_argument("--second-seed", action="store_true")
    return p.parse_args()


def main():
    args = arguments()
    out = args.out.resolve()
    os.umask(0o077)
    if args.phase == "smoke":
        out.mkdir(parents=True, exist_ok=True)
        if (out / "events.jsonl").exists():
            raise ValueError("use a fresh journal to preserve previous smoke tests")
        journal = Journal(out / "events.jsonl")
        journal.emit("registration", model=MODEL, paid_fallback=False, incremental_usd=0)
        with native_session(journal) as live:
            smoke(live, journal)
        return
    if args.lcd is None or args.lean is None:
        raise ValueError("--lcd and --lean are required for curriculum operations")
    lean = str(args.lean.resolve())
    lcd = lcd_source(args.lcd)
    lean_version = subprocess.check_output([lean, "--version"], text=True)
    if "version 4.34.1," not in lean_version:
        raise ValueError("Lean must be version 4.34.1")
    if args.phase == "build":
        manifest = build(out, args, lcd, lean)
        print(canonical({k: v for k, v in manifest.items() if k != "seed"}))
        return
    if args.input is None:
        raise ValueError("--input requires the private root bundle")
    if args.phase == "audit":
        report = audit(args.input, out, lcd, lean)
        if args.credit or args.training:
            from .audit_live import replay

            roots, _ = load_roots(args.input)
            report["provider_ledger_replay"] = replay(roots, args.credit, args.training, lcd, lean)
            write(out / "audit.json", report)
        print(canonical(report))
        return
    if args.evalmath is None:
        raise ValueError("--evalmath checkout is required for live development")
    if args.phase == "train" and args.credit is None:
        raise ValueError("--credit must point to a completed collection")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "events.jsonl").exists():
        raise ValueError("use a fresh journal to preserve previous attempts")
    journal = Journal(out / "events.jsonl")
    roots, manifest = load_roots(args.input)
    for root in roots:
        if root.split in {"train", "calibration"}:
            certify(root, lcd, lean)
    journal.emit("registration", model=MODEL, roots_sha256=manifest["roots_sha256"],
                 incremental_usd=0, config={**manifest["registration"], "efforts": EFFORTS,
                                           "causal_effort": CAUSAL_EFFORT, "causal_cap": CAUSAL_CAP,
                                           "eval_cap": EVAL_CAP},
                 source_files={path.name: sha256(path.read_bytes()).hexdigest()
                               for path in sorted(Path(__file__).parent.glob("*.py"))})
    with native_session(journal) as live:
        if args.phase == "collect":
            collect(live, roots, args, lcd, lean, journal, out)
        else:
            from .training import train_campaign

            train_campaign(live, roots, args, lcd, lean, journal, out)


@contextmanager
def native_session(journal):
    live = None
    status = "errored"
    try:
        live = Native(journal.emit)
        yield live
        status = "success"
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - preserve incomplete runs
        message = str(exc)
        for name in ("TINKER_API_KEY", "SLT_TINKER_PROXY_CREDENTIAL"):
            if os.getenv(name):
                message = message.replace(os.environ[name], "[redacted]")
        journal.emit("incomplete", error_kind=type(exc).__name__, error=message)
        raise SystemExit(1) from None
    finally:
        if live is not None:
            live.close(status)


if __name__ == "__main__":
    main()

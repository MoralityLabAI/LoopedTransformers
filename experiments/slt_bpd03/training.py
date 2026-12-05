"""Matched native LoRA arms, held-out development readout, and revision gate."""

from __future__ import annotations

import json
import math
import os
import random
import re
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from .curriculum import FAMILIES, digest, verified
from .native import MODEL
from .run import (
    ARMS,
    BATCH,
    EFFORTS,
    EVAL_CAP,
    FLOOR,
    SEEDS,
    UPDATES,
    collect,
    contrasts,
    freeze_credit,
    interventions,
    model_seed,
    predicted,
    rows,
    write,
    write_rows,
)


def rendered(live, root):
    tokens, uniform = live.rendered_sft(root.prompt, root.trajectory())
    text = root.trajectory().encode()
    tokenizer = live.renderers[0.2].tokenizer
    content = bytearray()
    offsets = []
    for index, (token, weight) in enumerate(zip(tokens, uniform, strict=True)):
        if weight and not tokenizer.is_special_token(token):
            raw = tokenizer.decode_bytes([token])
            offsets.append((index, len(content), len(content) + len(raw)))
            content.extend(raw)
    if bytes(content) != text:
        raise ValueError("rendered supervised text differs from verified trajectory")
    markers = list(re.finditer(rb"(?m)^STATE [12]: ([0-9]+)$", text))
    positions = []
    for match in markers:
        indices = [i for i, left, right in offsets if left < match.end(1) and right > match.start(1)]
        if len(indices) != 1:
            raise ValueError("each state value must occupy exactly one approved token")
        positions.append(indices[0])
    if len(positions) != len(root.states):
        raise ValueError("state-position coverage mismatch")
    return tokens, uniform, positions


def balanced(first, second):
    if not math.isfinite(first) or not math.isfinite(second):
        raise ValueError("non-finite difficulty or credit")
    # A binary grid makes the first four arms exactly equal in float32 loss mass.
    delta = round(1024 * max(-0.5, min(0.5, (first - second) / 2))) / 1024
    return 1 + delta, 1 - delta


def build_examples(live, sample_client, roots, bank, identity, journal, workers, cached=None):
    if bank["source_revision"] != identity:
        raise ValueError("stale credit revision")
    expected_split = bank["training_split"]
    if not roots or any(root.split != expected_split for root in roots):
        raise ValueError("training cohort does not match the bank split")

    def render_root(root):
        tokens, uniform, positions = rendered(live, root)
        if cached is not None:
            earlier = cached[root.id]
            if (earlier["source_revision"] != identity or earlier["state_tokens"] != positions
                    or earlier["reference_scored_tokens"] != len(tokens)):
                raise ValueError("prior reference losses do not match the verified training datum")
            difficulty = tuple(earlier["reference_nll"])
        else:
            logprobs = live.result(sample_client.compute_logprobs(live.tinker.types.ModelInput.from_ints(tokens)))
            if len(logprobs) != len(tokens):
                raise ValueError("reference loss is not aligned to the frozen tokenization")
            difficulty = tuple(-logprobs[i] for i in positions)
        credit = tuple(predicted(bank, {"family": root.family, "phase": phase}) for phase in (0, 1))
        causal = balanced(*credit)
        multipliers = {"uniform": (1.0, 1.0), "causal": causal, "shuffled": causal[::-1],
                       "difficulty": balanced(*difficulty)}
        examples = {}
        expected_mass = sum(uniform)
        for arm, multipliers_ in multipliers.items():
            weights = uniform.copy()
            for i, w in zip(positions, multipliers_, strict=True):
                weights[i] = w
            if sum(weights) != expected_mass or sorted(causal) != sorted(multipliers["shuffled"]):
                raise ValueError("training contrast violates mass or weight-permutation matching")
            examples[arm] = (live.datum(tokens, weights), len(tokens) - 1,
                             sum(w > 0 for w in weights), sum(weights))
        final_tokens, final_mask = live.rendered_sft(root.prompt, f"ANSWER: {root.answer}")
        examples["final_only"] = (live.datum(final_tokens, final_mask), len(final_tokens) - 1,
                                  sum(w > 0 for w in final_mask), sum(final_mask))
        if cached is not None:
            if list(credit) != earlier["phase_scores"] or {k: list(v) for k, v in multipliers.items()} != earlier["weights"]:
                raise ValueError("resumed arm would use different weights")
            journal.emit("weight_assignment_reused", root=root.id, source_revision=identity)
        else:
            journal.emit("weight_assignment", root=root.id, phase_scores=credit, reference_nll=difficulty,
                         state_tokens=positions, weights=multipliers, reference_scored_tokens=len(tokens),
                         source_revision=identity)
        return root.id, examples

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(render_root, roots))


def schedule(root_ids, seed):
    rng = random.Random(seed)
    remaining = []
    batches = []
    if len(root_ids) < BATCH:
        raise ValueError("fewer verified roots than the fixed batch size")
    for _ in range(UPDATES):
        if len(remaining) < BATCH:
            remaining = sorted(root_ids)
            rng.shuffle(remaining)
        batches.append(remaining[:BATCH])
        del remaining[:BATCH]
    return batches


def train_arms(live, examples, seed, journal, arms, workers, label, parent=None):
    batches = schedule(examples, seed)
    journal.emit("schedule", seed=seed, revision=label, batches_sha256=digest(batches), arms=arms)
    for arm in arms:
        journal.emit("arm_planned", seed=seed, arm=arm, revision=label, optimizer_updates=UPDATES)

    def train(arm):
        step = 0
        trained, response = 0, 0
        try:
            client = live.train_client(seed, parent)
            for step, root_ids in enumerate(batches, 1):
                datums, all_tokens, response_tokens, mass = zip(*(examples[root][arm] for root in root_ids))
                journal.emit("operation_started", operation="optimizer_update", arm=arm, seed=seed,
                             revision=label, step=step, root_ids=root_ids, train_tokens=sum(all_tokens),
                             response_tokens=sum(response_tokens), loss_mass=sum(mass))
                result = live.update(client, list(datums))
                trained += sum(all_tokens)
                response += sum(response_tokens)
                journal.emit("optimizer_update", arm=arm, seed=seed, revision=label, step=step,
                             train_tokens=sum(all_tokens), response_tokens=sum(response_tokens),
                             loss_mass=sum(mass), **result)
            state, sampler = live.save(client, f"slt-bpd03-{label}-{seed}-{arm}")
            return {"arm": arm, "seed": seed, "revision": label, "state": state, "sampler": sampler,
                    "train_tokens": trained, "response_tokens": response, "updates": UPDATES}
        except Exception as exc:  # noqa: BLE001 - preserve each interrupted arm
            journal.emit("arm_incomplete", arm=arm, seed=seed, revision=label, last_attempted_step=step,
                         error_kind=type(exc).__name__)
            live.check()
            return {"arm": arm, "seed": seed, "revision": label, "state": None, "sampler": None,
                    "train_tokens": trained, "response_tokens": response, "failed_step": step,
                    "error_kind": type(exc).__name__}

    completed = {}
    width = min(2, workers)
    for start in range(0, len(arms), width):
        with ThreadPoolExecutor(max_workers=width) as pool:
            for row in pool.map(train, arms[start:start + width]):
                completed[row["arm"]] = row
        # The first attempt showed that excess resident trainer clients can queue.
        # End each training wave only after its checkpoints have been recorded.
        live.recycle_training_session()
    return completed


def evaluate(live, models, roots, seed, journal, args, lcd, lean, revision, out):
    samplers = {key: live.sampler(path) for key, path in models.items()}
    job_list = [(root, effort, arm) for root in roots for effort in EFFORTS for arm in models]
    random.Random(model_seed(seed, revision, "eval-order")).shuffle(job_list)

    def evaluate_one(job):
        root, effort, arm = job
        sample = live.sample(samplers[arm], root.prompt, effort, EVAL_CAP, model_seed(root.id, effort, seed))
        row = {"root": root.id, "family": root.family, "split": root.split, "depth": root.depth,
               "effort": effort, "arm": arm, "checkpoint": models[arm], "revision": revision,
               "initialization_seed": seed, "correct": verified(root, sample["text"], lcd, lean), **sample}
        journal.emit("evaluation", **row)
        return row

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        evaluations = list(pool.map(evaluate_one, job_list))
    write_rows(out / f"evaluation-{seed}.jsonl", evaluations)
    return evaluations


def summary(evaluations, trained, baseline, dev_split):
    per_arm, base = defaultdict(list), {}
    for row in evaluations:
        per_arm[(row["arm"], row["effort"])].append(row)
        if row["arm"] == baseline:
            base[(row["root"], row["effort"])] = row
    summary_rows = []
    for (arm, effort), group in sorted(per_arm.items()):
        strata = {"overall": group}
        for key in ("split", "family"):
            for label in sorted({row[key] for row in group}):
                strata[label] = [row for row in group if row[key] == label]
        for label, subset in strata.items():
            repairs = regressions = 0
            for row in subset:
                original = base[(row["root"], effort)]["correct"]
                repairs += int(row["correct"] and not original)
                regressions += int(original and not row["correct"])
            n = len(subset)
            correct = sum(row["correct"] for row in subset)
            tokens = sum(row["completion_tokens"] for row in subset)
            trained_tokens = trained.get(arm, {}).get("train_tokens", 0)
            summary_rows.append({"arm": arm, "effort": effort, "slice": label, "n_roots": n,
                                 "accuracy": correct / n, "correct": correct, "repairs": repairs,
                                 "regressions": regressions, "generated_tokens": tokens,
                                 "prompt_tokens": sum(row["prompt_tokens"] for row in subset),
                                 "correct_per_generated_token": correct / tokens if tokens else None,
                                 "gain_per_million_train_tokens":
                                 (repairs - regressions) / n * 1e6 / trained_tokens if trained_tokens else None})
    points = {(r["arm"], r["effort"], r["slice"]): r["accuracy"] for r in summary_rows}
    primary = points.get(("causal", 0.2, dev_split))
    sham = points.get(("shuffled", 0.2, dev_split))
    uniform = points.get(("uniform", 0.2, dev_split))
    diff = primary - sham if primary is not None and sham is not None else None
    vs_uniform = primary - uniform if primary is not None and uniform is not None else None
    retention_slice = "revision_retention" if dev_split.startswith("revision_") else "retention"
    has_retention = ("causal", 0.2, retention_slice) in points
    retention = (points[("causal", 0.2, retention_slice)] - points[(baseline, 0.2, retention_slice)]
                 if has_retention else None)
    return {"metrics": summary_rows, "primary_delta": diff, "delta_vs_uniform": vs_uniform,
            "retention_delta": retention, "comparison_effort": 0.2, "floor": FLOOR,
            "evaluation_requests": len(evaluations),
            "evaluation_completion_tokens": sum(r["completion_tokens"] for r in evaluations),
            "evaluation_prompt_tokens": sum(r["prompt_tokens"] for r in evaluations),
            "training_tokens": sum(a["train_tokens"] for a in trained.values()),
            "training_response_tokens": sum(a["response_tokens"] for a in trained.values()),
            "incremental_usd": 0}


def fsi(out, args, rows_, seed, dev_split, control):
    target = defaultdict(dict)
    for row in rows_:
        if row["effort"] == 0.2 and row["split"] == dev_split and row["arm"] in {"causal", control}:
            target[row["root"]][row["arm"]] = int(row["correct"])
    paired = [{"case_id": root, "cluster_id": root, "candidate": group["causal"], "baseline": group[control]}
              for root, group in sorted(target.items()) if set(group) == {"causal", control}]
    if not paired:
        return None
    spec = {"schema_version": 1, "experiment_id": f"SLT-BPD-03-{dev_split}-{seed}",
            "target_population": "fresh generated in-family development roots conditional on one initialization",
            "evaluation_mode": "sampled", "alpha": "0.05", "minimum_effect": "0.05",
            "planned_comparisons": 2 if args.second_seed else 1,
            "hypothesis_preregistered": True, "sealed_readout": False,
            "clusters_independent": True, "exchangeable_pair_labels": True, "cases": paired}
    manifest, result = out / f"fsi-{seed}-input.json", out / f"fsi-{seed}.json"
    write(manifest, spec)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(args.evalmath).resolve() / "src")
    subprocess.run([sys.executable, "-m", "spiral_ln.evaluation_finite_sample", "--manifest",
                    str(manifest), "--output", str(result)], check=True, env=env)
    return json.loads(result.read_text())


def read_bank(source, roots):
    bank = json.loads((source / "credit-bank.json").read_text())
    if bank.get("source_revision") != MODEL:
        raise ValueError("stage B requires a bank measured at the exact base model")
    records = [r for r in rows(source / "events.jsonl") if r["event"] == "intervention"]
    expected = {r.id for r in roots if r.split in {"train", "calibration"}}
    if ({r["root"] for r in records} != expected or len(records) != 8 * len(expected)
            or any(r["revision"] != MODEL for r in records)):
        raise ValueError("credit bank does not match the complete registered base intervention cohort")
    # Parallel completion has no bearing on the training-only frozen estimate.
    replay = contrasts(records)
    by_key = {(r["root"], r["phase"]): r for r in replay}
    stored = rows(source / "contrasts.jsonl")
    if len(stored) != len(replay) or any(by_key[(r["root"], r["phase"])] != r for r in stored):
        raise ValueError("stored credit contrasts disagree with the raw ledger")
    if bank != freeze_credit(stored, MODEL, "train"):
        raise ValueError("credit bank freeze disagrees with the training-only replay")
    if not (source / "evalmath-preflight.json").is_file():
        raise ValueError("run EvalMath preflight before allocating training")
    return bank


def stage_d(live, roots, first, args, lcd, lean, journal, out, seed):
    out.mkdir(exist_ok=False)
    parent = first["causal"]
    sampler = live.sampler(parent["sampler"])
    candidates = [root for root in roots if root.split == "revision_train"]
    if not candidates:
        return {"status": "blocked", "reason": "no registered revision cohort"}

    def fresh(root):
        prompt = root.prompt + " Include both state lines, then the final answer."
        sample = live.sample(sampler, prompt, 0.2, EVAL_CAP, model_seed(root.id, "refresh"))
        actual = [int(v) for v in re.findall(r"(?m)^STATE [12]: ([0-9]+)$", sample["text"])]
        passed = actual == root.states and verified(root, sample["text"], lcd, lean)
        journal.emit("fresh_trajectory", root=root.id, source=parent["sampler"], verified=passed, **sample)
        return root if passed else None

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        accepted = [root for root in pool.map(fresh, candidates) if root is not None]
    if len(accepted) < BATCH or {root.family for root in accepted} != set(FAMILIES):
        return {"status": "blocked", "reason": "insufficient verified refreshed trajectories", "accepted": len(accepted)}
    bank = collect(live, roots, args, lcd, lean, journal, out, "revision_", parent["sampler"])
    heldout = [root for root in roots if root.split == "revision_calibration"]
    base = live.sampler()
    measured_base = contrasts(interventions(live, base, heldout, journal, lcd, lean, MODEL, args.workers))
    measured_parent = [r for r in rows(out / "contrasts.jsonl") if r["split"] == "revision_calibration"]
    base_bank = read_bank(args.credit, roots)
    calibration = {"base_mae": mean(abs(predicted(base_bank, r) - r["credit"]) for r in measured_base),
                   "updated_mae": mean(abs(predicted(bank, r) - r["credit"]) for r in measured_parent),
                   "paired_units": len(heldout), "intervention_pairs_per_unit": 2}
    write(out / "paired-calibration.json", calibration)
    examples = build_examples(live, sampler, accepted, bank, parent["sampler"], journal, args.workers)
    trained = train_arms(live, examples, seed, journal, ("uniform", "causal"), args.workers,
                         "revision2", parent["state"])
    models = {"parent": parent["sampler"], **{k: m["sampler"] for k, m in trained.items() if m["sampler"]}}
    dev = [r for r in roots if r.split in {"revision_dev", "revision_long", "revision_retention"}]
    score = evaluate(live, models, dev, seed, journal, args, lcd, lean, "revision2", out)
    result = summary(score, trained, "parent", "revision_dev")
    fsi(out, args, score, seed, "revision_dev", "uniform")
    return {"status": "complete" if len(models) == 3 else "incomplete", "trained": trained,
            "trajectory_count": len(accepted), "calibration": calibration, "evaluation": result}


def previous_ledgers(sources, journal):
    current = next(row for row in rows(journal.path) if row["event"] == "registration")
    histories = {}
    for source in sources:
        records = rows(source / "events.jsonl")
        if any(row["event"] == "free_tier_stop" for row in records):
            raise ValueError("a rate or billing stop forbids continuation from this ledger")
        registration = next(row for row in records if row["event"] == "registration")
        if (registration["roots_sha256"], registration["config"]) != (current["roots_sha256"], current["config"]):
            raise ValueError("resume requires the same root bundle and registration")
        histories[source] = records
    return histories


def resume_checkpoint_metadata(live, histories, roots, seed, journal):
    complete = {}
    for source, records in histories.items():
        schedules = [row for row in records if row["event"] == "schedule" and row["seed"] == seed
                     and row["revision"] == "revision1"]
        if not schedules:
            continue
        if any(row["batches_sha256"] != digest(schedule(roots, seed)) for row in schedules):
            raise ValueError("prior arm schedule differs from the registered run")
        for arm in ARMS:
            name = f"slt-bpd03-revision1-{seed}-{arm}"
            published = [row["sampler"] for row in records if row["event"] == "checkpoint" and row["name"] == name]
            saved = [row["state"] for row in records if row["event"] == "training_state" and row["name"] == name]
            if not published or not saved:
                continue
            if len(published) != 1 or len(saved) != 1 or arm in complete:
                raise ValueError("ambiguous checkpoint IDs for resumed arm")
            updates = [row for row in records if row["event"] == "optimizer_update" and row["seed"] == seed
                       and row["revision"] == "revision1" and row["arm"] == arm]
            if [row["step"] for row in updates] != list(range(1, UPDATES + 1)):
                raise ValueError("prior checkpoint has an incomplete optimizer ledger")
            live.check_weights(published[0])
            train_tokens = sum(row["train_tokens"] for row in updates)
            complete[arm] = {"arm": arm, "seed": seed, "revision": "revision1", "state": saved[0],
                             "sampler": published[0], "train_tokens": train_tokens,
                             "response_tokens": sum(row["response_tokens"] for row in updates), "updates": UPDATES}
            journal.emit("arm_reused", seed=seed, arm=arm, sampler=published[0],
                         train_tokens=train_tokens, source=str(source))
    return complete


def train_campaign(live, roots, args, lcd, lean, journal, out):
    bank = read_bank(args.credit, roots)
    train = [root for root in roots if root.split == "train"]
    dev = [root for root in roots if root.split in {"dev", "long", "retention"}]
    earlier = None
    histories = previous_ledgers(args.resume_training, journal)
    if histories:
        earlier = {row["root"]: row for records in histories.values() for row in records
                   if row["event"] == "weight_assignment" and row["source_revision"] == MODEL}
        if set(earlier) != {root.id for root in train}:
            raise ValueError("resume requires the complete frozen control-weight ledger")
    examples = build_examples(live, None if earlier else live.sampler(), train, bank, MODEL,
                              journal, args.workers, cached=earlier)
    all_results = {}
    for seed in SEEDS if args.second_seed else SEEDS[:1]:
        reused = resume_checkpoint_metadata(live, histories, examples, seed, journal)
        missing = tuple(arm for arm in ARMS if arm not in reused)
        fresh = train_arms(live, examples, seed, journal, missing, args.workers, "revision1") if missing else {}
        trained = {**reused, **fresh}
        write(out / f"training-{seed}.json", trained)
        models = {"base": None, **{k: m["sampler"] for k, m in trained.items() if m["sampler"]}}
        score = evaluate(live, models, dev, seed, journal, args, lcd, lean, "revision1", out)
        result = summary(score, trained, "base", "dev")
        fsi(out, args, score, seed, "dev", "shuffled")
        useful = (len(models) == 6 and result["primary_delta"] >= FLOOR - 1e-12
                  and result["delta_vs_uniform"] > 0 and result["retention_delta"] >= -FLOOR)
        result["revision_trigger"] = useful
        write(out / f"summary-{seed}.json", result)
        all_results[str(seed)] = result
        if useful and args.revision:
            revision = stage_d(live, roots, trained, args, lcd, lean, journal, out / f"revision-{seed}", seed)
            write(out / f"revision-result-{seed}.json", revision)
    write(out / "results.json", all_results)

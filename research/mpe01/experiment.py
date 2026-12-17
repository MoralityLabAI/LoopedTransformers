"""Paired CPU experiment, with development selection preceding confirmation."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product
import json
import math
from pathlib import Path
import platform
import statistics
from time import perf_counter, process_time

import torch
from torch.nn import functional as F

from .geometry import (
    Schedule, auxiliary, certify_policy, controls, effective_rank, masked_scores, privileged,
)
from .model import LoopedTransformer
from .resources import measurements
from .tasks import CLASSES, SPLITS, TASKS, digest, is_deeper, observable, rollout, split_cases, verified


ARMS = ("ordinary", "correct", "shuffled", "random", "loop", "quotient")
SEEDS = (7, 19, 41, 73, 101)
RATES = (0.003, 0.009)
DEPTH = 4
WIDTH = 24
BATCH = 24
QUAL_STEPS = 240


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def frozen_splits(tasks):
    splits = {task: split_cases(task) for task in tasks}
    manifest = {}
    for task, partitions in splits.items():
        manifest[task] = {}
        for split, cases in partitions.items():
            roots = sorted({c.root for c in cases})
            manifest[task][split] = {
                "cases": len(cases), "roots": len(roots), "deeper_cases": sum(map(is_deeper, cases)),
                "sha256": digest([(c.id, c.root, c.operation) for c in cases]),
                "root_sha256": digest(roots),
            }
    return splits, manifest


@dataclass
class Bank:
    cases: tuple
    tokens: torch.Tensor
    labels: torch.Tensor
    ops: torch.Tensor
    public: torch.Tensor
    mask: torch.Tensor
    extra: dict
    extra_mask: dict
    audit: dict


def ambiguity(features, answers):
    groups = defaultdict(Counter)
    for x, y in zip(features, answers):
        groups[x][y] += 1
    n = len(answers)
    return {
        "count": n, "distinct_signatures": len(groups),
        "empirical_lookup_accuracy": sum(max(g.values()) for g in groups.values()) / n,
        "conditional_label_entropy_bits": sum(
            sum(-f * math.log2(f / g.total()) for f in g.values()) for g in groups.values()
        ) / n,
    }


def make_bank(cases, audit=False):
    task = cases[0].task
    start = perf_counter()
    traces = [rollout(c) for c in cases]
    rollout_time = perf_counter() - start
    start = perf_counter()
    if not all(verified(c, t) for c, t in zip(cases, traces)):
        raise ValueError(f"{task} reference trace verification failed")
    verify_time = perf_counter() - start
    labels = [t.answer for t in traces]
    start = perf_counter()
    coordinates = [observable(c) for c in cases]
    length = len(cases[0].tokens) + 1
    width = len(coordinates[0][0][1])
    public = torch.zeros(len(cases), length, width)
    mask = torch.zeros(len(cases), length, dtype=torch.bool)
    for i, row in enumerate(coordinates):
        for pos, values in row:
            public[i, pos] = torch.tensor(values)
            mask[i, pos] = True
    public_time = perf_counter() - start
    extra, extra_mask, costs, leakage = {}, {}, {}, {}
    for mode in ("loop", "quotient"):
        start = perf_counter()
        rows = [
            [privileged(task, t, step, mode == "quotient") for step in range(1, DEPTH + 1)]
            for t in traces
        ]
        extra[mode] = torch.tensor(rows, dtype=torch.float32)
        extra_mask[mode] = torch.tensor([
            [step < len(t.states) for step in range(1, DEPTH + 1)] for t in traces
        ])
        costs[mode] = perf_counter() - start
        if audit:
            leakage[mode] = ambiguity(
                [tuple(row[:len(t.states) - 1]) for row, t in zip(rows, traces)], labels
            )
    audit_result = {}
    if audit:
        audit_result = {
            "milliseconds_per_case": {
                name: 1000 * seconds / len(cases)
                for name, seconds in {"reference_policy": rollout_time, "independent_verify": verify_time,
                                     "correct": public_time, **costs}.items()
            },
            "leakage": {"correct": ambiguity(
                [(c.operation, row) for c, row in zip(cases, coordinates)], labels
            ), **leakage},
            "quotient_enumeration": certify_policy(traces),
            "materialized_target_bytes": {
                name: tensor.numel() * tensor.element_size() + m.numel() * m.element_size()
                for name, tensor, m in [
                    ("correct", public, mask),
                    *((name, tensor, extra_mask[name]) for name, tensor in extra.items()),
                ]
            },
        }
    return Bank(cases, torch.tensor([c.tokens for c in cases]), torch.tensor(labels),
                torch.tensor([c.operation for c in cases]), public, mask, extra, extra_mask, audit_result)


@torch.no_grad()
def evaluate(model, bank, loops, noise=None, diagnostics=False):
    predictions, by_loop = [], [[] for _ in range(loops)]
    site_rows = [[] for _ in range(loops)]
    for i in range(0, len(bank.cases), 64):
        sl = slice(i, i + 64)
        logits, states = model(bank.tokens[sl], loops, None if noise is None else noise[sl])
        predictions.append(logits.argmax(1) == bank.labels[sl])
        if diagnostics:
            for layer, hidden in enumerate(states):
                by_loop[layer].append(hidden[:, 0])
                site_rows[layer].append(hidden[bank.mask[sl]])
    hits = torch.cat(predictions)
    result = {"accuracy": hits.float().mean().item()}
    if diagnostics:
        result["correctness"] = "".join(str(int(v)) for v in hits)
        result["loops"] = []
        for layer, vectors in enumerate(by_loop):
            hidden = torch.cat(vectors)
            public = bank.public[bank.mask]
            ops = bank.ops[:, None].expand_as(bank.mask)[bank.mask]
            sites = torch.cat(site_rows[layer])
            scores = masked_scores(sites[:, None], public[:, None], ops, torch.ones_like(ops[:, None], dtype=torch.bool))
            entry = {
                "readout_accuracy": (model.final(hidden).argmax(1) == bank.labels).float().mean().item(),
                "readout_effective_rank": effective_rank(hidden),
                "concept_effective_rank": effective_rank(sites),
                "correct_concept_cka": torch.stack(scores).mean().item() if scores else None,
            }
            if layer < DEPTH:
                for mode in ("loop", "quotient"):
                    scores = masked_scores(
                        hidden[:, None], bank.extra[mode][:, layer:layer + 1], bank.ops,
                        bank.extra_mask[mode][:, layer:layer + 1],
                    )
                    entry[f"{mode}_cka"] = torch.stack(scores).mean().item() if scores else None
            result["loops"].append(entry)
    return result


def robustness(model, bank):
    # Common random directions across arms/LRs/seeds, independent of training RNG.
    noise = torch.randn(len(bank.cases), 1, WIDTH, generator=torch.Generator().manual_seed(24019))
    clean, corrupt = {}, {}
    for depth in (1, DEPTH, DEPTH + 2, DEPTH + 4):
        clean[str(depth)] = evaluate(model, bank, depth, diagnostics=True)
        corrupt[str(depth)] = evaluate(model, bank, depth, noise, diagnostics=True)
    # Recovery conditions on examples that the perturbation broke at its injection loop.
    broken = [i for i, (a, b) in enumerate(zip(clean["1"]["correctness"], corrupt["1"]["correctness"]))
              if a == "1" and b == "0"]
    later = [i for i in broken if clean[str(DEPTH)]["correctness"][i] == "1"]
    recovered = sum(corrupt[str(DEPTH)]["correctness"][i] == "1" for i in later)
    return {
        "clean": clean, "corrupt": corrupt, "broken_at_injection": len(broken),
        "clean_correct_at_trained_depth_after_break": len(later), "recovered": recovered,
        "corruption_gap_change": (
            clean["1"]["accuracy"] - corrupt["1"]["accuracy"]
            - clean[str(DEPTH)]["accuracy"] + corrupt[str(DEPTH)]["accuracy"]
        ),
    }


def train(task, arm, seed, lr, steps, train_bank, dev, target, checkpoints, adaptive=False):
    torch.manual_seed(seed)
    model = LoopedTransformer(train_bank.tokens.shape[1], CLASSES[task], WIDTH)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    schedule = Schedule(steps, adaptive=adaptive)
    batch_rng = torch.Generator().manual_seed(seed + 10000)
    token_unit = (train_bank.tokens.shape[1] + 1) * BATCH
    eval_steps = {0, schedule.deadline - 1, schedule.deadline, steps, *range(0, steps, max(1, steps // 12))}
    curve, times = [], Counter()
    auxiliaries, active_steps = [], []
    since = perf_counter()
    for step in range(steps + 1):
        if step in eval_steps:
            dev_score = evaluate(model, dev, DEPTH)["accuracy"]
            curve.append({"step": step, "tokens": step * token_unit, "accuracy": dev_score})
        if step == steps:
            break
        batch = torch.randint(len(train_bank.cases), (BATCH,), generator=batch_rng)
        logits, hidden = model(train_bank.tokens[batch], DEPTH)
        labels = train_bank.labels[batch]
        task_loss = F.cross_entropy(logits, labels)
        coefficient = schedule.coefficient(step) if arm != "ordinary" else 0.0
        if coefficient:
            old = perf_counter()
            extra = train_bank.extra[arm][batch] if arm in train_bank.extra else None
            extra_mask = train_bank.extra_mask[arm][batch] if extra is not None else None
            aux = auxiliary(hidden, target[batch], train_bank.mask[batch], train_bank.ops[batch], extra, extra_mask)
            times["auxiliary_forward_seconds"] += perf_counter() - old
            auxiliaries.append(aux.detach())
            active_steps.append(step)
            loss = task_loss + coefficient * aux
        else:
            loss = task_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if adaptive:
            was_stopped = schedule.stopped
            schedule.update((logits.detach().argmax(1) == labels).float().mean().item())
            if coefficient and schedule.stopped and not was_stopped:
                eval_steps.add(step + 1)
    checkpoint = checkpoints / f"{task}-{arm}-{seed}-{lr}.pt"
    torch.save(model.state_dict(), checkpoint)
    area = sum(
        (b["tokens"] - a["tokens"]) * (a["accuracy"] + b["accuracy"]) / 2
        for a, b in zip(curve, curve[1:])
    ) / (steps * token_unit)
    withdrawal = 1 + active_steps[-1] if active_steps else schedule.deadline
    before = next((x["accuracy"] for x in curve if x["step"] == withdrawal), None)
    return {
        "task": task, "arm": arm, "seed": seed, "lr": lr, "tokens": steps * token_unit,
        "parameters": sum(p.numel() for p in model.parameters()), "dev_curve": curve, "dev_auc": area,
        "dev_final": curve[-1]["accuracy"],
        "dev_tokens_to_80_percent": next((x["tokens"] for x in curve if x["accuracy"] >= 0.8), None),
        "withdrawal_step": withdrawal, "dev_at_withdrawal": before,
        "retention_change": curve[-1]["accuracy"] - before if before is not None else None,
        "active_steps": len(active_steps), "mean_aux_loss": torch.stack(auxiliaries).mean().item() if auxiliaries else None,
        "seconds": perf_counter() - since, "checkpoint": checkpoint.name, **times,
    }


def select_rates(runs, tasks, arms, rates):
    return {
        task: {
            arm: max(rates, key=lambda lr: (
                statistics.mean(r["dev_auc"] for r in runs
                                if (r["task"], r["arm"], r["lr"]) == (task, arm, lr)), -lr
            ))
            for arm in arms
        }
        for task in tasks
    }


def run(out: Path, smoke=False, adaptive=False):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    start_wall, start_cpu = perf_counter(), process_time()
    tasks, arms = TASKS, ARMS
    steps, seeds, rates = (8, SEEDS[:1], RATES[:1]) if smoke else (QUAL_STEPS, SEEDS, RATES)
    out.mkdir(parents=True, exist_ok=False)
    checkpoints = out / "checkpoints"
    checkpoints.mkdir()
    splits, manifest = frozen_splits(tasks)
    protocol = {
        "smoke": smoke, "adaptive": adaptive, "steps": steps, "seeds": seeds, "rates": rates, "tasks": tasks,
        "arms": arms, "depth": DEPTH, "batch": BATCH, "width": WIDTH, "splits": manifest,
        "torch": torch.__version__, "platform": platform.platform(), "python": platform.python_version(),
    }
    write_json(out / "protocol.json", protocol)
    runs, priors = [], {}
    with (out / "development.jsonl").open("x", encoding="utf-8", newline="\n") as log:
        for task in tasks:
            train_bank = make_bank(tuple(c for c in splits[task]["train"] if not is_deeper(c)), audit=True)
            dev = make_bank(tuple(c for c in splits[task]["dev"] if not is_deeper(c)))
            priors[task] = train_bank.audit
            targets = {}
            for arm in arms:
                start = perf_counter()
                targets[arm] = controls(train_bank.public, train_bank.ops, arm)
                if arm in ("shuffled", "random"):
                    priors[task]["milliseconds_per_case"][arm] = (
                        1000 * (perf_counter() - start) / len(train_bank.cases)
                    )
            for seed, lr, arm in product(seeds, rates, arms):
                row = train(task, arm, seed, lr, steps, train_bank, dev, targets[arm], checkpoints, adaptive)
                runs.append(row)
                log.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
                log.flush()
            print(f"{task}: {len(seeds) * len(rates) * len(arms)} development fits complete", flush=True)
    selection = select_rates(runs, tasks, arms, rates)
    write_json(out / "selection.json", selection)
    # All rates and controls are fixed before any confirmation labels are evaluated.
    readout = "dev" if smoke else "confirm"
    with (out / "confirmation.jsonl").open("x", encoding="utf-8", newline="\n") as log:
        for task in tasks:
            confirm = make_bank(tuple(c for c in splits[task][readout] if not is_deeper(c)))
            deeper = make_bank(tuple(c for c in splits[task][readout] if is_deeper(c))) if task == "pointer" else None
            write_json(out / f"{task}-confirm-order.json", {
                "ordinary_horizon": [c.id for c in confirm.cases],
                "extended_horizon": [c.id for c in deeper.cases] if deeper else [],
            })
            model = LoopedTransformer(confirm.tokens.shape[1], CLASSES[task], WIDTH)
            for fit in (r for r in runs if r["task"] == task):
                model.load_state_dict(torch.load(checkpoints / fit["checkpoint"], map_location="cpu", weights_only=True))
                row = {k: fit[k] for k in ("task", "arm", "seed", "lr")}
                row["selected"] = fit["lr"] == selection[task][fit["arm"]]
                row["within_horizon"] = robustness(model, confirm)
                if deeper:
                    row["extended_horizon"] = robustness(model, deeper)
                log.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            print(f"{task}: confirmation complete", flush=True)
    write_json(out / "priors.json", priors)
    write_json(out / "resources.json", {
        **measurements(), "wall_seconds": perf_counter() - start_wall, "cpu_seconds": process_time() - start_cpu,
        "fits": len(runs), "threads": 1,
    })

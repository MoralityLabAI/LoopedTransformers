"""Algebra-matched supplemental CPU positive control on a fresh cyclic group."""

from itertools import combinations_with_replacement, product
import math
from pathlib import Path
import random
from time import perf_counter

import torch
from torch.nn import functional as F

from .experiment import SEEDS, write_json
from .geometry import centered_cka
from .resources import measurements
from .tasks import digest


MODULUS = 31
ARMS = ("ordinary", "correct", "shuffled", "random")
RATES = (0.03, 0.08)
STEPS = 220


def _points(angles):
    return torch.stack((angles.cos(), angles.sin()), dim=1)


def _splits():
    pairs = sorted(combinations_with_replacement(range(MODULUS), 2), key=lambda p: digest(("mpe01-c31", p)))
    seen = set()
    coverage = []
    for pair in pairs:
        if set(pair) - seen:
            coverage.append(pair)
            seen.update(pair)
    remainder = [pair for pair in pairs if pair not in coverage]
    num = 42 - len(coverage)
    return dict(train=coverage + remainder[:num], dev=remainder[num:num + 100], confirm=remainder[num + 100:])


def _fit(arm, seed, rate, train, dev, target, anchors):
    rng = torch.Generator().manual_seed(seed)
    angles = torch.nn.Parameter((torch.rand(MODULUS, generator=rng) - 0.5) * math.tau)
    opt = torch.optim.Adam([angles], lr=rate)
    steps = (0, *range(10, STEPS + 1, 10), 132)
    curve = {}
    for i in range(STEPS + 1):
        if i in steps:
            curve[i] = _accuracy(angles.detach(), dev, anchors)
        if i == STEPS:
            break
        sums = angles[train].sum(1)
        logits = 12 * (_points(sums) @ anchors.T)
        loss = F.cross_entropy(logits, train.sum(1).remainder(MODULUS))
        if arm != "ordinary" and 11 <= i < 132:
            loss = loss + 12 * (1 - centered_cka(_points(angles[train].flatten()), target[train].flatten(0, 1)))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    ordered = sorted(curve)
    auc = sum((b - a) * (curve[b] + curve[a]) / 2 for a, b in zip(ordered, ordered[1:])) / STEPS
    return angles.detach(), {"arm": arm, "seed": seed, "lr": rate, "curve": curve, "dev_auc": auc}


def _accuracy(angles, cases, anchors):
    logits = _points(angles[cases].sum(1)) @ anchors.T
    return (logits.argmax(1) == cases.sum(1).remainder(MODULUS)).float().mean().item()


def run(out: Path):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    splits = _splits()
    write_json(out / "protocol.json", {
        "arms": ARMS, "seeds": SEEDS, "rates": RATES, "steps": STEPS, "modulus": MODULUS,
        "presented_tokens": 3 * len(splits["train"]) * STEPS,
        "partitions": {k: {"size": len(v), "sha256": digest(v)} for k, v in splits.items()},
    })
    train, dev = (torch.tensor(splits[k]) for k in ("train", "dev"))
    anchors = _points(torch.arange(MODULUS) * (math.tau / MODULUS))
    perm = list(range(MODULUS))
    random.Random(88).shuffle(perm)
    targets = {"correct": anchors, "shuffled": anchors[perm],
               "random": torch.randn((MODULUS, 2), generator=torch.Generator().manual_seed(88))}
    fits = [
        _fit(arm, seed, lr, train, dev, targets.get(arm), anchors)
        for arm, seed, lr in product(ARMS, SEEDS, RATES)
    ]
    confirm = torch.tensor(splits["confirm"])
    rows = [{**row, "confirm_accuracy": _accuracy(angles, confirm, anchors)} for angles, row in fits]
    write_json(out / "results.json", rows)
    write_json(out / "resources.json", {**measurements(), "wall_seconds": perf_counter() - start})

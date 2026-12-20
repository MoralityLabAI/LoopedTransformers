"""Train two action rankers on exactly the same checked teacher decisions."""

import json
from pathlib import Path

import torch
from torch import nn

from lcgrt_v3.lean_hybrid.fit import Loop, optimize

from .graph import OPS, moves, targets, valid

METHODS = ("edit", "linear", "loop")


def distance(u, v):
    row = list(range(len(v) + 1))
    for i, x in enumerate(u):
        new = [i + 1]
        for j, y in enumerate(v):
            new.append(min(new[-1] + 1, row[j + 1] + 1, row[j] + (x != y)))
        row = new
    return row[-1]


def edge_match(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def features(u, w, v, rule):
    p, op = rule
    gap = len(w) - len(v)
    d = distance(w, v)
    delta = [w.count(x) - v.count(x) for x in OPS]
    return [
        d,
        d - distance(u, v),
        gap,
        abs(gap),
        len(w),
        len(v),
        edge_match(w, v),
        edge_match(w[::-1], v[::-1]),
        p,
        len(u) - p,
        *delta,
        *map(abs, delta),
        sum(abs(n) for n in delta),
        sum(x == y for x, y in zip(w, v)),
        sum(x == y for x, y in zip(w[::-1], v[::-1])),
        *(int(op.startswith(k)) for k in ("raise", "ins", "del", "dup", "squash")),
    ]


def workers():
    return {"linear": nn.Linear(26, 1), "loop": Loop(width=20)}


def fit(root):
    paths = json.loads((root / "train.json").read_text())
    held = targets()
    if (
        len(paths) != 3000
        or len({(p[0], p[-1]) for p in paths}) != 3000
        or any((w, p[-1]) in held for p in paths for w in p[:-1])
        or not all(valid(p[0], p[-1], p) for p in paths)
    ):
        raise ValueError("Invalid training set")
    data = []
    for path in paths:
        u, v = path[0], path[-1]
        opts = moves(u, max(len(u), len(v)) + 1)
        data.append(([features(u, w, v, r) for w, r in opts.items()], list(opts).index(path[1])))
    mask = torch.zeros((len(data), max(len(x) for x, _ in data)), dtype=torch.bool)
    x = torch.zeros((*mask.shape, 26))
    y = torch.zeros_like(mask, dtype=torch.float32)
    for i, (feats, label) in enumerate(data):
        mask[i, : len(feats)] = True
        x[i, : len(feats)] = torch.tensor(feats)
        y[i, label] = 1
    torch.manual_seed(53)
    models = workers()
    for k, m in models.items():
        optimize(m, x, mask, y, 10, 53)
        print(k, sum(p.numel() for p in m.parameters()))
    torch.save({k: m.state_dict() for k, m in models.items()}, root / "workers.pt")


class Ranker:
    def __init__(self, root):
        self.models = workers()
        weights = torch.load(root / "workers.pt", map_location="cpu", weights_only=True)
        for k, m in self.models.items():
            m.load_state_dict(weights[k])
            m.eval()

    @torch.inference_mode()
    def search(self, u, v, method):
        limit = max(len(u), len(v)) + 1
        path = [u]
        for _ in range(8):
            a = path[-1]
            opts = {w: r for w, r in moves(a, limit).items() if w not in path}
            if v in opts:
                return path + [v]
            if not opts:
                break
            if method == "edit":
                best = min(opts, key=lambda w: distance(w, v))
            else:
                x = torch.tensor([features(a, w, v, r) for w, r in opts.items()], dtype=torch.float32)
                scores = (
                    self.models["linear"](x).flatten()
                    if method == "linear"
                    else self.models["loop"](x, torch.ones(len(opts), dtype=torch.bool))
                )
                best = list(opts)[int(scores.argmax())]
            path.append(best)
        return path


if __name__ == "__main__":
    import sys

    fit(Path(sys.argv[1]))

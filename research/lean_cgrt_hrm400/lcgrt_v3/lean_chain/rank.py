"""Name-invariant local scoring. Inputs contain the statement and current proof state only."""

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from .corpus import SEED, digest, require_check, save, teachers, training_source
from .search import enabled

DIM = 22
EPOCHS = 14
TRAINED = ("linear", "mlp", "loop")


class Features:
    def __init__(self, g):
        self.g = g
        self.uses = defaultdict(list)
        # Backwards distance under relaxed conjunctions. It cannot authorize a proof step.
        links = defaultdict(set)
        for e in g.edges:
            for a in e.needs:
                self.uses[a].append(e)
                links[e.head].add(a)
        d = {g.goal: 0}
        q = deque([g.goal])
        while q:
            a = q.popleft()
            for b in links[a]:
                if b not in d:
                    d[b] = d[a] + 1
                    q.append(b)
        self.dist = d

    def matrix(self, known, opts):
        g = self.g
        t = g.goal
        # How many remaining steps can a new fact enable? Do not run the teacher.
        matrix = []
        for i in opts:
            e = g.edges[i]
            a = e.head
            args = a[1:]
            live = [w for w in self.uses[a] if w.head not in known]
            unlock = {w.head for w in live if all(x == a or x in known for x in w.needs)}
            soon = {w.head for w in live if len({x for x in w.needs if x != a and x not in known}) == 1}
            d = self.dist.get(a, 100)
            matrix.append(
                [
                    a[0] == t[0],
                    len(args) == 2,
                    args[0] == args[-1],
                    args[0] == t[1],
                    args[-1] == t[-1],
                    args[0] == t[-1],
                    args[-1] == t[1],
                    len(set(args) & set(t[1:])) / 2,
                    len(e.needs) / 3,
                    any(x[0] == a[0] for x in e.needs),
                    any(x[0] == t[0] for x in e.needs),
                    all(x in g.facts for x in e.needs),
                    d == 1,
                    d == 2,
                    1 / (1 + d),
                    min(len(unlock), 8) / 8,
                    t in unlock,
                    t in soon,
                    any(x[0] == t[0] for x in unlock),
                    sum(1 for x in unlock if x[1] == t[1] or x[-1] == t[-1]) / max(len(unlock), 1),
                    any(self.dist.get(x, 100) < d for x in unlock),
                    min(len(soon), 8) / 8,
                ]
            )
        return torch.tensor(matrix, dtype=torch.float32)


class Ranker(nn.Module):
    """Shared answer/latent states with candidate pooling, or a feed-forward control."""

    def __init__(self, mode, width=24):
        super().__init__()
        self.mode = mode
        if mode == "loop":
            self.encode = nn.Linear(DIM, width)
            self.update = nn.Sequential(nn.Linear(width, width * 2), nn.GLU(), nn.Linear(width, width))
            self.pool = nn.Linear(width, width, bias=False)
            self.read = nn.Linear(width, 1)
        elif mode == "linear":
            self.read = nn.Linear(DIM, 1)
        elif mode == "mlp":
            self.read = nn.Sequential(
                nn.Linear(DIM, 43), nn.SiLU(), nn.Linear(43, 43), nn.SiLU(), nn.Linear(43, 1)
            )
        else:
            raise ValueError(mode)

    def step(self, h):
        return F.rms_norm(h + self.update(h), (h.shape[-1],), eps=1e-5)

    def forward(self, x, mask):
        if self.mode == "loop":
            x = self.encode(x)
            y = z = torch.zeros_like(x)
            for _ in range(2):
                for _ in range(2):
                    z = self.step(x + z + y)
                weights = self.read(z).squeeze(-1).masked_fill(~mask, -1e4).softmax(-1)
                context = (weights.unsqueeze(-1) * z).sum(1, keepdim=True)
                y = self.step(y + z + self.pool(context))
            x = y
        return self.read(x).squeeze(-1).masked_fill(~mask, -1e4)


@torch.inference_mode()
def choose(model, matrix):
    mask = torch.ones((1, len(matrix)), dtype=torch.bool)
    return int(model(matrix[None], mask).argmax())


def batch():
    rows = []
    for _, _, g, order in teachers():
        known = set(g.facts)
        encode = Features(g)
        left = {g.edges[i].head for i in order}
        for i in order:
            opts = enabled(g, known)
            heads = [g.edges[j].head for j in opts]
            gold = [h in left for h in heads]
            if g.goal not in heads and not all(gold):
                if not any(gold):
                    raise ValueError("Missing teacher step")
                rows.append((encode.matrix(known, opts), torch.tensor(gold)))
            known.add(g.edges[i].head)
            left.remove(g.edges[i].head)
    width = max(len(x) for x, _ in rows)
    x = torch.zeros(len(rows), width, DIM)
    mask = torch.zeros(len(rows), width, dtype=torch.bool)
    target = torch.zeros_like(mask)
    for i, (feats, gold) in enumerate(rows):
        x[i, : len(feats)] = feats
        mask[i, : len(feats)] = True
        target[i, : len(feats)] = gold
    return x, mask, target


def fit(folder):
    receipt = require_check(folder, "train", training_source())
    features, mask, gold = batch()
    meta = {"source": receipt["sha256"], "seed": SEED, "decisions": len(gold), "epochs": EPOCHS, "models": {}}
    for mode in TRAINED:
        torch.manual_seed(SEED)
        model = Ranker(mode)
        opt = torch.optim.AdamW(model.parameters(), lr=0.03 if mode == "linear" else 0.003)
        history = []
        for _ in range(EPOCHS):
            total = 0
            for idx in torch.randperm(len(gold)).split(32):
                scores = model(features[idx], mask[idx])
                logp = scores.log_softmax(-1).masked_fill(~gold[idx], -1e4)
                loss = -torch.logsumexp(logp, -1).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                total += float(loss.detach()) * len(idx)
            history.append(total / len(gold))
        weights = {k: v.detach().tolist() for k, v in model.state_dict().items()}
        path = folder / (mode + ".json")
        save(path, weights)
        count = sum(p.numel() for p in model.parameters())
        meta["models"][mode] = {"n": count, "loss": history, "sha256": digest(path.read_bytes().decode())}
        print(mode, count, len(gold), history[0], history[-1], flush=True)
    save(folder / "fit.json", meta)


def load(folder, mode):
    meta = json.loads((folder / "fit.json").read_bytes())
    payload = (folder / (mode + ".json")).read_bytes().decode()
    if digest(payload) != meta["models"][mode]["sha256"]:
        raise ValueError("Weight mismatch")
    model = Ranker(mode)
    model.load_state_dict({k: torch.tensor(v) for k, v in json.loads(payload).items()})
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Nonfinite checkpoint")
    return model.eval()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    t = perf_counter()
    torch.set_num_threads(2)
    fit(p.parse_args().folder)
    print("seconds", perf_counter() - t)

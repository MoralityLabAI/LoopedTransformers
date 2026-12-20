"""A local Mathlib premise index built from names and type dependencies only."""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.leandojo_gym.bridge import AntiCheatFilter, SealGuard

from .mine import training_set
from .split import save

ALLOWED = (
    "Mathlib.RingTheory.",
    "Mathlib.LinearAlgebra.",
    "Mathlib.Topology.",
    "Mathlib.FieldTheory.",
    "Mathlib.Order.",
    "Mathlib.Analysis.Normed.",
    "Mathlib.GroupTheory.Subgroup.",
    "Mathlib.Data.Finset.",
    "Mathlib.Data.Set.",
    "Mathlib.CategoryTheory.Limits.",
    "Mathlib.Geometry.",
)
IDENT = re.compile(r"[A-Za-z_][A-Za-z_0-9']*(?:\.[A-Za-z_][A-Za-z_0-9']*)*")
STOP = {
    "inst",
    "type",
    "this",
    "fun",
    "theorem",
    "lemma",
    "where",
    "forall",
    "have",
    "with",
    "from",
    "true",
    "false",
    "prop",
    "sort",
    "root",
    "nonempty",
    "not",
    "and",
    "for",
    "let",
    "classical",
    "one",
    "zero",
}
K = 32
D = 16


@lru_cache(maxsize=100000)
def words(text):
    parts = set()
    for token in IDENT.findall(text):
        for name in token.split("."):
            parts.add(name.lower())
            parts.update(k.lower() for k in re.split("_|(?<=[a-z])(?=[A-Z])", name))
    return frozenset(w for w in parts if len(w) > 2 and w not in STOP and not w.startswith("inst"))


def admitted(name, module):
    return (
        module.startswith(ALLOWED)
        and IDENT.fullmatch(name)
        and not AntiCheatFilter.violation(name)
        and not re.search(r"(?:^|\.)(?:eq_\d+|eq_def|_private|match_\d+|proof_\d+|inst[A-Z])", name)
    )


def entries(path):
    guard = SealGuard()
    with path.open(encoding="utf8") as f:
        for line in f:
            name, (module, deps) = json.loads(line)
            if not admitted(name, module):
                continue
            guard.assert_allowed_task(name, module.replace(".", "/") + ".lean", "dev_train")
            yield name, module, deps


class Library:
    def __init__(self, path):
        self.names = []
        self.modules = []
        self.deps = []
        self.index = {}
        postings = defaultdict(list)
        for name, module, deps in entries(path):
            i = len(self.names)
            if name in self.index:
                raise ValueError("Duplicate theorem")
            self.names.append(name)
            self.index[name] = i
            self.modules.append(module)
            terms = set().union(*(words(d) for d in deps))
            self.deps.append(terms)
            for w in terms | words(name):
                postings[w].append(i)
        if not self.names:
            raise ValueError("No theorems")
        self.idf = {w: math.log((len(self.names) + 1) / (len(ids) + 1)) for w, ids in postings.items()}
        self.post = {w: np.asarray(ids, dtype=np.int32) for w, ids in postings.items()}
        self.name_post = defaultdict(list)
        for i, name in enumerate(self.names):
            for w in words(name):
                self.name_post[w].append(i)
        self.name_post = {w: np.array(ids, dtype=np.int32) for w, ids in self.name_post.items()}

    def candidates(self, title, target, variables):
        query = words(target)
        context = words(" ".join(t for _, t in variables))
        title = words(title.split(".")[-1])
        scores = np.zeros(len(self.names), np.float32)
        weights = {
            w: (2.5 * (w in title) + 2 * (w in query) + 0.45 * (w in context)) * self.idf[w]
            for w in sorted((query | title | context) & self.post.keys())
        }
        for w, v in weights.items():
            scores[self.post[w]] += v
            if w in self.name_post:
                scores[self.name_post[w]] += 0.65 * v
        if not weights:
            return [], np.empty((0, D), np.float32)
        top = np.argsort(-scores, kind="stable")[:K]
        rows = []
        ids = []
        for rank, i in enumerate(top):
            if scores[i] <= 0:
                break
            ids.append(int(i))
            label = self.names[i]
            names = words(label)
            suffix = words(label.split(".")[-1])
            deps = self.deps[i]
            features = [scores[i] / max(1.0, scores[top[0]]), 1 / (1 + rank), len(deps) / 25, len(names) / 10]
            for source in (title, query, context):
                for row in (suffix, names, deps):
                    features.append(len(source & row) / max(1, len(row | source)))
            features.extend(
                [
                    float(suffix == title),
                    float(label.split(".")[-1] in target),
                    sum(self.idf.get(w, 0) for w in names & title) / 40,
                ]
            )
            rows.append(features)
        return ids, np.array(rows, dtype=np.float32)


class Ranker(nn.Module):
    """A shared residual update conditions each candidate on the current shortlist."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(D, 24)
        self.update = nn.Linear(24 * 3, 24 * 2)
        self.read = nn.Linear(24, 1)

    def forward(self, x, mask):
        src = self.encoder(x)
        z = torch.zeros_like(src)
        for _ in range(4):
            pooled = (z * mask[..., None]).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp_min(1)[
                ..., None
            ]
            a, b = self.update(torch.cat([src, z, pooled.expand_as(z)], -1)).chunk(2, -1)
            z = F.rms_norm(z + a * b.sigmoid(), (24,), eps=1e-5)
        return (self.read(z).squeeze(-1) + x[..., 0]).masked_fill(~mask, -1e4)


def references(library, actions):
    # Exact qualified names only. References are labels for training or offline scoring.
    return {n for t in actions for n in IDENT.findall(t) if "." in n and n in library.index}


def tensors(data):
    x = torch.zeros(len(data), K, D)
    y = torch.zeros(len(data), K)
    mask = torch.zeros(len(data), K, dtype=torch.bool)
    for i, (feat, pos) in enumerate(data):
        x[i, : len(pos)] = torch.from_numpy(feat)
        y[i, : len(pos)] = torch.tensor(pos, dtype=torch.float32)
        mask[i, : len(pos)] = True
    return x, mask, y


def train(folder, index, out):
    torch.manual_seed(71)
    lib = Library(index)
    data = []
    seen = set()
    counts = Counter()
    for p, actions in training_set(folder):
        seen.add(p.module)
        relevant = references(lib, actions)
        counts["tasks"] += 1
        counts["references"] += len(relevant)
        if not relevant:
            continue
        ids, feat = lib.candidates(p.name, p.header, [])
        pos = [lib.names[i] in relevant for i in ids]
        if any(pos):
            data.append((feat, pos))
            counts["shortlisted"] += sum(pos)
    if len(data) < 2:
        raise ValueError("Insufficient positive examples")
    x, mask, y = tensors(data)
    y = y / y.sum(-1, keepdim=True)
    model = Ranker()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.05)
    for _ in range(35):
        logits = model(x, mask)
        loss = F.cross_entropy(logits, y)
        if not torch.isfinite(loss):
            raise ArithmeticError("Non-finite training loss")
        opt.zero_grad()
        loss.backward()
        opt.step()
    out.mkdir(exist_ok=False, parents=True)
    torch.save(model.state_dict(), out / "ranking.pt")
    stats = {
        "index_sha256": sha(index),
        "training_sha256": sha(folder / "training.json"),
        "names": len(lib.names),
        "fitted": len(data),
        "modules": sorted(seen),
        "ranker_sha256": sha(out / "ranking.pt"),
        "parameters": sum(p.numel() for p in model.parameters()),
        **counts,
    }
    save(out / "ranking.json", stats)
    print({k: v for k, v in stats.items() if k != "modules"})


def load(index, path):
    meta = json.loads(path.with_suffix(".json").read_bytes())
    if sha(index) != meta["index_sha256"] or sha(path) != meta["ranker_sha256"]:
        raise ValueError("Index or ranker mismatch")
    net = Ranker()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return Library(index), net.eval()


@torch.inference_mode()
def rank(lib, net, title, target, variables, learned):
    ids, feat = lib.candidates(title, target, variables)
    if learned and ids:
        values = net(torch.from_numpy(feat[None]), torch.ones((1, len(ids)), dtype=torch.bool))[0]
        order = values.argsort(descending=True, stable=True).tolist()
        # Preserve a lexical contribution when the training distribution is small.
        positions = {i: r for r, i in enumerate(order)}
        ids = [ids[i] for i in sorted(range(len(ids)), key=lambda j: positions[j] + 0.35 * j)]
    return [{"name": lib.names[i], "source": lib.modules[i]} for i in ids]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("folder", "index", "out"):
        parser.add_argument(name, type=Path)
    train(**vars(parser.parse_args()))

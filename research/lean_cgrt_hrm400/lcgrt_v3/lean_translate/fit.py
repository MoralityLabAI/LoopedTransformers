"""Small classifiers over the vocabulary exported by Lean. Fit on CPU only."""

import json
import re
import sys
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .lexicon import ORDERS, samples, vocab

WIDTH = 32
FEATURES = 1024
SEED = 113
KINDS = ("linear", "single", "double")
EPOCHS = 110


@lru_cache(maxsize=8192)
def bucket(key):
    return int.from_bytes(sha256(key.encode()).digest()[:4], "little") % FEATURES


def features(text):
    words = re.findall("[a-z]+", text.lower())
    x = torch.zeros(FEATURES)
    for w in words:
        x[bucket("w:" + w)] += 2
        term = "^" + w + "$"
        for n in (3, 4):
            for i in range(len(term) - n + 1):
                x[bucket(term[i : i + n])] += 0.55
    for i, w in enumerate(words):
        for v in words[i + 1 : i + 5]:
            x[bucket(w + "<" + v)] += 1.7
    return F.normalize(x, dim=0)


class Reader(nn.Module):
    def __init__(self, kind, count):
        super().__init__()
        self.kind = kind
        if kind != "linear":
            self.embed = nn.Linear(FEATURES, WIDTH)
            self.mix = nn.Sequential(nn.Linear(WIDTH, 2 * WIDTH), nn.SiLU(), nn.Linear(2 * WIDTH, WIDTH))
        self.head = nn.Linear(FEATURES if kind == "linear" else WIDTH, count)

    def step(self, state, context):
        return F.rms_norm(state + self.mix(state + context), (WIDTH,), eps=1e-5)

    def forward(self, x):
        if self.kind == "linear":
            return self.head(x)
        anchor = F.rms_norm(self.embed(x), (WIDTH,), eps=1e-5)
        y = torch.zeros_like(anchor)
        z = torch.zeros_like(anchor)
        for _ in range(2):
            if self.kind == "double":
                for _ in range(2):
                    z = self.step(z, anchor + y)
                y = self.step(y, z)
            else:
                for _ in range(3):
                    y = self.step(y, anchor)
        return self.head(y)


def data(order):
    names = list(ORDERS if order else vocab())
    rows = list(samples(order))
    return (
        names,
        torch.stack([features(t) for t, _ in rows]),
        torch.tensor([names.index(k) for _, k in rows]),
    )


def train(root):
    torch.set_num_threads(1)
    root.mkdir(exist_ok=True, parents=True)
    report = {}
    for order in (False, True):
        names, x, y = data(order)
        for kind in KINDS:
            torch.manual_seed(SEED + int(order))
            net = Reader(kind, len(names))
            fitting = torch.optim.AdamW(net.parameters(), lr=0.04 if kind == "linear" else 0.005)
            losses = []
            for epoch in range(EPOCHS):
                loss = F.cross_entropy(net(x), y)
                if epoch in (0, 9, 49, EPOCHS - 1):
                    losses.append(loss.item())
                fitting.zero_grad()
                loss.backward()
                fitting.step()
            stem = kind + str(int(order))
            weights = root / (stem + ".pt")
            with weights.open("xb") as handle:
                torch.save(net.state_dict(), handle)
            report[stem] = {
                "parameters": sum(p.numel() for p in net.parameters()),
                "loss": losses,
                "fit_exact": int((net(x).argmax(1) == y).sum()),
                "size": len(y),
                "sha256": sha256(weights.read_bytes()).hexdigest(),
            }
    with (root / "training.json").open("x") as out:
        json.dump(report, out, indent=2)
    print(json.dumps(report))


class Rankers:
    def __init__(self, root):
        self.dataset = {i: data(i) for i in (False, True)}
        report = json.loads((root / "training.json").read_text())
        self.nets = {}
        for order, (names, _, _) in self.dataset.items():
            for kind in KINDS:
                stem = kind + str(int(order))
                f = root / (stem + ".pt")
                if sha256(f.read_bytes()).hexdigest() != report[stem]["sha256"]:
                    raise ValueError("Changed checkpoint")
                model = Reader(kind, len(names))
                model.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
                self.nets[kind, order] = model.eval()

    @torch.inference_mode()
    def rank(self, phrase, order, kind):
        names, x, y = self.dataset[order]
        v = features(phrase)
        if kind == "nearest":
            sim = x @ v
            scores = [float(sim[y == i].max()) for i in range(len(names))]
        else:
            scores = self.nets[kind, order](v[None, :])[0].tolist()
        return [name for _, name in sorted(zip(scores, names, strict=True), reverse=True)]


if __name__ == "__main__":
    train(Path(sys.argv[1]))

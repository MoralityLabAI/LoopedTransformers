"""Learn bidirectional proof choices from the Lean-checked teacher traces."""

import json
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .algebra import frontier
from .emit import HEAD, TAIL, checked, digest, save, theorem
from .graph import Task, branches, source, weakness

DIM = 26
WIDTH = 16
EPOCHS = 14
KINDS = ("linear", "single", "double")


def signature(w, n):
    i, l, r = frontier(w)
    return [i / n, l[-1][1] / n, l[0][1] / n, r[0][1] / n, weakness(w, n)]


def features(t, children):
    x = []
    for node in children:
        j, c = node.path[-1]
        _, u, _, v = t.facts[j]
        a = signature(node.word, t.n)
        b = signature(t.end, t.n)
        x.append(
            a
            + signature(u, t.n)
            + signature(v, t.n)
            + b
            + [len(c) / 10, int(node.x == t.dst), *(x - y for x, y in zip(a[:4], b[:4], strict=True))]
        )
    return torch.tensor(x, dtype=torch.float32)


class Recursive(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.encode = nn.Linear(DIM, WIDTH)
        self.mix = nn.Linear(WIDTH, 2 * WIDTH)
        self.back = nn.Linear(WIDTH, WIDTH)
        self.message = nn.Linear(WIDTH, WIDTH, bias=False)
        self.head = nn.Linear(WIDTH, 1)

    def step(self, y):
        a, b = self.mix(y).chunk(2, -1)
        return F.rms_norm(y + self.back(F.silu(a) * b), (WIDTH,), eps=1e-5)

    def forward(self, x, mask):
        anchor = F.rms_norm(self.encode(x), (WIDTH,), eps=1e-5)
        y = z = torch.zeros_like(anchor)
        for _ in range(2):
            for _ in range(2):
                if self.kind == "single":
                    y = self.step(y + anchor)
                    z = y
                else:
                    z = self.step(z + y + anchor)
            logits = self.head(z).squeeze(-1).masked_fill(~mask, -1e4)
            m = self.message((z * logits.softmax(-1).unsqueeze(-1)).sum(-2, keepdim=True))
            y = self.step(y + m + (anchor if self.kind == "single" else z))
        return self.head(y).squeeze(-1).masked_fill(~mask, -1e4)


def net(kind):
    return nn.Linear(DIM, 1) if kind == "linear" else Recursive(kind)


def scores(model, x, mask):
    return model(x).squeeze(-1).masked_fill(~mask, -1e4) if isinstance(model, nn.Linear) else model(x, mask)


def data(root):
    rows = [json.loads(r) for r in (root / "train.jsonl").read_text().splitlines()]
    checked(root, "Teachers", len(rows))
    matrices = [[], []]
    labels = [[], []]
    scripts = []
    for i, r in enumerate(rows):
        t = Task.read(r["task"])
        dual = r["dual"]
        path = tuple((j, tuple(c)) for j, c in r["path"])
        scripts.append(theorem(t, path, i))
        node = source(t)
        for step in path:
            raw = list(branches(t, node))
            index = next(j for j, y in enumerate(raw) if y.path[-1] == step)
            matrices[dual].append(features(t, raw))
            labels[dual].append(index)
            node = raw[index]
    save(root / "Teachers.lean", HEAD + "\n".join(scripts) + TAIL)
    return matrices, labels


def train(root):
    torch.set_num_threads(2)
    x, y = data(root)
    report = {name: digest(root / name) for name in ("Teachers.lean", "Teachers.txt", "train.jsonl")}
    for d in range(2):
        xx = nn.utils.rnn.pad_sequence(x[d], batch_first=True)
        mask = torch.arange(xx.shape[1])[None, :] < torch.tensor([len(z) for z in x[d]])[:, None]
        yy = torch.tensor(y[d])
        for kind in KINDS:
            seed = 151 + d
            torch.manual_seed(seed)
            model = net(kind)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.04 if kind == "linear" else 0.004)
            rng = torch.Generator().manual_seed(seed)
            for _ in range(EPOCHS):
                for batch in torch.randperm(len(yy), generator=rng).split(32):
                    loss = F.cross_entropy(scores(model, xx[batch], mask[batch]), yy[batch])
                    if not torch.isfinite(loss):
                        raise ArithmeticError("Nonfinite training loss")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
            with torch.no_grad():
                hit = int((scores(model, xx, mask).argmax(-1) == yy).sum())
            stem = kind + str(d)
            weights = root / (stem + ".pt")
            with weights.open("xb") as out:
                torch.save(model.state_dict(), out)
            report[stem] = {
                "exact": hit,
                "examples": len(yy),
                "parameters": sum(p.numel() for p in model.parameters()),
                "sha256": digest(weights),
                "seed": seed,
            }
    save(root / "weights.json", json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


class Models:
    def __init__(self, root):
        torch.set_num_threads(1)
        manifest = json.loads((root / "weights.json").read_text())
        self.models = {}
        for d in range(2):
            for kind in KINDS:
                stem = kind + str(d)
                weights = root / (stem + ".pt")
                if digest(weights) != manifest[stem]["sha256"]:
                    raise ValueError("Checkpoint mismatch")
                m = net(kind)
                m.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
                self.models[kind, d] = m.eval()

    @torch.no_grad()
    def rank(self, t, raw, d, kind):
        x = features(t, raw)[None, :, :]
        return scores(self.models[kind, d], x, torch.ones(x.shape[:2], dtype=torch.bool))[0].tolist()


if __name__ == "__main__":
    train(Path(sys.argv[1]))

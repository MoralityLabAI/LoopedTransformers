"""Fit small recurrent controllers from joined statement types, with no proof values."""

import argparse
from pathlib import Path

import torch
from torch import nn

from lcgrt_v3.lean_focus.kernel import write
from lcgrt_v3.lean_hybrid.fit import Loop, optimize
from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.lean_router.split import read

from .index import DIM, WIDTH, Library, fixed, joined

SEED = 73
EPOCHS = 24
LIMIT = 4
METHODS = ("mesh", "loop", "linear", "joint", "single", "shuffle")
POLICIES = (*METHODS, "generic", "implicit")
SCOPE = ("printable.jsonl", "focus/shapes.jsonl")


class Mesh(nn.Module):
    """Shared latent update and a second state exchanging row/column messages."""

    def __init__(self, h=20):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(DIM, h), nn.RMSNorm(h))
        self.update = nn.Sequential(nn.Linear(h, 2 * h), nn.SiLU(), nn.Linear(2 * h, h))
        self.merge = nn.Linear(2 * h, h, bias=False)
        self.read = nn.Linear(h, 1)

    def forward(self, x, mask, shuffle=False):
        b, n, _ = x.shape
        if n != WIDTH**2:
            raise ValueError("Need a fixed grid")
        enc = self.input(x)
        z = y = torch.zeros_like(enc)
        perm = (torch.arange(n, device=x.device) * 37 + 11) % n
        for _ in range(2):
            for _ in range(2):
                z = nn.functional.rms_norm(z + self.update(enc + z + y), (enc.shape[-1],), eps=1e-5)
            logits = self.read(z).squeeze(-1).masked_fill(~mask, -1e4)
            cells = z
            if shuffle:
                cells = z[:, perm]
                logits = logits[:, perm]
            grid = cells.reshape(b, WIDTH, WIDTH, -1)
            w = logits.reshape(b, WIDTH, WIDTH, 1)

            def message(axis, w=w, grid=grid):
                coef = w.softmax(axis) * (w > -1e4)
                return (grid * coef).sum(axis, keepdim=True).expand_as(grid)

            m = self.merge(torch.cat((message(1), message(2)), -1)).reshape_as(z)
            if shuffle:
                m = m[:, perm.argsort()]
            y = nn.functional.rms_norm(y + self.update(enc + z + m), (enc.shape[-1],), eps=1e-5)
        return self.read(y).squeeze(-1).masked_fill(~mask, -1e4)


def models():
    return {"mesh": Mesh(), "loop": Loop(width=20), "linear": nn.Linear(DIM, 1)}


def grid(data):
    left, right, feats = data
    n, m = len(left), len(right)
    x = torch.zeros(WIDTH, WIDTH, DIM)
    mask = torch.zeros(WIDTH, WIDTH, dtype=torch.bool)
    x[:n, :m] = torch.from_numpy(feats.reshape(n, m, DIM))
    mask[:n, :m] = True
    return x.flatten(0, 1), mask.flatten()


def label(data, parents):
    left, right, _ = data
    target = torch.zeros(WIDTH**2)
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            if {a[0], b[0]} == set(parents):
                target[i * WIDTH + j] = 1
    return target


def split(tasks):
    if len(tasks) != len({t["module"] for t in tasks}) or len({t["key"] for t in tasks}) != len(tasks):
        raise ValueError("Repeated group")
    if len(tasks) < 120:
        raise ValueError("Need 120 formed training goals")
    return tasks[:120], tasks[120:180]


def train(root):
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    out = root / "join"
    fit, _ = split(read(out / "train.json"))
    train_keys = {t["key"] for t in fit}
    labels = {r["key"]: r["parents"] for r in read(out / "pool.json") if r["key"] in train_keys}
    lib = Library(root)
    examples = []
    for t in fit:
        data = lib.query(t["goals"][1:])
        y = label(data, labels[t["key"]])
        if y.sum() > 0:
            examples.append((*grid(data), y, t["key"]))
    print("usable", len(examples), "from", len(fit))
    if not examples:
        raise ValueError("No usable training pairs")
    x, mask, y, keys = zip(*examples)
    weights = {}
    sizes = {}
    for name, net in models().items():
        print("fit", name)
        optimize(net, torch.stack(x), torch.stack(mask), torch.stack(y), EPOCHS, SEED)
        weights[name] = net.state_dict()
        sizes[name] = sum(p.numel() for p in net.parameters())
    path = out / "controller.pt"
    with path.open("xb") as f:
        torch.save(weights, f)
    write(
        out / "fit.json",
        {
            "seed": SEED,
            "epochs": EPOCHS,
            "inputs": {n: sha(root / n) for n in SCOPE},
            "used": list(keys),
            "fit": [r["key"] for r in fit],
            "weights": sha(path),
            "params": sizes,
        },
    )
    print(sizes)


class Controller:
    def __init__(self, root):
        info = read(root / "join" / "fit.json")
        path = root / "join" / "controller.pt"
        if info["inputs"] != {n: sha(root / n) for n in SCOPE} or info["weights"] != sha(path):
            raise ValueError("Different inputs")
        torch.set_num_threads(2)
        self.lib = Library(root)
        params = torch.load(path, weights_only=True, map_location="cpu")
        self.models = models()
        for k, m in self.models.items():
            m.load_state_dict(params[k])
            m.eval()

    @torch.inference_mode()
    def order(self, goals):
        data = self.lib.query(goals)
        left, right, _feat = data
        x, mask = grid(data)
        xb, mb = x[None], mask[None]
        scores = {
            "mesh": self.models["mesh"](xb, mb)[0],
            "shuffle": self.models["mesh"](xb, mb, True)[0],
            "loop": self.models["loop"](xb, mb)[0],
            "linear": self.models["linear"](x)[:, 0],
            "single": torch.tensor([fixed(v) for v in x.tolist()]),
            "joint": torch.tensor([joined(v) for v in x.tolist()]),
        }

        def choices(v):
            if not torch.isfinite(v).all():
                raise ValueError("Nonfinite score")
            indices = torch.argsort(v.masked_fill(~mask, -torch.inf), descending=True, stable=True)
            return [
                [left[int(i) // WIDTH], right[int(i) % WIDTH]] for i in indices[: min(LIMIT, int(mask.sum()))]
            ]

        return {k: choices(scores[k]) for k in METHODS}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    train(**vars(ap.parse_args()))

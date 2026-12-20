"""Fit three rankers to the same module-excluded Lean candidate lists."""

import argparse
import hashlib
from pathlib import Path

import torch
from torch import nn

from lcgrt_v3.lean_guidance.split import save
from lcgrt_v3.lean_hybrid.fit import Loop, optimize
from lcgrt_v3.lean_hybrid.retrieve import DIM, WIDTH, Index, training
from lcgrt_v3.lean_mesh.train import sha

SEED = 53
EPOCHS = 14
SCALE = 4096


class Bounded(nn.Module):
    """Learned inputs with fixed recurrent gains. Two latent ticks for each answer update."""

    def __init__(self):
        super().__init__()
        self.inputs = nn.Sequential(nn.Linear(DIM, 140), nn.SiLU(), nn.Linear(140, 9))

    def forward(self, x, mask, depth=6):
        anchors = self.inputs(x)
        a, b = anchors[..., :8], anchors[..., 8:]
        z, y = torch.zeros_like(a), torch.zeros_like(b)
        for _ in range(depth):
            for _ in range(2):
                z = torch.relu(a + (z + y) / 4)
            y = b + (z[..., :4].sum(-1, True) - z[..., 4:].sum(-1, True)) * 3 / 16 + y / 8
        return y.squeeze(-1).masked_fill(~mask, -1e4)


def split(panel):
    fit, dev = [], []
    for r in training(panel):
        part = int(hashlib.sha256(r["module"].encode()).hexdigest(), 16) % 5
        (dev if part == 0 else fit).append(r)
    if not fit or not dev or {x["module"] for x in fit} & {x["module"] for x in dev}:
        raise ValueError("Invalid module split")
    return fit, dev


def features(index, records):
    x = torch.zeros(len(records), WIDTH, DIM)
    mask = torch.zeros(len(x), WIDTH, dtype=torch.bool)
    y = torch.zeros_like(mask, dtype=torch.float32)
    names = []
    for i, r in enumerate(records):
        keys, mat = index.candidates(r["name"], r["header"], exclude=r["module"])
        ns = [index.names[k] for k in keys]
        if not ns or len(ns) != len(set(ns)):
            raise ValueError("Bad candidates")
        names.append(ns)
        x[i, : len(ns)] = torch.from_numpy(mat)
        mask[i, : len(ns)] = True
        y[i, : len(ns)] = torch.tensor([n in r["references"] for n in ns])
        if (i + 1) % 400 == 0:
            print("retrieved", i + 1)
    return x, mask, y, names


def models():
    return {"linear": nn.Linear(DIM, 1), "loop": Loop(), "bounded": Bounded()}


def fit_models(root):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    panel, types = root / "branch24", root / "printable.jsonl"
    fit, dev = split(panel)
    print("modules, rows", [(len({r["module"] for r in pool}), len(pool)) for pool in (fit, dev)])
    lib = Index(types, fit)
    x, mask, y, _ = features(lib, fit)
    keep = y.sum(-1) > 0
    fitted = {}
    sizes = {}
    for k, m in models().items():
        print(k, int(keep.sum()))
        fitted[k] = optimize(m, x[keep], mask[keep], y[keep], EPOCHS, SEED).state_dict()
        sizes[k] = sum(p.numel() for p in m.parameters())
    dest = root / "stop" / "weights"
    dest.mkdir(parents=True, exist_ok=False)
    torch.save(fitted, dest / "workers.pt")
    info = {
        "types": sha(types),
        "training": sha(panel / "training.json"),
        "split": sha(panel / "split.json"),
        "train": [r["key"] for r, k in zip(fit, keep) if k],
        "dev": [r["key"] for r in dev],
        "fit_records": len(fit),
        "fit_modules": len({r["module"] for r in fit}),
        "dev_modules": len({r["module"] for r in dev}),
        "parameters": sizes,
        "seed": SEED,
        "epochs": EPOCHS,
        "scale": SCALE,
        "workers": sha(dest / "workers.pt"),
    }
    save(dest / "info.json", info)
    print(sizes)


def load(root):
    import json

    folder = root / "stop" / "weights"
    info = json.loads((folder / "info.json").read_bytes())
    panel, types = root / "branch24", root / "printable.jsonl"
    for k, p in (
        ("types", types),
        ("training", panel / "training.json"),
        ("split", panel / "split.json"),
        ("workers", folder / "workers.pt"),
    ):
        if sha(p) != info[k]:
            raise ValueError("Different " + k)
    fit, dev = split(panel)
    if info["dev"] != [r["key"] for r in dev] or info["scale"] != SCALE:
        raise ValueError("Different split or scale")
    workers = models()
    states = torch.load(folder / "workers.pt", weights_only=True, map_location="cpu")
    for k, m in workers.items():
        m.load_state_dict(states[k])
        m.eval()
    return Index(types, fit), dev, workers


def quantize(t):
    if not torch.isfinite(t).all() or (t.double().abs() * SCALE >= 2**63).any():
        raise ValueError("Invalid anchor")
    return (t.double() * SCALE).round().to(torch.int64).tolist()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    fit_models(**vars(ap.parse_args()))

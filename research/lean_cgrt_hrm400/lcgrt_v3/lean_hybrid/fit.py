"""Fit a shared two-state update and a matched linear control on the same candidates."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from lcgrt_v3.lean_guidance.split import save
from lcgrt_v3.lean_mesh.train import sha

from .retrieve import DIM, WIDTH, Index, training


class Loop(nn.Module):
    """Two latent updates per answer update. Attention pools across valid candidates only."""

    def __init__(self, width=32):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(DIM, width), nn.RMSNorm(width))
        self.mix = nn.Linear(width, width * 2)
        self.back = nn.Linear(width, width)
        self.message = nn.Linear(width, width, bias=False)
        self.read = nn.Linear(width, 1)

    def step(self, x):
        a, b = self.mix(x).chunk(2, -1)
        return F.rms_norm(x + self.back(F.silu(a) * b), (x.shape[-1],), eps=1e-5)

    def forward(self, features, mask):
        x = self.encode(features)
        y = z = torch.zeros_like(x)
        for _ in range(2):
            for _ in range(2):
                z = self.step(x + y + z)
            logits = self.read(z).squeeze(-1).masked_fill(~mask, -1e4)
            weights = logits.softmax(-1) * mask
            summary = (weights.unsqueeze(-1) * z).sum(-2, keepdim=True)
            y = self.step(y + z + self.message(summary))
        return self.read(y).squeeze(-1).masked_fill(~mask, -1e4)


def examples(index, records):
    inputs = []
    gold = []
    ids = []
    total = 0
    for i, r in enumerate(records):
        names = set(r["references"])
        keys, feats = index.candidates(r["name"], r["header"], exclude=r["module"])
        target = [index.names[k] in names for k in keys]
        total += len(names)
        if any(target):
            inputs.append(feats)
            gold.append(target)
            ids.append(r["key"])
        if (i + 1) % 250 == 0:
            print("Examples", i + 1, "usable", len(ids), flush=True)
    if not inputs:
        raise ValueError("No trainable examples")
    x = torch.zeros(len(inputs), WIDTH, DIM)
    mask = torch.zeros(len(inputs), WIDTH, dtype=torch.bool)
    y = torch.zeros_like(mask, dtype=torch.float32)
    for j, (matrix, target) in enumerate(zip(inputs, gold)):
        n = len(matrix)
        x[j, :n] = torch.from_numpy(matrix)
        mask[j, :n] = True
        y[j, :n] = torch.tensor(target, dtype=torch.float32)
    return (
        x,
        mask,
        y,
        {
            "keys": ids,
            "rows": len(records),
            "trainable": len(inputs),
            "references": total,
            "recalled": int(y.sum()),
        },
    )


def optimize(model, x, mask, y, epochs, seed):
    control = isinstance(model, nn.Linear)
    opt = torch.optim.AdamW(model.parameters(), lr=0.04 if control else 0.002, weight_decay=0.04)
    gen = torch.Generator().manual_seed(seed)
    labels = y / y.sum(-1, keepdim=True)
    for _ in range(epochs):
        for idx in torch.randperm(len(x), generator=gen).split(48):
            if control:
                logits = model(x[idx]).squeeze(-1).masked_fill(~mask[idx], -1e4)
            else:
                logits = model(x[idx], mask[idx])
            loss = F.cross_entropy(logits, labels[idx])
            if not torch.isfinite(loss):
                raise ArithmeticError("Nonfinite training loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()
    return model.eval()


def fit(panel, types, out, seed=53, epochs=14):
    records = training(panel)
    lib = Index(types, records)
    print("Index ready", len(lib.names), flush=True)
    x, mask, y, info = examples(lib, records)
    print({k: v for k, v in info.items() if k != "keys"}, flush=True)
    torch.manual_seed(seed)
    models = {
        k: optimize(m, x, mask, y, epochs, seed) for k, m in (("linear", nn.Linear(DIM, 1)), ("loop", Loop()))
    }
    out.mkdir(exist_ok=False, parents=True)
    torch.save({k: m.state_dict() for k, m in models.items()}, out / "workers.pt")
    info.update(
        seed=seed,
        epochs=epochs,
        training=sha(panel / "training.json"),
        types=sha(types),
        workers=sha(out / "workers.pt"),
        names=len(lib.names),
        parameters={k: sum(p.numel() for p in m.parameters()) for k, m in models.items()},
    )
    save(out / "workers.json", info)
    print({k: v for k, v in info.items() if k != "keys"}, flush=True)


class Retriever:
    def __init__(self, panel, types, weights):
        info = json.loads((weights / "workers.json").read_bytes())
        if (
            info["training"] != sha(panel / "training.json")
            or info["types"] != sha(types)
            or info["workers"] != sha(weights / "workers.pt")
        ):
            raise ValueError("Model inputs do not match")
        self.info = info
        state = torch.load(weights / "workers.pt", weights_only=True, map_location="cpu")
        self.lib = Index(types, training(panel))
        self.loop = Loop()
        self.linear = nn.Linear(DIM, 1)
        self.loop.load_state_dict(state["loop"])
        self.linear.load_state_dict(state["linear"])
        self.loop.eval()
        self.linear.eval()

    @torch.inference_mode()
    def rankings(self, title, goal, variables=()):
        ids, features = self.lib.candidates(title, goal, variables)
        if not ids:
            return {mode: [] for mode in POLICIES}
        x = torch.from_numpy(features)
        scores = {
            "name": x[:, 9],
            "type": x[:, 6],
            "combined": x[:, 0],
            "linear": self.linear(x).squeeze(-1),
            "loop": self.loop(x[None], torch.ones(1, len(ids), dtype=torch.bool))[0],
        }
        results = {}
        for label, logits in scores.items():
            # Break ties by library position independently of the other channels.
            order = np.lexsort((np.asarray(ids), -logits.numpy()))
            if label == "name":
                order = order[:12]
            if label == "type":
                order = order[:16]
            results[label] = [ids[i] for i in order if label not in ("type", "name") or logits[i] > 0]
        return results


POLICIES = ("name", "type", "combined", "linear", "loop")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("panel", "types", "out"):
        parser.add_argument(name, type=Path)
    fit(**vars(parser.parse_args()))

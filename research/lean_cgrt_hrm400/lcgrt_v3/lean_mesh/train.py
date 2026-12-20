"""Fit two workers, then learn a mixture on separate development training modules."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .context import SLICE, examples
from .models import Mesh, objective


def dataset(rows):
    x, mask, y, pos = zip(*[(g["node_feats"], g["cand_mask"], y, p) for _, g, y, p in rows])
    return tuple(torch.from_numpy(np.stack(t)) for t in (x, mask, y, pos))


def fit(data, model, mode, epochs, seed):
    rng = torch.Generator().manual_seed(seed)
    params = list(getattr(model, mode if mode != "mesh" else "router").parameters())
    opt = torch.optim.AdamW(params, lr=0.002, weight_decay=0.01)
    for _ in range(epochs):
        for ix in torch.randperm(len(data[0]), generator=rng).split(32):
            x, mask, y, pos = (a[ix] for a in data)
            loss = objective(model(x, mask, mode), mask, y, pos)
            if not torch.isfinite(loss):
                raise ArithmeticError("Non-finite training objective")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if mode == "dense":
                model.dense.adapter.enforce_ws_cap()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def train(out, epochs=12, seed=17):
    if epochs < 1:
        raise ValueError("epochs")
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    rows = list(examples("dev_train"))
    modules = sorted({p.module for p, *_ in rows})
    gate_modules = set(modules[-2:])
    model = Mesh()
    workers = dataset([r for r in rows if r[0].module not in gate_modules])
    gate = dataset([r for r in rows if r[0].module in gate_modules])
    for mode in ("dense", "trm"):
        fit(workers, model, mode, epochs, seed)
        getattr(model, mode).requires_grad_(False)
    fit(gate, model, "mesh", epochs, seed)
    path = out / "mesh.pt"
    torch.save(model.state_dict(), path)
    info = {
        "seed": seed,
        "epochs": epochs,
        "torch": str(torch.__version__),
        "dataset_sha256": sha(SLICE),
        "weights_sha256": sha(path),
        "worker_modules": modules[:-2],
        "controller_modules": sorted(gate_modules),
        "worker_steps": len(workers[0]),
        "controller_steps": len(gate[0]),
        "theorems": len({r[0].key for r in rows}),
        "parameters": {n: sum(p.numel() for p in m.parameters()) for n, m in model.named_children()},
    }
    (out / "training.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument("out", type=Path)
    pa.add_argument("--epochs", type=int, default=12)
    pa.add_argument("--seed", type=int, default=17)
    train(**vars(pa.parse_args()))

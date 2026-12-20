"""Distill one sufficient premise set per provable training graph."""

import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from lcgrt_v3.lean_order.emit import digest, save

from .data import teach
from .retrieve import DIM, KINDS, features, logits, net


def training_data(rows):
    n = len(rows)
    cap = max(len(r["task"].facts) for r in rows)
    x = torch.zeros(n, cap, DIM)
    adj = torch.zeros(n, 3, cap, cap)
    y = torch.zeros(n, cap)
    mask = torch.zeros_like(y, dtype=torch.bool)
    for j, r in enumerate(rows):
        m = len(r["task"].facts)
        x[j, :m], adj[j, :, :m, :m] = features(r["task"])
        mask[j, :m] = True
        y[j, r["support"]] = 1
    return x, adj, mask, y


def fit(root):
    torch.set_num_threads(1)
    rows = teach(root, check=True)
    x, adj, mask, y = training_data(rows)
    meta = {f: digest(root / f) for f in ("train.jsonl", "NamedTeachers.lean", "NamedTeachers.txt")}
    meta["plan"] = digest(Path(__file__).with_name("PLAN.md"))
    for seed, k in enumerate(KINDS, 731):
        torch.manual_seed(seed)
        m = net(k)
        opt = torch.optim.AdamW(m.parameters(), lr=0.04 if k == "linear" else 0.003)
        rng = torch.Generator().manual_seed(907)
        for _ in range(32):
            for b in torch.randperm(len(rows), generator=rng).split(32):
                raw = logits(m, x[b], adj[b])
                loss = F.binary_cross_entropy_with_logits(raw[mask[b]], y[b][mask[b]])
                if not torch.isfinite(loss):
                    raise ArithmeticError("Nonfinite loss")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
        p = root / (k + ".pt")
        with p.open("xb") as f:
            torch.save(m.state_dict(), f)
        meta[k] = {
            "seed": seed,
            "train": len(rows),
            "parameters": sum(v.numel() for v in m.parameters()),
            "sha256": digest(p),
        }
        print(k, meta[k])
    save(root / "models.json", json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    fit(Path(sys.argv[1]))

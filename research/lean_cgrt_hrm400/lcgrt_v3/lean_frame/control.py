"""Fit one small controller per architecture on the same Lean-checked tasks."""

import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from lcgrt_v3.lean_order.emit import digest, save
from lcgrt_v3.lean_order.fit import KINDS, net, scores

from .traces import require, verified


def logits(model, x):
    return scores(model, x, torch.ones(x.shape[:2], dtype=torch.bool))


def fit(root, workers):
    torch.set_num_threads(1)
    rows = verified(root)
    x, y = zip(*(pair for r in rows for pair in r["choices"]), strict=True)
    x = torch.tensor(x, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.long)
    meta = {name: digest(root / name) for name in ("practice.jsonl", "Practice.lean", "Practice.txt")}
    meta["rankers"] = digest(workers / "weights.json")
    meta["plan"] = digest(Path(__file__).with_name("PLAN.md"))
    for seed, k in enumerate(KINDS, 861):
        torch.manual_seed(seed)
        m = net(k)
        opt = torch.optim.AdamW(m.parameters(), lr=0.04 if k == "linear" else 0.004)
        batch = torch.Generator().manual_seed(994)
        for _ in range(24):
            for b in torch.randperm(len(y), generator=batch).split(32):
                loss = F.cross_entropy(logits(m, x[b]), y[b])
                if not torch.isfinite(loss):
                    raise ArithmeticError("Nonfinite loss")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
        with torch.no_grad():
            hits = int((logits(m.eval(), x).argmax(-1) == y).sum())
        p = root / (k + ".pt")
        with p.open("xb") as f:
            torch.save(m.state_dict(), f)
        meta[k] = {
            "seed": seed,
            "count": len(y),
            "fit": hits,
            "parameters": sum(a.numel() for a in m.parameters()),
            "sha256": digest(p),
        }
    save(root / "controllers.json", json.dumps(meta, indent=2) + "\n")
    print({k: meta[k] for k in KINDS})


class Controller:
    def __init__(self, root, workers):
        torch.set_num_threads(1)
        meta = json.loads((root / "controllers.json").read_text())
        require(meta["rankers"] == digest(workers / "weights.json"))
        require(meta["plan"] == digest(Path(__file__).with_name("PLAN.md")))
        self.networks = {}
        for k in KINDS:
            p = root / (k + ".pt")
            require(digest(p) == meta[k]["sha256"])
            m = net(k)
            m.load_state_dict(torch.load(p, weights_only=True, map_location="cpu"))
            self.networks[k] = m.eval()

    @torch.no_grad()
    def choose(self, k, x):
        values = logits(self.networks[k], torch.tensor([x], dtype=torch.float32))
        return int(values.argmax(-1).item())


if __name__ == "__main__":
    fit(Path(sys.argv[1]), Path(sys.argv[2]))

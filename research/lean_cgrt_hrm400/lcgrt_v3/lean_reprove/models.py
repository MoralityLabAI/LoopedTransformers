"""Two tied attention workers and a learned, permutation-equivariant controller."""

import json
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .host import digest, line, save
from .index import DIM

WIDTH = 16
KINDS = ("linear", "loop", "dual", "router")
MASK = -1e4


class Recurrence(nn.Module):
    def __init__(self, dual):
        super().__init__()
        self.dual = dual
        self.encode = nn.Linear(DIM, WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH, bias=False)
        self.mix = nn.Linear(WIDTH, WIDTH, bias=False)
        self.gate = nn.Linear(WIDTH, 2 * WIDTH)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.score = nn.Linear(WIDTH, 1)

    def step(self, q, valid):
        z = F.rms_norm(q, (WIDTH,), eps=1e-5)
        a, b, v = self.qkv(z).chunk(3, dim=-1)
        attn = ((a @ b.transpose(1, 2)) / WIDTH**0.5).masked_fill(~valid[:, None, :], MASK).softmax(-1)
        z = z + self.mix(attn @ v)
        u, w = self.gate(z).chunk(2, dim=-1)
        return F.rms_norm(z + self.out(F.silu(u) * w), (WIDTH,), eps=1e-5)

    def forward(self, x, valid):
        anchor = self.encode(x)
        y = z = torch.zeros_like(anchor)
        for _ in range(2):
            if self.dual:
                for _ in range(2):
                    z = self.step(anchor + y + z, valid)
                y = self.step(y + z, valid)
            else:
                for _ in range(3):
                    y = self.step(anchor + y, valid)
        return self.score(y).squeeze(-1)


class Router(nn.Module):
    """Two message rounds across candidates after the individual workers have voted."""

    def __init__(self):
        super().__init__()
        self.project = nn.Linear(DIM + 6, 12)
        self.cell = nn.GRUCell(24, 12)
        self.vote = nn.Linear(12, 1)

    def forward(self, x, valid, votes):
        info = []
        for s in votes:
            u = s.masked_fill(~valid, MASK)
            info.extend([(u - u.amax(1, keepdim=True)).clamp_min(-10), u.softmax(1)])
        z = self.project(torch.cat([x, torch.stack(info, dim=-1)], dim=-1))
        state = z.tanh()
        for _ in range(2):
            weight = self.vote(state).squeeze(-1).masked_fill(~valid, MASK).softmax(1)
            msg = (weight.unsqueeze(-1) * state).sum(1, keepdim=True).expand_as(state)
            state = self.cell(torch.cat([z, msg], -1).flatten(0, 1), state.flatten(0, 1)).reshape_as(z)
        return self.vote(state).squeeze(-1)


def net(k):
    if k == "router":
        return Router()
    if k == "linear":
        return nn.Linear(DIM, 1)
    if k not in KINDS:
        raise ValueError("Unknown model")
    return Recurrence(k == "dual")


def logits(m, x, valid, votes=None):
    if isinstance(m, Router):
        s = m(x, valid, votes)
    elif isinstance(m, nn.Linear):
        s = m(x).squeeze(-1)
    else:
        s = m(x, valid)
    return s.masked_fill(~valid, MASK)


def fit(root):
    torch.set_num_threads(2)
    x, y, valid = torch.load(root / "examples.pt", weights_only=True, map_location="cpu")
    assert x.shape == (2048, 26, DIM) and (y.sum(1) > 0).all()
    meta = {
        f: digest(root / f) for f in ("signatures.jsonl", "teachers.jsonl", "labels.jsonl", "scopes.jsonl")
    }
    votes = []
    for seed, k in enumerate(KINDS, 5111):
        torch.manual_seed(seed)
        model = net(k)
        opt = torch.optim.AdamW(model.parameters(), lr=0.035 if k == "linear" else 0.003)
        batch = torch.Generator().manual_seed(912)
        offset, length = (1536, 512) if k == "router" else (0, 1536)
        for _ in range(14):
            for b in (offset + torch.randperm(length, generator=batch)).split(48):
                s = logits(model, x[b], valid[b], [v[b] for v in votes])
                target = y[b] / y[b].sum(1, keepdim=True)
                loss = F.cross_entropy(s, target)
                if not torch.isfinite(loss):
                    raise ArithmeticError("Nonfinite training loss")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        with torch.no_grad():
            model.eval()
            scores = torch.cat(
                [logits(model, x[a], valid[a], [v[a] for v in votes]) for a in torch.arange(len(x)).split(64)]
            )
            votes.append(scores)
        p = root / (k + ".pt")
        with p.open("xb") as f:
            torch.save(model.state_dict(), f)
        meta[k] = {
            "seed": seed,
            "parameters": sum(u.numel() for u in model.parameters()),
            "queries": length,
            "sha256": digest(p),
        }
        print(k, meta[k], flush=True)
    save(root / "workers.json", line(meta) + "\n")


class Workers:
    def __init__(self, root):
        torch.set_num_threads(1)
        meta = json.loads((root / "workers.json").read_text())
        for f in ["signatures.jsonl", "scopes.jsonl"]:
            if digest(root / f) != meta[f]:
                raise ValueError("Changed retrieval index")
        self.nets = {}
        for k in KINDS:
            p = root / (k + ".pt")
            if digest(p) != meta[k]["sha256"]:
                raise ValueError("Changed model")
            model = net(k)
            model.load_state_dict(torch.load(p, weights_only=True, map_location="cpu"))
            self.nets[k] = model.eval()

    @torch.no_grad()
    def rank(self, opts):
        if not opts:
            return {k: [] for k in ("shape", *KINDS)}
        x = torch.tensor([r[2] for r in opts], dtype=torch.float32)[None]
        valid = torch.ones(x.shape[:2], dtype=torch.bool)
        out = {"shape": [r[1] for r in opts]}
        votes = []
        for k in KINDS:
            u = logits(self.nets[k], x, valid, votes)
            votes.append(u)
            out[k] = [opts[j][1] for j in u[0].argsort(descending=True, stable=True).tolist()]
        return out


if __name__ == "__main__":
    fit(Path(sys.argv[1]))

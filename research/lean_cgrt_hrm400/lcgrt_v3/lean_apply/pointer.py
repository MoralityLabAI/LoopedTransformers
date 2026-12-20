"""Small recurrent pointers over pairs of explicit Lean binders."""

import argparse
import re
from pathlib import Path

import torch
from torch import nn
from torch.nn.functional import cross_entropy

from lcgrt_v3.lean_guidance.split import save
from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.lean_router.split import read
from lcgrt_v3.lean_transfer.data import read_lines
from lcgrt_v3.lean_transfer.specialize import binders

from .corpus import MAX_ARGS, target_args

SEEDS = (17, 29, 43)
MODES = ("single", "two_state", "graph")
WIDTH, DIM, EPOCHS = 16, 16, 16
TOK = re.compile(r"[\w']+|[^\w\s]")


def tokens(s):
    return set(TOK.findall(s))


def overlap(a, b):
    return len(a & b) / max(1, len(a | b))


def edges(args, count):
    a = torch.zeros(count, count)
    for i, (_, ty) in enumerate(args):
        parts = tokens(ty)
        for j, (name, _) in enumerate(args[:i]):
            a[i, j] = float(name in parts)
    return a


def encode(row):
    src = binders(row["lemma"]["signature"])
    dst = target_args(row)
    if (
        not 1 <= len(src) <= MAX_ARGS
        or not 1 <= len(dst) <= 12
        or len(dict(dst)) != len(dst)
        or len(dict(src)) != len(src)
    ):
        raise ValueError("Expected distinct and bounded explicit names")
    x = torch.zeros(MAX_ARGS, 12, DIM)
    valid = torch.zeros(MAX_ARGS, 12, dtype=torch.bool)
    valid[: len(src), : len(dst)] = True
    for i, (a, ty) in enumerate(src):
        t = tokens(ty)
        for j, (b, u) in enumerate(dst):
            v = tokens(u)
            x[i, j] = torch.tensor(
                [
                    a == b,
                    ty == u,
                    overlap(t, v),
                    overlap({k for k in t if len(k) > 1}, {k for k in v if len(k) > 1}),
                    a[:1] == b[:1],
                    a[-1] == b[-1],
                    a.startswith("h") == b.startswith("h"),
                    i == j,
                    len(src) - i == len(dst) - j,
                    i / MAX_ARGS,
                    j / 12,
                    abs(i - j) / 12,
                    len(src) / MAX_ARGS,
                    len(dst) / 12,
                    a in dict(dst),
                    b in dict(src),
                ],
                dtype=torch.float,
            )
    return x, valid, edges(src, MAX_ARGS), edges(dst, 12)


def batch(rows):
    return tuple(torch.stack(xs) for xs in zip(*(encode(r) for r in rows), strict=True))


class Pointer(nn.Module):
    """Score aligned formals and actuals. Only the graph variant passes dependency messages."""

    def __init__(self, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError("Unexpected architecture")
        self.mode = mode
        self.start = nn.Linear(DIM, WIDTH)
        self.inner = nn.Sequential(nn.Linear(3 * WIDTH + 4, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH))
        self.outer = nn.Sequential(nn.Linear(2 * WIDTH, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH))
        self.norm = nn.LayerNorm(WIDTH)
        self.head = nn.Linear(WIDTH, 1)

    def forward(self, x, valid, left, right):
        initial = self.start(x)
        slow = initial
        fast = torch.zeros_like(initial)
        for _ in range(1 if self.mode == "single" else 3):
            logits = self.head(slow).squeeze(-1)
            prob = logits.masked_fill(~valid, -1e4).softmax(-1) * valid
            if self.mode == "graph":
                msgs = torch.stack(
                    [
                        prob,
                        prob.sum(1, keepdim=True) - prob,
                        left @ prob @ right.transpose(1, 2),
                        left.transpose(1, 2) @ prob @ right,
                    ],
                    dim=-1,
                )
            else:
                msgs = torch.stack(
                    [prob, prob.sum(1, keepdim=True) - prob, prob.square(), prob * (1 - prob)], dim=-1
                )
            fast = self.norm(fast + self.inner(torch.cat([initial, fast, slow, msgs], -1)))
            slow = self.norm(slow + self.outer(torch.cat([slow, fast], -1)))
        return self.head(slow).squeeze(-1).masked_fill(~valid, -1e4)


def labels(row):
    names = [v for v, _ in target_args(row)]
    result = [names.index(v) for v in row["actual"]]
    if len(result) != len(binders(row["lemma"]["signature"])):
        raise ValueError("Argument count mismatch")
    return result + [-100] * (MAX_ARGS - len(result))


def train(folder):
    torch.set_num_threads(2)
    fit = folder / "fit.jsonl"
    if sha(fit) != read(folder / "data.json")["files"]["fit.jsonl"]:
        raise ValueError("Changed training file")
    rows = read_lines(fit)
    out = folder / "weights"
    out.mkdir(exist_ok=False)
    ds = batch(rows)
    y = torch.tensor([labels(r) for r in rows])
    models = {}
    for seed in SEEDS:
        for mode in MODES:
            torch.manual_seed(seed)
            net = Pointer(mode)
            gen = torch.Generator().manual_seed(seed)
            opt = torch.optim.AdamW(net.parameters(), lr=0.004)
            losses = []
            for epoch in range(EPOCHS):
                losses.append(0.0)
                for idx in torch.randperm(len(rows), generator=gen).split(32):
                    opt.zero_grad()
                    logits = net(*(x[idx] for x in ds))
                    loss = cross_entropy(logits.transpose(1, 2), y[idx])
                    loss.backward()
                    opt.step()
                    losses[-1] += loss.item() * len(idx) / len(rows)
            f = out / f"{mode}-{seed}.json"
            save(f, {k: v.tolist() for k, v in net.state_dict().items()})
            models[f.name] = {
                "sha": sha(f),
                "params": sum(p.numel() for p in net.parameters()),
                "curve": losses,
            }
            print(f.name, models[f.name]["params"], round(losses[-1], 5), flush=True)
    save(out / "manifest.json", {"train": sha(fit), "models": models, "epochs": EPOCHS, "seeds": SEEDS})


class Ensemble:
    def __init__(self, folder):
        meta = read(folder / "weights/manifest.json")
        if sha(folder / "fit.jsonl") != meta["train"]:
            raise ValueError("Training manifest mismatch")
        self.models = {}
        for mode in MODES:
            workers = []
            for seed in SEEDS:
                f = folder / f"weights/{mode}-{seed}.json"
                if sha(f) != meta["models"][f.name]["sha"]:
                    raise ValueError("Wrong network")
                model = Pointer(mode)
                model.load_state_dict({k: torch.tensor(v) for k, v in read(f).items()})
                workers.append(model.eval())
            self.models[mode] = workers

    @torch.inference_mode()
    def predict(self, rows):
        if not rows:
            return []
        ds = batch(rows)
        result = [{} for r in rows]
        for mode, workers in self.models.items():
            votes = torch.stack([w(*ds).softmax(-1) for w in workers])
            decisions = torch.cat([votes.mean(0, keepdim=True), votes], dim=0).argmax(-1).tolist()
            for key, decision in zip([mode, *[f"{mode}_{s}" for s in SEEDS]], decisions, strict=True):
                for i, r in enumerate(rows):
                    dst = target_args(r)
                    n = len(binders(r["lemma"]["signature"]))
                    result[i][key] = [dst[j][0] for j in decision[i][:n]]
        for r, pred in zip(rows, result, strict=True):
            pred["greedy"] = greedy(r)
            pred["order"] = [a for a, _ in target_args(r)[: len(pred["greedy"])]]
        return result


def greedy(row):
    """Use the exact name and type, then type, then name, then the next unused binder."""
    actual = target_args(row)
    used = set()
    seq = []
    for a, ty in binders(row["lemma"]["signature"]):

        def score(pair, a=a, ty=ty):
            b, u = pair
            return ((a, ty) == pair, ty == u, a == b, b not in used, overlap(tokens(ty), tokens(u)))

        best = max(actual, key=score)[0]
        used.add(best)
        seq.append(best)
    return seq


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    train(parser.parse_args().folder)

"""A small controller over prechecked tactic builders. Parameter-matched one-pass and recurrent updates."""

import argparse
import math
import re
from hashlib import blake2b
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from lcgrt_v3.lean_guidance.split import problems, save
from lcgrt_v3.lean_hybrid.retrieve import terms
from lcgrt_v3.lean_mesh.train import sha

from .actions import MODES, locals_for, scripts
from .imitate import TOKENS
from .split import read

SEED = 917
REPLICAS = (1729, 4307)
ARCH = ("linear", "single", "loop")
WIDTH = 32
N = len(MODES)
MARKS = (
    " = ",
    " ≠ ",
    " ≤ ",
    " < ",
    " → ",
    " ↔ ",
    "∃",
    "∀",
    "∧",
    "∨",
    "¬",
    " ∈ ",
    " ⊆ ",
    " →ₗ",
    " →+*",
    " ∘ ",
    " + ",
    " - ",
    " * ",
    " / ",
    " ^ ",
    " ∑ ",
    " ∏ ",
    " ⊥",
    " ⊤",
    "fun ",
    ".map",
    "Is",
    "Unique",
    "Ideal",
    "Set.",
    "Submodule",
    "Continuous",
    " ↪",
    " ≃",
    "Filter",
    "Finset",
    "Polynomial",
    " ∩ ",
    " ∪ ",
    " := ",
    " = 0",
    " = 1",
)
HEADER = 2 * len(MARKS) + 8 + 96
EXTRA = 12 + N


def encode(title, header):
    text = " ".join(header.split()).removesuffix(":= by").strip()
    statement = text.split(title, 1)[-1]
    args, _, goal = statement.rpartition(" : ")
    features = [float(m in part) for part in (" " + args + " ", " " + goal + " ") for m in MARKS]
    sides = goal.split(" = ", 1)
    features.extend(
        [
            min(1, len(goal) / 250),
            min(1, len(args) / 350),
            min(1, text.count(" : ") / 10),
            min(1, text.count("[") / 6),
            min(1, text.count("(h") / 5),
            min(1, goal.count("(") / 6),
            float(len(sides) == 2 and sides[0].split(" ")[0] == sides[1].split(" ")[0]),
            float(goal.startswith("∀")),
        ]
    )
    for part in (title, goal, statement):
        bag = [0.0] * 32
        for word in sorted(terms(part)):
            h = blake2b(word.encode(), digest_size=2).digest()
            bag[h[0] % 32] += 1.0 if h[1] % 2 else -1.0
        norm = max(1.0, math.sqrt(sum(v * v for v in bag)))
        features.extend(v / norm for v in bag)
    return torch.tensor(features, dtype=torch.float32)


def inputs(p, packet):
    defs, local = locals_for(p)
    menu = scripts(p, packet)
    mask = [name in menu for name in MODES]
    header = terms(p.header)
    names = [terms(r["name"]) for r in packet]
    types = [terms(r.get("signature", "")) for r in packet]

    def overlap(xs):
        return max((len(x & header) / max(1, len(header | x)) for x in xs), default=0.0)

    stem = p.name.split(".")[-1]
    extra = [
        len(defs) / 3,
        len(local) / 3,
        len(packet) / 6,
        sum(bool(x) for x in types) / 6,
        overlap(names),
        overlap(types),
        overlap(names[:1]),
        overlap(types[:1]),
        float(any(x["name"].split(".")[-1] == stem for x in packet)),
        float(bool(re.search(r"\b(?:add|mul|map|sub|comp|apply|zero|one)\b", stem.replace("_", " ")))),
        min(1, p.header.count("→") / 5),
        min(1, len(p.header) / 800),
        *mask,
    ]
    return torch.cat((encode(p.name, p.header), torch.tensor(extra, dtype=torch.float32))), torch.tensor(mask)


class Router(nn.Module):
    def __init__(self, arch):
        super().__init__()
        if arch not in ARCH:
            raise ValueError(arch)
        self.arch = arch
        if arch == "linear":
            self.read = nn.Linear(HEADER + EXTRA, N)
            return
        self.statement = nn.Linear(HEADER, WIDTH)
        self.evidence = nn.Linear(EXTRA, WIDTH, bias=False)
        self.gate = nn.Linear(WIDTH, 2 * WIDTH)
        self.down = nn.Linear(WIDTH, WIDTH)
        self.read = nn.Linear(WIDTH, N)
        self.imitate = nn.Linear(WIDTH, len(TOKENS))

    def step(self, x):
        a, b = self.gate(x).chunk(2, -1)
        return F.rms_norm(x + self.down(F.silu(a) * b), (WIDTH,), eps=1e-5)

    def forward(self, x, proxy=False):
        if self.arch == "linear":
            return self.read(x)
        h = self.statement(x[:, :HEADER])
        if not proxy:
            h = h + self.evidence(x[:, HEADER:])
        if self.arch == "single":
            y = self.step(h)
        else:
            y = z = torch.zeros_like(h)
            for _ in range(2):
                for _ in range(2):
                    z = self.step(h + z + y)
                y = self.step(y + z)
        return self.imitate(y) if proxy else self.read(y)


def train_model(model, x, mask, y, proxy=False):
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.003 if model.arch != "linear" else 0.015, weight_decay=0.05
    )
    losses = []
    for _ in range(7 if proxy else 12):
        total = 0
        for b in torch.randperm(len(x)).split(32):
            scores = model(x[b], proxy=proxy)
            truth = y[b]
            valid = mask[b]
            # A failed tactic remains negative even when another tactic proves this statement.
            bce = F.binary_cross_entropy_with_logits(scores, truth, reduction="none")
            weight = 1 + truth * (1 if proxy else 5)
            loss = (bce * weight * valid).sum() / valid.sum()
            if not proxy:
                solved = truth.sum(1) > 0
                if solved.any():
                    choice = scores.masked_fill(~valid, -1e4).log_softmax(-1)
                    gain = (truth * choice).sum(1) / truth.sum(1).clamp(min=1)
                    loss = loss - 0.25 * gain[solved].mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach()) * len(b)
        losses.append(total / len(x))
    return losses


def priors(folder):
    rows = read(folder / "imitation.json")
    x = torch.stack([encode(r["name"], r["header"]) for r in rows])
    y = torch.tensor([[w in r["tags"] for w in TOKENS] for r in rows], dtype=torch.float32)
    return x, torch.ones_like(y, dtype=torch.bool), y


def features(folder, tag):
    ps = problems(folder / (tag + ".json"))
    data = []
    for task, ln in zip(
        ps.values(), (folder / (tag + ".mcp.jsonl")).read_text(encoding="utf8").splitlines(), strict=True
    ):
        from json import loads

        entry = loads(ln)
        if entry["key"] != task.key:
            raise ValueError("Packet order")
        data.append(inputs(task, entry["info"]["packet"]))
    x, m = zip(*data)
    return list(ps), torch.stack(x), torch.stack(m)


def examples(folder):
    keys, x, mask = features(folder, "train")
    records = read(folder / "train.ledger.json")
    if keys != [r["key"] for r in records]:
        raise ValueError("Labels out of order")
    loaded = torch.tensor([not r["context_error"] for r in records])
    y = torch.tensor(
        [[r["results"].get(mode, {}).get("passed", False) for mode in MODES] for r in records],
        dtype=torch.float32,
    )
    if (y.bool() & ~mask).any():
        raise ValueError("Invalid supervision")
    return x[loaded], mask[loaded], y[loaded]


def fit(folder, out, seed=SEED):
    out.mkdir(parents=True, exist_ok=False)
    data = examples(folder)
    proxy = priors(folder)
    info = {
        "actions": list(MODES),
        "seed": seed,
        "train": len(data[0]),
        "proxy": len(proxy[0]),
        "models": {},
        "inputs": {
            f: sha(folder / f)
            for f in ("train.json", "train.mcp.jsonl", "train.ledger.json", "imitation.json")
        },
    }
    for arch in ARCH:
        torch.manual_seed(seed)
        model = Router(arch)
        aux = train_model(model, *proxy, proxy=True) if arch != "linear" else []
        torch.manual_seed(seed)
        loss = train_model(model, *data)
        weights = {
            k: v.detach().tolist() for k, v in model.state_dict().items() if not k.startswith("imitate.")
        }
        n = sum(v.numel() for k, v in model.state_dict().items() if k in weights)
        f = out / (arch + ".json")
        save(f, weights)
        info["models"][arch] = {"params": n, "proxy": aux, "loss": loss, "sha": sha(f)}
        print(arch, n, loss[0], loss[-1], flush=True)
    save(out / "observed.json", data[-1].int().tolist())
    info["observed"] = sha(out / "observed.json")
    from statistics import median

    records = read(folder / "train.ledger.json")
    info["median_seconds"] = [
        median([r["results"][w]["ns"] / 1e9 for r in records if w in r["results"]] or [1.0]) for w in MODES
    ]
    save(out / "models.json", info)


def restore(out, arch):
    path = out / (arch + ".json")
    info = read(out / "models.json")
    if info["actions"] != list(MODES) or info["models"][arch]["sha"] != sha(path):
        raise ValueError("Invalid checkpoint")
    net = Router(arch)
    if arch != "linear":
        del net.imitate
    net.load_state_dict({k: torch.tensor(v) for k, v in read(path).items()})
    if any(not torch.isfinite(p).all() for p in net.parameters()):
        raise ValueError("Nonfinite weights")
    return net.eval()


def fit_mesh(folder, out):
    fit(folder, out)
    for seed in REPLICAS:
        fit(folder, out / str(seed), seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("folder", "out"):
        parser.add_argument(key, type=Path)
    torch.set_num_threads(2)
    fit_mesh(**vars(parser.parse_args()))

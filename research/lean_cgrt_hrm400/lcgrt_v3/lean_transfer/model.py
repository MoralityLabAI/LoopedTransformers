"""Parameter-matched recurrent premise rankers and non-recurrent controls."""

import argparse
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from lcgrt_v3.lean_guidance.split import save
from lcgrt_v3.lean_hybrid.retrieve import terms
from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.lean_router.split import read

from .data import WORD, read_lines

CAP = 32
WIDTH = 24
SEEDS = (1709, 2851, 4013)
ARCH = ("linear", "single", "trm", "graph")
MODES = ("recent", "lexical", *ARCH)
STEPS = 12
FEATURES = 36


def similarity(a, b):
    return len(a & b) / math.sqrt(max(1, len(a)) * max(1, len(b)))


def parts(a, b):
    k = len(a & b)
    return [k / max(1, len(a)), k / max(1, len(b)), similarity(a, b), min(k / 6, 1)]


@lru_cache(maxsize=16384)
def pieces(name):
    return terms(name.split(".")[-1])


def short(row):
    title = pieces(row["name"])
    body = terms(row["header"].split(row["name"], 1)[-1])
    options = row["candidates"]
    score = [
        similarity(terms(c["signature"]), body)
        + 0.7 * similarity(title, pieces(c["name"]))
        + 0.3 * similarity(body, pieces(c["name"]))
        + 0.3 / (i + 1)
        for i, c in enumerate(options)
    ]
    lexical = sorted(range(len(options)), key=lambda i: -score[i])
    ids = sorted(set(range(min(CAP // 2, len(options)))) | set(lexical[: CAP // 2]))
    selected = set(ids)
    for i in lexical:
        if len(ids) >= CAP:
            break
        if i not in selected:
            ids.append(i)
            selected.add(i)
    return sorted(ids), lexical, score


def encode(row):
    ids, order, overlap = short(row)
    options = row["candidates"]
    name = row["name"].split(".")[-1]
    text = row["header"].split(row["name"], 1)[-1]
    title, body = pieces(name), terms(text)
    qwords = set(WORD.findall(text))
    goal = terms(text.rsplit(" : ", 1)[-1])
    tokens = [terms(options[i]["signature"]) for i in ids]
    frequency = Counter(w for tok in tokens for w in tok)
    rows = []
    links = []
    names = []
    for j, i in enumerate(ids):
        opt = options[i]
        label = opt["name"]
        key = label.split(".")[-1]
        names.append(label)
        sig = opt["signature"]
        premise = pieces(key)
        typ = tokens[j]
        words = set(WORD.findall(sig))
        index = name.split("_")[0]
        common = typ & body
        x = [
            1 / (i + 1),
            1 / math.sqrt(i + 1),
            math.log1p(i) / 5,
            i / max(1, len(options)),
            float(opt["kind"] in ("lemma", "theorem")),
            float(opt["kind"] == "abbrev"),
            float(label in qwords),
            float(key in qwords),
            float(index == key.split("_")[0]),
            float(len(key) > 3 and key in name),
            min(len(sig) / 512, 1),
            min(len(text) / 512, 1),
            min(len(options) / 32, 1),
            overlap[i],
            max((1 / frequency[w] for w in common), default=0),
            min(sum(1 / frequency[w] for w in common) / 4, 1),
        ]
        for a, b in [(title, premise), (body, typ), (body, premise), (title, typ), (goal, typ)]:
            x.extend(parts(a, b))
        rows.append(x)
        links.append(
            [
                0.0 if j == k else float(options[t]["name"] in words) + similarity(typ, tokens[k]) ** 2
                for k, t in enumerate(ids)
            ]
        )
    size = len(ids)
    feat = torch.zeros(CAP, FEATURES)
    graph = torch.zeros(CAP, CAP)
    if size:
        feat[:size] = torch.tensor(rows)
        graph[:size, :size] = torch.tensor(links)
    graph = graph / graph.sum(-1, keepdim=True).clamp_min(1e-6)
    mask = torch.arange(CAP) < size
    return (feat, graph, mask), names, [options[i]["name"] for i in order]


class Worker(nn.Module):
    """Mix locally recurrent state with either pooled context or signature-neighbor messages."""

    def __init__(self, arch):
        super().__init__()
        if arch not in ARCH:
            raise ValueError(arch)
        self.arch = arch
        if arch == "linear":
            self.rank = nn.Linear(FEATURES, 1)
        else:
            self.input = nn.Linear(FEATURES, WIDTH)
            self.mix = nn.Linear(WIDTH, WIDTH, bias=False)
            self.gate = nn.Linear(WIDTH, 2 * WIDTH)
            self.down = nn.Linear(WIDTH, WIDTH)
            self.rank = nn.Linear(WIDTH, 1)

    def update(self, state, message):
        x = state + self.mix(message)
        a, b = self.gate(x).chunk(2, -1)
        return F.rms_norm(x + self.down(F.silu(a) * b), (WIDTH,), eps=1e-5)

    def forward(self, x, graph, mask):
        if self.arch == "linear":
            return self.rank(x).squeeze(-1)
        valid = mask.unsqueeze(-1)
        base = self.input(x) * valid

        def context(t):
            mean = (t * valid).sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp_min(1)
            if self.arch == "trm":
                return mean.expand_as(t)
            return torch.where(graph.sum(-1, keepdim=True) > 0, torch.bmm(graph, t), mean)

        if self.arch == "single":
            y = self.update(base, context(base))
        else:
            z = y = torch.zeros_like(base)
            for _ in range(2):
                for _ in range(2):
                    z = self.update(base + z + y, context(base + z)) * valid
                y = self.update(y + z, context(z)) * valid
        return self.rank(y).squeeze(-1)


def dataset(rows):
    examples = []
    labels = []
    for r in rows:
        features, names, _ = encode(r)
        y = torch.zeros(CAP)
        y[: len(names)] = torch.tensor([n in r["labels"] for n in names], dtype=torch.float32)
        examples.append(features)
        labels.append(y)
    return (*[torch.stack(v) for v in zip(*examples, strict=True)], torch.stack(labels))


def fit(net, ds, seed):
    x, graph, mask, y = ds
    rng = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=0.018 if net.arch == "linear" else 0.003, weight_decay=0.02)
    curve = []
    for _ in range(STEPS):
        agg = 0.0
        for b in torch.randperm(len(x), generator=rng).split(64):
            m = mask[b]
            gold = y[b]
            logits = net(x[b], graph[b], m)
            ce = F.binary_cross_entropy_with_logits(logits, gold, reduction="none")
            loss = (ce * (1 + gold * 5) * m).sum() / m.sum()
            hit = gold.sum(-1) > 0
            if hit.any():
                logp = logits.masked_fill(~m, -1e5).log_softmax(-1)
                cost = -(logp * gold).sum(-1) / gold.sum(-1).clamp_min(1)
                loss = loss + 0.6 * cost[hit].mean()
            if not torch.isfinite(loss):
                raise ArithmeticError("Nonfinite loss")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            agg += float(loss.detach()) * len(b)
        curve.append(agg / len(x))
    return curve


def parameters(net):
    return sum(x.numel() for x in net.parameters())


def train(folder, out):
    torch.set_num_threads(2)
    rows = read_lines(folder / "fit.jsonl")
    split = read(folder / "split.json")
    if sha(folder / "fit.jsonl") != read(folder / "corpus.json")["fit"]["sha256"]:
        raise ValueError("Different training inputs")
    if not {r["module"] for r in rows} <= set(split["fit"]) or set(split["fit"]) & set(split["new"]):
        raise ValueError("Training overlap")
    out.mkdir(exist_ok=False)
    ds = dataset(rows)
    print("examples", len(rows), "positive labels retained", int(ds[-1].sum()), flush=True)
    logs = {}
    for seed in SEEDS:
        for arch in ARCH:
            torch.manual_seed(seed)
            net = Worker(arch)
            curve = fit(net, ds, seed)
            name = f"{arch}-{seed}.json"
            save(out / name, {k: v.tolist() for k, v in net.state_dict().items()})
            logs[name] = {"params": parameters(net), "curve": curve, "sha256": sha(out / name)}
            print(name, parameters(net), round(curve[-1], 5), flush=True)
    save(
        out / "manifest.json",
        {"seeds": SEEDS, "epochs": STEPS, "train": sha(folder / "fit.jsonl"), "models": logs},
    )


class Experts:
    def __init__(self, out):
        self.meta = read(out / "manifest.json")
        self.nets = {}
        for arch in ARCH:
            self.nets[arch] = []
            for seed in SEEDS:
                name = f"{arch}-{seed}.json"
                if sha(out / name) != self.meta["models"][name]["sha256"]:
                    raise ValueError("Wrong checkpoint")
                model = Worker(arch)
                model.load_state_dict({k: torch.tensor(v) for k, v in read(out / name).items()})
                self.nets[arch].append(model.eval())

    @torch.inference_mode()
    def orders(self, row, only=None):
        if only is not None and only not in (*MODES, "hybrid"):
            raise ValueError("Unknown local worker")
        inputs, names, lexical = encode(row)
        data = tuple(t.unsqueeze(0) for t in inputs)
        result = {"lexical": lexical, "recent": [c["name"] for c in row["candidates"]]}

        def rank(values):
            return [names[i] for i in torch.argsort(values, descending=True, stable=True).tolist()]

        for arch, nets in self.nets.items():
            if only is not None and arch != only and not (only == "hybrid" and arch in ("trm", "graph")):
                continue
            votes = torch.stack([net(*data)[0, : len(names)].sigmoid() for net in nets])
            result[arch] = rank(votes.mean(0))
            for seed, vote in zip(SEEDS, votes, strict=True):
                result[f"{arch}_{seed}"] = rank(vote)
        return result


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("folder", type=Path)
    a.add_argument("out", type=Path)
    train(**vars(a.parse_args()))

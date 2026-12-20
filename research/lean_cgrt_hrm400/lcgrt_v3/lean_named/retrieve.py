"""A shared local block with two kinds of neighbor messages and competition."""

import json
from collections import defaultdict, deque
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from lcgrt_v3.lean_order.algebra import le
from lcgrt_v3.lean_order.emit import digest
from lcgrt_v3.lean_order.fit import signature
from lcgrt_v3.lean_order.graph import Task, weakness

from .data import require

KINDS = ("linear", "single", "double")
MODES = ("first", "area", "links", *KINDS, "tie")
WIDTH = 16
DIM = 26


def groups(t):
    """Parallel choices along one shortest directed variable path."""
    edges = defaultdict(list)
    adj = defaultdict(list)
    for i, (x, _, y, _) in enumerate(t.facts):
        if (x, y) not in edges:
            adj[x].append(y)
        edges[x, y].append(i)
    todo = deque([t.src])
    path = {t.src: []}
    while todo:
        x = todo.popleft()
        if x == t.dst:
            return path[x]
        for y in adj[x]:
            if y not in path:
                path[y] = [*path[x], edges[x, y]]
                todo.append(y)
    return []


def slack(t):
    return [weakness(u, t.n) - weakness(v, t.n) for _, u, _, v in t.facts]


def best(t, route, scores, links):
    # For each last edge retain the best partial path ending with that edge.
    if not route:
        return []
    dp = {None: (0, 0.0, ())}
    for layer in route:
        nxt = {}
        for j in layer:
            choices = []
            for i, (matches, value, seq) in dp.items():
                prev = t.start if i is None else t.facts[i][3]
                hit = int(links and le(prev, t.facts[j][1]))
                choices.append((matches + hit, value + scores[j], seq + (j,)))
            nxt[j] = max(choices, key=lambda s: s[:2])
        dp = nxt
    return sorted(
        max(
            ((a + int(links and le(t.facts[i][3], t.end)), b, p) for i, (a, b, p) in dp.items()),
            key=lambda s: s[:2],
        )[2]
    )


def features(t):
    # Each row is a premise. Matrices connect by composition and by competition.
    m = len(t.facts)
    adj = torch.zeros((3, m, m))
    rows = []
    for i, (x, u, y, v) in enumerate(t.facts):
        before = [j for j, (_, _, z, w) in enumerate(t.facts) if z == x and le(w, u)]
        after = [j for j, (z, w, _, _) in enumerate(t.facts) if z == y and le(v, w)]
        same = [j for j, (a, _, b, _) in enumerate(t.facts) if a == x and b == y]
        for k, neighbors in enumerate((before, after, same)):
            if neighbors:
                adj[k, i, neighbors] = 1 / len(neighbors)
        rows.append(
            signature(u, t.n)
            + signature(v, t.n)
            + signature(t.start, t.n)
            + signature(t.end, t.n)
            + [
                int(x == t.src),
                int(y == t.dst),
                int(x == t.src and le(t.start, u)),
                int(y == t.dst and le(v, t.end)),
                len(before) / 5,
                len(after) / 5,
            ]
        )
    return torch.tensor(rows, dtype=torch.float32).reshape(m, DIM), adj


class Loop(nn.Module):
    """Tied gated updates. Same six calls, widths and parameter count in both variants."""

    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.encode = nn.Linear(DIM, WIDTH)
        self.message = nn.Linear(3 * WIDTH, WIDTH, bias=False)
        self.mix = nn.Linear(WIDTH, WIDTH * 2)
        self.back = nn.Linear(WIDTH, WIDTH)
        self.score = nn.Linear(WIDTH, 1)

    def forward(self, x, adj):
        h = self.encode(x)
        y = z = torch.zeros_like(h)
        for i in range(6):
            answer = self.kind == "single" or i % 3 == 2
            q = y if self.kind == "single" else (z if answer else z + y)
            messages = (adj @ q[:, None]).transpose(1, 2).flatten(2)
            u = F.rms_norm(q + h + self.message(messages), (WIDTH,), eps=1e-5)
            a, b = self.mix(u).chunk(2, -1)
            nxt = F.rms_norm((y if answer else z) + self.back(F.silu(a) * b), (WIDTH,), eps=1e-5)
            if answer:
                y = nxt
            else:
                z = nxt
        return self.score(y).squeeze(-1)


def net(k):
    if k not in KINDS:
        raise ValueError("Unknown model")
    return nn.Linear(DIM, 1) if k == "linear" else Loop(k)


def logits(model, x, adj):
    return model(x).squeeze(-1) if isinstance(model, nn.Linear) else model(x, adj)


class Selector:
    def __init__(self, root):
        torch.set_num_threads(1)
        meta = json.loads((root / "models.json").read_text())
        require(meta["plan"] == digest(Path(__file__).with_name("PLAN.md")))
        self.models = {}
        for k in KINDS:
            p = root / (k + ".pt")
            require(digest(p) == meta[k]["sha256"])
            model = net(k)
            model.load_state_dict(torch.load(p, weights_only=True, map_location="cpu"))
            self.models[k] = model.eval()

    @torch.no_grad()
    def propose(self, task, mode="double"):
        if mode not in MODES:
            raise ValueError("Unknown selector")
        t = Task.read(task)
        route = groups(t)
        if mode == "first" or not route:
            return sorted(layer[0] for layer in route)
        if mode in ("area", "links"):
            scores = slack(t)
        else:
            x, adj = features(t)
            scores = logits(self.models["double" if mode == "tie" else mode], x[None], adj[None])[0].tolist()
        return best(t, route, scores, mode in ("links", "tie"))

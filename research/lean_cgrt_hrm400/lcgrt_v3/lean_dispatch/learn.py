"""Train a controller from checked attempts, then bind the comparison to its inputs."""

import sys
from pathlib import Path

import numpy as np

from ..lean_reprove.host import digest, line, save
from ..lean_reprove.search import key, require
from ..lean_reprove.service import Adviser
from .programs import LANES, cases, path_for, read
from .scheduler import DEPTH, KINDS, WIDTH, features, observe, portable, tokens

HERE = Path(__file__).parent


def greedy(records):
    # Greedy maximum coverage. Resolve ties by mean cost, then original order.
    order = []
    uncovered = set(range(len(records)))
    for _ in LANES:

        def preference(k, remaining=uncovered):
            cover = sum(records[i][k]["winner"] is not None for i in remaining)
            return (-cover, sum(p[k]["beats"] for p in records), LANES.index(k))

        lane = min((k for k in LANES if k not in order), key=preference)
        order.append(lane)
        uncovered = {i for i in uncovered if records[i][lane]["winner"] is None}
    return order


def train_inputs(root):
    agent = Adviser(root, "mesh")
    records = []
    examples = []
    rng = np.random.default_rng(6621)
    for i, p in enumerate(cases(root, "train")):
        r = read(path_for(root, "train", i))
        require((p["target"], p["origin"]) == (r["name"], r["origin"]))
        initial = r["checked"][0][1]
        if initial["status"] == "solved":
            require(not r["programs"])
            continue
        goal = initial["goals"][0]
        x = features(goal, agent.order(p["origin"], line(goal)))
        record = r["programs"]
        records.append(record)
        success = [float(record[k]["winner"] is not None) for k in LANES]
        opened = [float(record[k]["open"] > 0) for k in LANES]
        cost = [np.log1p(record[k]["beats"] / 100000) for k in LANES]
        failures = [l for l, s in zip(LANES, success, strict=True) if not s]
        # Only observations of earlier misses enter the history.
        for size in (0, 1, 1, 2, 2, 3, 4, 5):
            past = rng.permutation(len(failures))[:size]
            history = [observe(failures[j], record[failures[j]]) for j in past]
            examples.append((tokens(x, history), success, opened, cost))
    return [np.asarray(z, dtype=np.float32) for z in zip(*examples, strict=True)], greedy(records)


def fit(arrays, dual):
    import torch
    import torch.nn.functional as F
    from torch import nn

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(51207)
    x, hit, opened, cost = [torch.from_numpy(a) for a in arrays]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.encode = nn.Linear(x.size(-1), WIDTH)
            self.qkv = nn.Linear(WIDTH, 3 * WIDTH, bias=False)
            self.mix = nn.Linear(WIDTH, WIDTH)
            self.expand = nn.Linear(WIDTH, WIDTH)
            self.shrink = nn.Linear(WIDTH, WIDTH)
            self.score = nn.Linear(WIDTH, 3)

        def step(self, t):
            def norm(t):
                return t * torch.rsqrt(t.square().mean(-1, True) + 1e-5)

            u = norm(t)
            q, k, v = self.qkv(u).chunk(3, -1)
            h = u + self.mix(((q @ k.transpose(-1, -2)) * 0.25).softmax(-1) @ v)
            return norm(h + self.shrink(torch.tanh(self.expand(h))))

        def forward(self, X):
            anchor = self.encode(X)
            y = z = torch.zeros_like(anchor)
            for _ in range(DEPTH // 3):
                if dual:
                    for _ in range(2):
                        z = self.step(anchor + y + z)
                    y = self.step(y + z)
                else:
                    for _ in range(3):
                        y = self.step(anchor + y)
            return self.score(y)

    net = Net()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.04)
    gen = torch.Generator().manual_seed(337)
    for _ in range(30):
        for j in torch.randperm(len(x), generator=gen).split(128):
            logits, op, work = net(x[j]).unbind(-1)
            valid = x[j, :, len(LANES)] == 0
            # Prefer inexpensive proofs among redundant successes. Unsolved cases
            # still supervise progress, failure risk and computational work.
            target = hit[j] * torch.exp(-0.25 * cost[j])
            target = target / target.sum(-1, True).clamp_min(1e-6)
            rank = -(target * F.log_softmax(logits.masked_fill(~valid, -1e5), -1)).sum(-1)
            risk = F.binary_cross_entropy_with_logits(
                logits, hit[j], reduction="none", pos_weight=x.new_tensor(6.0)
            )
            progress = F.binary_cross_entropy_with_logits(op, opened[j], reduction="none")
            effort = F.smooth_l1_loss(work, cost[j], reduction="none")
            loss = rank.mean() + ((0.3 * risk + 0.2 * progress + 0.1 * effort)[valid]).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
    weights = {n: t.detach().numpy() for n, t in net.state_dict().items()}
    with torch.no_grad():
        scores = net(x)[:, :, 0].numpy()
    got = np.stack([portable(weights, row, dual) for row in arrays[0]])
    require(np.allclose(got, scores, rtol=1e-4, atol=1e-4))
    return weights


def pins(root):
    files = ("scheduler.npz", "scheduler.json", "portable.json", "types.jsonl", "train.json")
    refs = {k: digest(root / k) for k in files}
    for k in ("programs.py", "scheduler.py", "learn.py", "PLAN.md", "registration.json"):
        refs[k] = digest(HERE / k)
    refs["train_cases"] = key(line([digest(path_for(root, "train", i)) for i in range(192)]))
    refs["eval_cases"] = key(line([[p["origin"], p["target"]] for p in cases(root, "eval")]))
    return refs


def verify_freeze(root):
    require(read(root / "freeze.json") == pins(root))
    return digest(root / "freeze.json")


def train(root):
    arrays, static = train_inputs(root)
    state = {}
    counts = {}
    for k in KINDS:
        block = fit(arrays, k == "dual")
        counts[k] = sum(a.size for a in block.values())
        state.update({k + "/" + n: v for n, v in block.items()})
    path = root / "scheduler.npz"
    if not path.exists():
        with path.open("xb") as f:
            np.savez(f, **state)
    with np.load(path, allow_pickle=False) as old:
        require(set(old.files) == set(state) and all(np.array_equal(old[k], a) for k, a in state.items()))
    meta = {
        "lanes": LANES,
        "greedy": static,
        "parameters": counts,
        "examples": len(arrays[0]),
        "archive": digest(path),
        "base": digest(root / "portable.json"),
    }
    save(root / "scheduler.json", line(meta) + "\n")
    save(root / "freeze.json", line(pins(root)) + "\n")
    print(meta, verify_freeze(root))


if __name__ == "__main__":
    train(Path(sys.argv[1]))

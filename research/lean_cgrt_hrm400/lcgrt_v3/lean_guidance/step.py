"""Train tiny post-normalized recursive workers to predict Lean transition outcomes."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from lcgrt_v3.lean_mesh.context import dag
from lcgrt_v3.lean_mesh.train import sha

from .mine import PROBES
from .split import save

TOKENS = (
    "∀",
    "∃",
    "→",
    "↔",
    "∧",
    "∨",
    "¬",
    "≠",
    "=",
    "≤",
    "≥",
    "<",
    ">",
    "∈",
    "⊆",
    "∘",
    " + ",
    " * ",
    " - ",
    " ^ ",
    " / ",
    "∑",
    "∏",
    "⊥",
    "⊤",
    " : ",
    " 0",
    " 1",
)
WIDTH = 48
DIM = len(TOKENS) * 2 + 10 + 64
N = len(PROBES)


def encode(target, variables, history, n_goals):
    # Features are derived strictly from the current Lean state and path.
    context = " ".join(str(t) for _, t in variables)
    bits = [float(token in source) for source in (target, context) for token in TOKENS]
    bits.extend(
        [
            min(len(target), 500) / 500,
            min(len(variables), 32) / 32,
            min(len(history), 6) / 6,
            min(n_goals, 6) / 6,
            float(any(t == target for _, t in variables)),
            float(target.startswith("∀")),
            float(target.startswith("∃")),
            float(target.startswith("¬")),
            float(re.search(r"\b(?:Ideal|Submodule|Set|Subgroup)\b", target) is not None),
            float("fun " in target),
        ]
    )
    vec = np.concatenate(
        [
            np.array(bits, dtype=np.float32),
            dag._signed_hash_vec(target, 40),
            dag._signed_hash_vec(context, 16),
            dag._signed_hash_vec(" ".join(history[-2:]), 8),
        ]
    )
    return torch.from_numpy(vec)


class Recursive(nn.Module):
    """Two states and a single gated update reused six times."""

    def __init__(self):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(DIM, WIDTH), nn.RMSNorm(WIDTH))
        self.gate = nn.Linear(WIDTH, 2 * WIDTH)
        self.proj = nn.Linear(WIDTH, WIDTH)
        self.read = nn.Linear(WIDTH, 2 * N + dag.NUM_FAMILIES)

    def update(self, x):
        a, b = self.gate(x).chunk(2, -1)
        return F.rms_norm(x + self.proj(F.silu(a) * b), (WIDTH,), eps=1e-5)

    def forward(self, x):
        x = self.input(x)
        y = z = torch.zeros_like(x)
        for _ in range(2):
            for _ in range(2):
                z = self.update(z + x + y)
            y = self.update(y + z)
        return self.read(y)


def data(folder):
    plan = json.loads((folder / "plan.json").read_bytes())
    if plan["probes"] != list(PROBES):
        raise ValueError("Inconsistent action order")
    records = []
    failures = []
    for key in plan["keys"]:
        row = json.loads((folder / (key + ".json")).read_bytes())
        if key != row["task"]:
            raise ValueError("Mismatched trace")
        if "failure" in row:
            failures.append(key)
        for state in row["steps"]:
            records.append((key, row["module"], state))
    return plan, records, failures


def tensors(rows):
    x = []
    y = []
    family = []
    for _, _, r in rows:
        x.append(encode(r["target"], r["variables"], r["history"], r["n_goals"]))
        result = r["results"]
        changed = [result[t]["status"] in ("ok", "solved") for t in PROBES]
        reduced = [changed[i] and result[t]["goals"] < r["n_goals"] for i, t in enumerate(PROBES)]
        y.append(changed + reduced)
        teacher = r["teacher"]
        family.append(
            dag.classify_tactic_family(teacher) if result[teacher]["status"] in ("ok", "solved") else -100
        )
    return torch.stack(x), torch.tensor(y, dtype=torch.float32), torch.tensor(family)


def fit(net, values, epochs):
    x, y, family = values
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.05)
    for _ in range(epochs):
        out = net(x)
        loss = F.binary_cross_entropy_with_logits(out[:, : 2 * N], y)
        loss = loss + 0.06 * F.cross_entropy(out[:, 2 * N :], family, ignore_index=-100)
        if not torch.isfinite(loss):
            raise ArithmeticError("Non-finite loss")
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    return net.eval()


def score(out):
    return out[..., :N].sigmoid() + out[..., N : 2 * N].sigmoid()


def measure(scores, y):
    order = scores.argsort(dim=-1, descending=True, stable=True)
    ranked = y[:, :N].gather(1, order)
    return {
        "states": len(y),
        "any_change": int(ranked.amax(dim=1).sum()),
        "top1": int(ranked[:, 0].sum()),
        "top3": int(ranked[:, :3].amax(dim=1).sum()),
    }


@torch.inference_mode()
def predict(net, target, variables, history, n_goals):
    output = net(encode(target, variables, history, n_goals))
    return dict(zip(PROBES, score(output).tolist()))


def train(folder, out, seed=43, epochs=32):
    torch.manual_seed(seed)
    plan, records, failed = data(folder)
    # One theorem per module, in stable digest order before observing any outcomes.
    boundary = len(plan["keys"]) - 20
    training = set(plan["keys"][:boundary])
    tr = [r for r in records if r[0] in training]
    va = [r for r in records if r[0] not in training]
    if {m for _, m, _ in tr} & {m for _, m, _ in va}:
        raise ValueError("Module overlap")
    work = tensors(tr)
    x, y, _ = tensors(va)
    out.mkdir(exist_ok=False, parents=True)
    recurrence = fit(Recursive(), work, epochs)
    linear = fit(nn.Linear(DIM, 2 * N + dag.NUM_FAMILIES), work, epochs)
    freq = work[1][:, :N].mean(0)
    with torch.inference_mode():
        policies = {
            "frequency": freq.expand(len(x), -1),
            "linear": score(linear(x)),
            "recursive": score(recurrence(x)),
        }
    stats = {k: measure(scores, y) for k, scores in policies.items()}
    rows = []
    for i, (key, module, r) in enumerate(va):
        rows.append(
            {
                "task": key,
                "module": module,
                "state": r["state"],
                "changed": y[i, :N].tolist(),
                "scores": {k: s[i].tolist() for k, s in policies.items()},
            }
        )
    path = out / "worker.pt"
    torch.save({"recursive": recurrence.state_dict(), "linear": linear.state_dict(), "frequency": freq}, path)
    info = {
        "seed": seed,
        "epochs": epochs,
        "actions": list(PROBES),
        "train_keys": plan["keys"][:boundary],
        "source_sha256": plan["training"],
        "worker_sha256": sha(path),
        "failed": failed,
        "parameters": sum(p.numel() for p in recurrence.parameters()),
        "train_states": len(tr),
        "validation": stats,
    }
    save(out / "probe-pairs.json", rows)
    save(out / "worker.json", info)
    print(json.dumps({k: v for k, v in info.items() if k != "train_keys"}))


def load(path):
    meta = json.loads(path.with_suffix(".json").read_bytes())
    if sha(path) != meta["worker_sha256"] or list(PROBES) != meta["actions"]:
        raise ValueError("Wrong model or actions")
    worker = Recursive()
    state = torch.load(path, map_location="cpu", weights_only=True)
    worker.load_state_dict(state["recursive"])
    return worker.eval(), dict(zip(PROBES, state["frequency"].tolist()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    train(**vars(parser.parse_args()))

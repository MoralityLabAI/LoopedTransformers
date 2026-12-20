"""Train proof selection on subgraphs of a Lean-checked witness pool."""

import json
import random
import sys
from hashlib import sha256
from pathlib import Path

import torch
from research_gym.core import (
    CandidateState,
    HybridProposal,
    SoundnessType,
    certify_and_apply,
)
from torch import nn

from lcgrt_v3.lean_hybrid.fit import Loop, optimize
from lcgrt_v3.lean_hybrid.pack import POLICY

from .emit import Compiler
from .regions import ORDER, basis, compatible, maximum, saturate

SEED = 83
STRATEGIES = ("degree", "linear", "loop", "exact")


def pool(root):
    top, proof, _ = saturate(["AB"] * 3)
    compiler = Compiler(proof)
    for v in top:
        compiler.witness(v)
    for a, b in ORDER:
        compiler.edge(a, b)
    file = compiler.render([top[i] for i in maximum(compatible(top))])
    (root / "Pool.lean").write_bytes(file.encode())


def attributes(t):
    p, n = t
    a, b = basis(t)
    words = (*a, *b)
    return [
        len(p) / 63,
        len(n) / 63,
        (len(p) + len(n)) / 63,
        abs(len(p) - len(n)) / 63,
        len(a),
        len(b),
        len(words),
        int("" in p),
        int("" in n),
        max(map(len, words)) / 7,
        sum(map(len, words)) / 12,
        *(sum(w.count(s) for w in words) / 4 for s in "abBA"),
    ]


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def stats(nums, den):
    if not nums:
        return [0, 0, 0]
    return [min(nums) / den, max(nums) / den, sum(nums) / (len(nums) * den)]


def inputs(attrs, edges, mask):
    n = mask.bit_count()
    degrees = [(e & mask).bit_count() for e in edges]
    out = []
    for i in bits(mask):
        adj = edges[i] & mask
        d = degrees[i]
        local = [(edges[j] & adj).bit_count() for j in bits(adj)]
        out.append(
            [
                d / n,
                n / 64,
                d / (n - 1) if n > 1 else 0,
                sum(k == d - 1 for k in local) / max(1, d),
                sum(local) / max(1, d * (d - 1)),
                *stats(local, max(1, d)),
                *stats([degrees[j] for j in bits(mask & ~adj) if i != j], n),
                *attrs[i],
            ]
        )
    return torch.tensor(out, dtype=torch.float32)


def examples(n=1024):
    top, _, _ = saturate(["AB"] * 3)
    edges = compatible(top)
    attrs = list(map(attributes, top))
    rng = random.Random(SEED)
    x = torch.zeros(n, 28, 26)
    y = torch.zeros(n, 28)
    mask = torch.zeros(n, 28, dtype=torch.bool)
    rows = []
    for k in range(n):
        size = rng.randint(12, 28)
        alive = sum(1 << i for i in rng.sample(range(len(top)), size))
        choice = maximum(edges, alive)
        target = [i for i in bits(alive) if 1 + len(maximum(edges, alive & edges[i])) == len(choice)]
        x[k, :size] = inputs(attrs, edges, alive)
        mask[k, :size] = True
        y[k, :size] = torch.tensor([float(i in target) for i in bits(alive)])
        rows.append([list(bits(alive)), target, choice])
    return x, mask, y, rows


def models():
    return {"linear": nn.Linear(26, 1), "loop": Loop(width=20)}


def fit(root):
    x, mask, y, rows = examples()
    torch.manual_seed(SEED)
    fitted = models()
    for k, m in fitted.items():
        optimize(m, x, mask, y, 8, SEED)
        print(k, sum(p.numel() for p in m.parameters()))
    torch.save({k: m.state_dict() for k, m in fitted.items()}, root / "experts.pt")
    data = {
        "seed": SEED,
        "epochs": 8,
        "pool": sha256((root / "Pool.lean").read_bytes()).hexdigest(),
        "rows": rows,
    }
    (root / "fit.json").write_bytes(json.dumps(data).encode())


def load(root):
    fitted = models()
    weights = torch.load(root / "experts.pt", weights_only=True, map_location="cpu")
    for k, m in fitted.items():
        m.load_state_dict(weights[k])
        m.eval()
    return fitted


def prune(state, edges, chosen):
    """Permanently prune only inside this branch after committing to the latest point."""
    if not chosen or len(set(chosen)) != len(chosen):
        raise ValueError("Expected a fresh choice")
    selected = chosen[-1]
    if not all(0 <= i < len(edges) for i in chosen) or "take" not in state.domains[str(selected)]:
        raise ValueError("Ineligible point")
    proposed = CandidateState(
        {
            k: domain if (edges[selected] >> int(k)) & 1 else frozenset({"out"})
            for k, domain in state.domains.items()
        }
    )

    def exact(p):
        expected = {
            str(i): frozenset({"out", "take"}) if all((edge >> j) & 1 for j in chosen) else frozenset({"out"})
            for i, edge in enumerate(edges)
        }
        return p.proposed_state.domains == expected

    result = certify_and_apply(
        state, HybridProposal(proposed, SoundnessType.UNKNOWN), policy=POLICY, verifier_context=exact
    )
    if not result.accepted or result.verified_soundness != SoundnessType.ENV_SOUND_DEAD:
        raise ValueError("Unsafe branch update")
    return result.after


@torch.inference_mode()
def choose(fitted, top, edges, method):
    if method == "exact":
        return maximum(edges)
    if method not in STRATEGIES:
        raise ValueError("Unknown ranker")
    attrs = list(map(attributes, top))
    state = CandidateState({str(i): frozenset({"out", "take"}) for i in range(len(edges))})
    chosen = []
    while True:
        alive = sum(1 << int(i) for i, d in state.domains.items() if "take" in d)
        if not alive:
            return chosen
        if method == "degree":
            best = max(bits(alive), key=lambda i: (alive & edges[i]).bit_count())
        else:
            x = inputs(attrs, edges, alive)
            m = fitted[method]
            scores = m(x).flatten() if method == "linear" else m(x, torch.ones(len(x), dtype=torch.bool))
            best = list(bits(alive))[int(scores.argmax())]
        chosen.append(best)
        state = prune(state, edges, chosen)


if __name__ == "__main__":
    {"pool": pool, "fit": fit}[sys.argv[1]](Path(sys.argv[2]))

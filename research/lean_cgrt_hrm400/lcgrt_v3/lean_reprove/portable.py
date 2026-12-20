"""Float32 CPU retrieval for unpadded candidate lists. Only export imports PyTorch."""

import json
import sys
from pathlib import Path

import numpy as np

from .host import digest, line, save

KINDS = ("linear", "loop", "dual", "router")


def export(root):
    import torch

    meta = json.loads((root / "workers.json").read_text())
    weights = {k: meta[k] for k in ("signatures.jsonl", "scopes.jsonl")}
    for k in KINDS:
        p = root / f"{k}.pt"
        if digest(p) != meta[k]["sha256"]:
            raise ValueError("Unexpected input weights")
        dest = root / f"{k}.npz"
        state = torch.load(p, weights_only=True, map_location="cpu")
        arrays = {n: w.numpy() for n, w in state.items()}
        if not dest.exists():
            with dest.open("xb") as f:
                np.savez(f, **arrays)
        with np.load(dest, allow_pickle=False) as saved:
            if set(saved.files) != set(arrays) or not all(
                np.array_equal(saved[n], a) for n, a in arrays.items()
            ):
                raise ValueError("Weight export differs")
        weights[k] = {
            "source": digest(p),
            "arrays": digest(dest),
            "parameters": sum(a.size for a in arrays.values()),
        }
    save(root / "portable.json", line(weights) + "\n")


def softmax(x):
    v = np.exp(x - x.max(axis=-1, keepdims=True))
    return v / v.sum(axis=-1, keepdims=True)


def norm(x):
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + np.float32(1e-5))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def dense(m, x, k):
    return x @ m[k + ".weight"].T + m.get(k + ".bias", 0)


def recurrent(m, x, dual):
    anchor = dense(m, x, "encode")

    def step(q):
        h = norm(q)
        a, b, v = np.split(dense(m, h, "qkv"), 3, axis=-1)
        h = h + dense(m, softmax((a @ b.T) * np.float32(0.25)) @ v, "mix")
        u, w = np.split(dense(m, h, "gate"), 2, axis=-1)
        return norm(h + dense(m, (u * sigmoid(u)) * w, "out"))

    y = z = np.zeros_like(anchor)
    for _ in range(2):
        if dual:
            for _ in range(2):
                z = step(anchor + y + z)
            y = step(y + z)
        else:
            for _ in range(3):
                y = step(anchor + y)
    return dense(m, y, "score")[:, 0]


def router(m, x, votes):
    cols = []
    for s in votes:
        cols.extend([np.maximum(-10, s - s.max()), softmax(s)])
    proj = dense(m, np.column_stack([x, *cols]), "project")
    state = np.tanh(proj)
    for _ in range(2):
        att = softmax(dense(m, state, "vote")[:, 0])
        message = (state * att[:, None]).sum(axis=0)
        inp = np.concatenate((proj, np.broadcast_to(message, proj.shape)), axis=-1)

        def parts(a, k):
            return np.split(a @ m[f"cell.weight_{k}"].T + m[f"cell.bias_{k}"], 3, axis=-1)

        a, b, c = parts(inp, "ih")
        u, v, w = parts(state, "hh")
        update = sigmoid(b + v)
        candidate = np.tanh(c + sigmoid(a + u) * w)
        state = candidate + update * (state - candidate)
    return dense(m, state, "vote")[:, 0]


class Portable:
    def __init__(self, root, mode="mesh"):
        meta = json.loads((root / "portable.json").read_text())
        for f in ("signatures.jsonl", "scopes.jsonl"):
            if digest(root / f) != meta[f]:
                raise ValueError("Index does not match checkpoint")
        wanted = KINDS if mode in ("mesh", "router") else (() if mode == "shape" else (mode,))
        self.weights = {}
        for k in wanted:
            if k not in KINDS:
                raise ValueError("Invalid worker")
            p = root / f"{k}.npz"
            if digest(p) != meta[k]["arrays"]:
                raise ValueError("Array hash mismatch")
            with np.load(p, allow_pickle=False) as z:
                self.weights[k] = {n: z[n] for n in z.files}

    def scores(self, x):
        votes = {}
        for k, m in self.weights.items():
            if k == "linear":
                s = (x @ m["weight"].T + m["bias"])[:, 0]
            elif k == "router":
                s = router(m, x, list(votes.values()))
            else:
                s = recurrent(m, x, k == "dual")
            if not np.isfinite(s).all():
                raise ArithmeticError("Nonfinite logits")
            # Equal token vectors have equal scores in the exact, permutation-equivariant
            # network. Batched CPU kernels can differ in the low bits by row position.
            # Reuse the first score before stable sorting or passing votes to the router.
            _, first, inverse = np.unique(x, axis=0, return_index=True, return_inverse=True)
            votes[k] = s[first[inverse.reshape(-1)]]
        return votes

    def rank(self, opts):
        order = {"shape": [r[1] for r in opts]}
        if not opts:
            return {k: [] for k in order.keys() | self.weights.keys()}
        x = np.asarray([r[2] for r in opts], np.float32)
        for k, s in self.scores(x).items():
            order[k] = [opts[i][1] for i in np.argsort(-s, kind="stable")]
        return order


if __name__ == "__main__":
    export(Path(sys.argv[1]))

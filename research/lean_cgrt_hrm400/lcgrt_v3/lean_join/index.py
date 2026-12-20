"""Two-goal retrieval over allowed declaration signatures and shallow term trees."""

import json

import numpy as np

from lcgrt_v3.lean_focus.retrieval import head, rank_shape, validate
from lcgrt_v3.lean_hybrid.retrieve import Space, rows, terms, top

from .mine import split

WIDTH = 16
DIM = 26


def skeleton(tree, path=""):
    label = head(tree)
    if label not in ("?", "*", "%") and not label.startswith("$"):
        yield path + "=" + label
    if isinstance(tree, list):
        for i, x in enumerate(tree[:0:-1]):
            yield from skeleton(x, path + str(i))


def positions(pattern, rule):
    if pattern == "?":
        yield rule
    elif isinstance(pattern, list) and isinstance(rule, list) and pattern[0] == rule[0]:
        for sub, match in zip(pattern[:0:-1], rule[:0:-1]):
            yield from positions(sub, match)


def normalize(x):
    if isinstance(x, list):
        return tuple(normalize(y) for y in x)
    return "%" if x.startswith("$") else x


def variables(prefix):
    # Only named, explicit binders at the outer level.
    out = []
    start = depth = 0
    for i, c in enumerate(prefix):
        if c in "({[⟨":
            if depth == 0:
                start = i
            depth += 1
        elif c in ")}]⟩":
            depth -= 1
            if depth == 0 and prefix[start] == "(":
                out.extend(k for k in prefix[start + 1 : i].split(":", 1)[0].split() if k.isidentifier())
    return out


def jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


def slot_data(name, sig, ty, goal, base, rank):
    found = tuple(normalize(x) for x in positions(goal["shape"], sig[0]))
    pre, concl = split(ty) or ("", ty)
    return {
        "name": name,
        "args": variables(pre),
        "holes": found,
        "heads": {x[0] if isinstance(x, tuple) else x for x in found} - {"*", "%", "?"},
        "type": terms(pre),
        "body": terms(concl),
        "vocab": terms(name),
        "features": [
            base,
            1 / (1 + rank),
            rank_shape(sig, goal) / 8,
            jaccard(terms(goal["target"]), terms(concl)),
            len(sig[1]) / 6,
            len(found) / 2,
            len(set(found)) == 1,
            any(isinstance(x, tuple) for x in found),
            head(sig[0]) == head(goal["shape"]),
        ],
    }


def pair(a, b):
    return (
        a["features"]
        + b["features"]
        + [
            bool(a["holes"] and set(a["holes"]) & set(b["holes"])),
            bool(a["heads"] & b["heads"]),
            jaccard(a["type"], b["type"]),
            jaccard(a["vocab"], b["vocab"]),
            jaccard(a["body"], b["body"]),
            a["args"] == b["args"],
            a["name"].rpartition(".")[0] == b["name"].rpartition(".")[0],
            a["name"] == b["name"],
        ]
    )


def fixed(v):
    # Independent structural ranking. No cross-field term matching.
    return v[0] + v[9] + 0.4 * (v[2] + v[11]) + 0.25 * (v[3] + v[12])


def joined(v):
    return fixed(v) + 0.80 * v[18] + 0.45 * v[19] + 0.2 * (v[20] + v[21] + v[23]) - 0.5 * v[25]


class Library:
    def __init__(self, root):
        self.names, self.mods, self.types = zip(*rows(root / "printable.jsonl"))
        order = {n: i for i, n in enumerate(self.names)}
        self.rules = [None] * len(order)
        with (root / "focus" / "shapes.jsonl").open(encoding="utf8") as f:
            for line in f:
                n, m, sig = json.loads(line)
                if n in order:
                    i = order[n]
                    if self.rules[i] is not None or m != self.mods[i]:
                        raise ValueError("Duplicate or stale type")
                    self.rules[i] = sig
        if None in self.rules:
            raise ValueError("Missing shapes")

        def docs():
            for ty, sig in zip(self.types, self.rules):
                body = (split(ty) or ("", ty))[1]
                yield ((set(skeleton(sig[0])), 1.0), (terms(body), 0.85))

        self.space = Space()
        mat = self.space.encode(docs())
        self.space.fit(mat)
        self.mat = self.space.vectors(mat)

    def shortlist(self, goal):
        validate(goal)
        q = self.space.query(((set(skeleton(goal["shape"])), 1.0), (terms(goal["target"]), 0.85)))
        score = (q @ self.mat).toarray()[0]
        order = top(score, WIDTH)
        return [
            slot_data(self.names[i], self.rules[i], self.types[i], goal, float(score[i]), j)
            for j, i in enumerate(order)
        ]

    def query(self, goals):
        if len(goals) != 2:
            raise ValueError("Expected two proposition goals")
        a, b = [self.shortlist(g) for g in goals]
        features = np.asarray([pair(x, y) for x in a for y in b], dtype=np.float32).reshape((-1, DIM))
        return [[x["name"], x["args"]] for x in a], [[y["name"], y["args"]] for y in b], features

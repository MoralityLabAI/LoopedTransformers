"""Words are outermost first. Every graph edge has a Lean proof in the order language."""

from collections import deque
from itertools import pairwise, product

OPS = "abBA"
RANK = dict(zip(OPS, (-2, -1, 1, 2), strict=True))


def laws():
    out = {}
    for x, y in product(OPS, repeat=2):
        if x.isupper() == y.isupper():
            out[x + y] = max((x, y), key=lambda v: abs(RANK[v]))
    for x, y, z, t in product(OPS, repeat=4):
        p, i, q, j = map(RANK.get, (x, y, z, t))
        if p * i < 0 and i * q < 0 and q * j < 0 and p * (p - q) >= 0 and p * (i - j) >= 0:
            out[x + y + z + t] = x + t
    return out


LAWS = laws()


def normalize(word):
    steps = []
    while True:
        for k in range(len(word)):
            for n in (2, 4):
                rule = word[k : k + n]
                if rule in LAWS:
                    steps.append((word[:k], rule, word[k + n :]))
                    word = word[:k] + LAWS[rule] + word[k + n :]
                    break
            else:
                continue
            break
        else:
            return word, steps


def table():
    states = [""]
    rows = {}
    for w in states:
        for x in OPS:
            v, steps = normalize(x + w)
            if v not in states:
                states.append(v)
            rows[x, w] = (v, steps)
    return states, rows


def targets():
    seen = {}
    for group, pairs in (
        ("laws", LAWS.items()),
        ("table", ((x + w, v) for (x, w), (v, _) in table()[1].items())),
    ):
        for u, v in pairs:
            if u != v:
                for p in ((u, v), (v, u)):
                    seen.setdefault(p, []).append(group)
    return seen


def moves(w, limit):
    """Map each reachable word to one concrete justification at a position."""
    r = {}
    for k in range(len(w) + 1):
        p, q = w[:k], w[k:]
        if q:
            x = q[0]
            if x.islower():
                r[p + q[1:]] = (k, "del" + x)
            if x in "aB":
                r[p + ("b" if x == "a" else "A") + q[1:]] = (k, "raise" + x)
            if q.startswith(2 * x):
                r[p + q[1:]] = (k, "squash" + x)
            if len(w) < limit:
                r[p + x + q] = (k, "dup" + x)
        if len(w) < limit:
            for x in "BA":
                r.setdefault(p + x + q, (k, "ins" + x))
    return r


def valid(u, v, path, depth=8):
    return (
        isinstance(path, list)
        and 2 <= len(path) <= depth + 1
        and all(isinstance(w, str) and len(w) <= max(len(u), len(v)) + 1 for w in path)
        and path[0] == u
        and path[-1] == v
        and len(set(path)) == len(path)
        and all(b in moves(a, max(len(u), len(v)) + 1) for a, b in pairwise(path))
    )


def bfs(u, v, budget=None):
    todo = deque([[u]])
    seen = {u}
    cost = 0
    while todo and (budget is None or cost < budget):
        cost += 1
        path = todo.popleft()
        for w in moves(path[-1], max(len(u), len(v)) + 1):
            if w == v:
                return path + [w], cost
            if w not in seen:
                seen.add(w)
                todo.append(path + [w])
    return [], cost


def teacher(n=3000):
    """Sample directed walks, replace with shortest paths and retain distinct first decisions."""
    from random import Random

    rng = Random(53)
    held = targets()
    saved = {}
    while len(saved) < n:
        u = "".join(rng.choices(OPS, k=rng.randint(1, 6)))
        walk = [u]
        for _ in range(rng.randint(2, 5)):
            opts = [w for w in moves(walk[-1], min(len(u) + 1, 7)) if w not in walk]
            if not opts:
                break
            walk.append(rng.choice(opts))
        v = walk[-1]
        if (u, v) in held or (u, v) in saved or u == v:
            continue
        path, _ = bfs(u, v, 96)
        if 3 <= len(path) <= 7 and all((w, v) not in held for w in path[:-1]):
            saved[u, v] = path
    return list(saved.values())

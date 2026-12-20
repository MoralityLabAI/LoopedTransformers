"""Derive inclusions and nonempty regions, with provenance for every claim."""

from collections import deque
from functools import lru_cache
from itertools import pairwise

from lcgrt_v3.lean_orbit.graph import OPS, table

WORDS, TRANSITIONS = table()
INDEX = {w: i for i, w in enumerate(WORDS)}


def go(x, w):
    return TRANSITIONS[x, w][0]


def order():
    """Close four pointwise laws under left multiplication and transitivity."""
    proof = {(w, w): ("refl", w) for w in WORDS}
    for w in WORDS:
        chain = [go("a", w), go("b", w), w, go("B", w), go("A", w)]
        for k, pair in enumerate(pairwise(chain)):
            proof.setdefault(pair, ("law", k, w))
    todo = deque(proof)

    def add(u, v, why):
        if (u, v) not in proof:
            proof[u, v] = why
            todo.append((u, v))

    while todo:
        u, v = todo.popleft()
        if u == v:
            continue
        for x in OPS:
            add(go(x, u), go(x, v), ("mono", x, u, v))
        for t in WORDS:
            if (t, u) in proof:
                add(t, v, ("trans", t, u, v))
            if (v, t) in proof:
                add(u, t, ("trans", u, v, t))
    return proof


ORDER = order()
UP = {w: frozenset(v for v in WORDS if (w, v) in ORDER) for w in WORDS}
DOWN = {w: frozenset(u for u in WORDS if (u, w) in ORDER) for w in WORDS}
COVERS = [(u, v) for u in WORDS for v in WORDS if u != v and v in UP[u] and len(UP[u] & DOWN[v]) == 2]
FIX = {x: frozenset(w for w in WORDS if go(x, w) == w) for x in OPS}


@lru_cache(maxsize=4096)
def basis(region):
    p, n = region
    return (
        tuple(sorted(w for w in p if len(DOWN[w] & p) == 1)),
        tuple(sorted(w for w in n if len(UP[w] & n) == 1)),
    )


def expand(pos, neg):
    return (frozenset().union(*(UP[w] for w in pos)), frozenset().union(*(DOWN[w] for w in neg)))


def children(t, workers):
    """Transport a witness into an open neighborhood in one of the two topologies."""
    p, n = t
    for x in workers:
        y = x.lower()
        a, b = expand(p & FIX[y], n & FIX[x])
        for w in WORDS:
            if go(x, w) in p and w not in p:
                yield (a | UP[w], b), (x, w)
            if go(y, w) in n and w not in n:
                yield (a, b | DOWN[w]), (y, w)


def stronger(a, b):
    return a[0] >= b[0] and a[1] >= b[1]


def conflict(a, b):
    return bool((a[0] & b[1]) or (a[1] & b[0]))


def seeds():
    return {(UP[v], DOWN[u]): (None, (u, v)) for u, v in COVERS}


def saturate(stages):
    """Run fixed synchronous waves. Keep only the strongest requirements on one point."""
    proof = seeds()
    top = set(proof)
    rounds = [len(top)]
    for workers in stages:
        if workers not in ("A", "B", "AB"):
            raise ValueError("Unknown lifting expert")
        new = set(top)
        for t in sorted(top, key=basis):
            for child, rule in children(t, workers):
                if child in proof or any(stronger(z, child) for z in new):
                    continue
                if child[0] & child[1]:
                    raise ValueError("Inconsistent requirement")
                new -= {z for z in new if stronger(child, z)}
                new.add(child)
                proof[child] = (t, rule)
        rounds.append(len(new))
        top = new
    return sorted(top, key=basis), proof, rounds


def compatible(top):
    """Vertices adjacent here require different points, so they can share a certificate."""
    return [sum(1 << j for j, b in enumerate(top) if conflict(a, b)) for a in top]


def maximum(edges, mask=None):
    """Exact maximum clique by greedy coloring upper bounds."""
    best = []

    def visit(partial, mask):
        nonlocal best
        if len(partial) > len(best):
            best = partial
        if len(partial) + mask.bit_count() <= len(best):
            return
        order = []
        todo = mask
        color = 0
        while todo:
            color += 1
            avail = todo
            while avail:
                bit = avail & -avail
                v = bit.bit_length() - 1
                order.append((v, color))
                todo ^= bit
                avail &= ~(bit | edges[v])
        for v, c in reversed(order):
            if len(partial) + c <= len(best):
                break
            visit([*partial, v], mask & edges[v])
            mask ^= 1 << v

    visit([], (1 << len(edges)) - 1 if mask is None else mask)
    return sorted(best)

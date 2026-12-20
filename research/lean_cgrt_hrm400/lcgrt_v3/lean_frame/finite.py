"""Small explicit Alexandrov models extracted from the canonical Lean witness."""

from functools import lru_cache

from lcgrt_v3.lean_order.algebra import le


def terms(t):
    return [(t.src, t.start), (t.dst, t.end)] + [p for i, u, j, v in t.facts for p in ((i, u), (j, v))]


def check_small(t, model):
    """Evaluate from the matrices only, independently of word order or saturation."""
    size = model["points"]
    if type(size) is not int or not 1 <= size <= 128:
        return False
    full = (1 << size) - 1
    ids = sorted({i for i, _ in terms(t)})
    levels = sorted({abs(k) for _, w in terms(t) for k in w})
    if ids != model["variables"] or levels != model["levels"]:
        return False
    if len(levels) != len(model["neighbors"]) or len(ids) != len(model["sets"]):
        return False
    sets = dict(zip(ids, model["sets"], strict=True))
    if any(type(s) is not int or not 0 <= s <= full for s in sets.values()):
        return False
    rows = dict(zip(levels, model["neighbors"], strict=True))
    prev = [1 << i for i in range(size)]
    for row in rows.values():
        if len(row) != size or any(type(v) is not int or not 0 <= v <= full for v in row):
            return False
        for i, v in enumerate(row):
            if prev[i] & ~v or any(v >> j & 1 and w & ~v for j, w in enumerate(row)):
                return False
        prev = row

    def evaluate(i, w):
        s = sets[i]
        for k in reversed(w):
            s = sum(1 << p for p, v in enumerate(rows[abs(k)]) if (bool(v & s) if k > 0 else not (v & ~s)))
        return s

    return bool(evaluate(t.src, t.start) & ~evaluate(t.dst, t.end) & 1) and all(
        not evaluate(x, u) & ~evaluate(y, v) for x, u, y, v in t.facts
    )


def extract(t, result, limit=32):
    """Preserve subterm bits. A missing witness is supplied by an interval endpoint."""
    if result["status"] != "refuted":
        raise ValueError("A negative certificate is required")
    if type(limit) is not int or not 1 <= limit <= 128:
        raise ValueError("Invalid model size cap")
    d = result["side"]
    basis = [(i, tuple(w)) for i, w in result["basis"]]
    signed = -1 if d else 1

    @lru_cache(maxsize=8192)
    def holds(p, i, w):
        term = p + tuple(signed * k for k in w)
        return bool(d) ^ any(j == i and le(u, term) for j, u in basis)

    sub = sorted({(i, w[l:]) for i, w in terms(t) for l in range(len(w))})
    ids = sorted({i for i, _ in terms(t)})
    levels = sorted({abs(w[0]) for _, w in sub})
    worlds = [()]

    @lru_cache(maxsize=8192)
    def obligations(p, k):
        # At level k preserve positive interiors and negative closures of
        # strength at least k. Inclusion of these masks is transitive.
        return sum(1 << a for a, (i, w) in enumerate(sub) if abs(w[0]) >= k and holds(p, i, w) == (w[0] < 0))

    def edge(p, q, k):
        return not obligations(p, k) & ~obligations(q, k)

    for p in worlds:
        for i, w in sub:
            k = w[0]
            if holds(p, i, w) != (k > 0):
                continue
            if any(edge(p, q, abs(k)) and holds(q, i, w[1:]) == (k > 0) for q in worlds):
                continue
            if len(worlds) >= limit:
                return None
            q = p + (signed * k,)
            if q in worlds or not edge(p, q, abs(k)) or holds(q, i, w[1:]) != (k > 0):
                raise ArithmeticError("Missing canonical witness")
            worlds.append(q)

    model = {
        "points": len(worlds),
        "levels": levels,
        "variables": ids,
        "sets": [sum(1 << a for a, p in enumerate(worlds) if holds(p, i, ())) for i in ids],
        "neighbors": [
            [sum(1 << a for a, q in enumerate(worlds) if edge(p, q, k)) for p in worlds] for k in levels
        ],
    }
    if not check_small(t, model):
        raise ArithmeticError("Matrix model does not refute the task")
    return model

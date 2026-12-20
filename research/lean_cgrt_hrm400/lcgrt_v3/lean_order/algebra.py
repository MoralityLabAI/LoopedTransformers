"""A linear scan for unconditional order and a checked three-point refutation."""

from functools import lru_cache

from lcgrt_v3.lean_profile.api import fmt, normal, stairs, validate


def subset_steps(a, b):
    """Find the first threshold at which a exceeds b."""
    i = j = 0
    while True:
        if a[i][1] > b[j][1]:
            return max(a[i][0], b[j][0]) - 1, b[j][1]
        if i + 1 == len(a) and j + 1 == len(b):
            return None
        if j + 1 == len(b) or (i + 1 < len(a) and a[i + 1][0] < b[j + 1][0]):
            i += 1
        elif i + 1 == len(a) or b[j + 1][0] < a[i + 1][0]:
            j += 1
        else:
            i += 1
            j += 1


@lru_cache(maxsize=65536)
def frontier(w):
    return -min((0, *w)), stairs(w), stairs(reversed(w))


def failure(p, q):
    i, l, r = frontier(p)
    h, m, t = frontier(q)
    if i < h:
        return False, i, max(l[-1][1], m[-1][1]), 2
    z = subset_steps(l, m)
    if z is not None:
        return True, *z, 0
    z = subset_steps(r, t)
    if z is not None:
        return False, *z, 1
    return None


@lru_cache(maxsize=262144)
def le(p, q):
    return failure(p, q) is None


def run(w, fork, a, b):
    s = 4
    for k in reversed(w):
        if not k:
            s ^= 7
            continue
        lo, hi = abs(k) > a, abs(k) > b
        rows = [1 + 2 * lo + 4 * hi, 2, 4] if fork else [1, 2 + 4 * hi, 4 + 2 * lo]
        s = sum(1 << i for i, row in enumerate(rows) if (bool(row & s) if k > 0 else not (row & ~s)))
    return s


def query(n, p, q):
    validate(n, p, q)
    f, u = normal(p)
    g, v = normal(q)
    if f != g:
        ex = (True, 0, 0, 1 if f else 2)
    else:
        ex = failure(v, u) if f else failure(u, v)
    if ex is None:
        return {"included": True}
    fork, a, b, bit = ex
    masks = [run(w, fork, a, b) for w in (p, q)]
    if (masks[0] & ~masks[1]) & (1 << bit) == 0:
        raise ArithmeticError("Invalid counterexample")
    return {"included": False, "fork": fork, "a": a, "b": b, "bit": bit, "masks": masks}


def lean_query(n, p, q, index=0):
    if type(index) is not int or index < 0:
        raise ValueError("Invalid name")
    info = query(n, p, q)
    u, v = fmt(p), fmt(q)
    name = f"order{index}"
    if info["included"]:
        goal = f"∀ (Y : Type) (D : Chain Y) (s : Set Y), D.act s {u} ⊆ D.act s {v}"
        proof = "fun _ D s => D.include_of_test s (by decide)"
    else:
        f = str(info["fork"]).lower()
        a, b = info["a"], info["b"]
        goal = f"¬(Tiny.space {f} {a} {b}).act Tiny.seed {u} ⊆ (Tiny.space {f} {a} {b}).act Tiny.seed {v}"
        bit = ["none", "(some false)", "(some true)"][info["bit"]]
        proof = f"by\n  intro h\n  exact (Tiny.witness {f} {a} {b} {bit} {u} {v} (by decide)) h"
    return f"theorem {name} : {goal} :=\n  {proof}\n#print axioms {name}\n"

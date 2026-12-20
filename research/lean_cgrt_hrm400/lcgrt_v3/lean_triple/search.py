"""Transport witnesses in stages. Bit-set intersections remove redundant consequences."""

from functools import lru_cache

from .order import COVERS, DOWN, FIX, GO, UP, basis, extreme


@lru_cache(maxsize=16384)
def transfer(mask, x, negative):
    pos = DOWN if negative else UP
    other = x.swapcase()
    retained = 0
    for i in extreme(mask & FIX[other], negative):
        retained |= pos[i]
    preimage = 0
    for i, v in enumerate(GO[x]):
        if (mask >> v) & 1:
            preimage |= 1 << i
    return retained, [i for i in extreme(preimage, negative) if not (mask >> i) & 1]


def children(t, actions):
    p, n = t
    for op in actions:
        a, add = transfer(p, op, False)
        b, sub = transfer(n, op.lower(), True)
        for i in add:
            yield (a | UP[i], b), (op, i)
        for i in sub:
            yield (a, b | DOWN[i]), (op.lower(), i)


def compress(regions):
    """Every discarded region is implied by some surviving region."""
    accepted = []
    for p, n in sorted(regions, key=lambda t: (-t[0].bit_count() - t[1].bit_count(), t)):
        if p & n:
            raise ValueError("Contradictory witness")
        if not any(p & a == p and n & b == n for a, b in accepted):
            accepted.append((p, n))
    return sorted(accepted, key=basis)


def roots():
    return {(UP[v], DOWN[u]): (None, (u, v)) for u, v in COVERS}


def saturate(plan):
    proof = roots()
    frontier = list(proof)
    rounds = [len(frontier)]
    for wave in plan:
        if wave not in ("A", "B", "C", "ABC", "AB", "BC", "AC"):
            raise ValueError("Unrecognized topology")
        new = set(frontier)
        for t in frontier:
            for v, op in children(t, wave):
                if v not in proof:
                    proof[v] = (t, op)
                    new.add(v)
        frontier = compress(new)
        rounds.append(len(frontier))
    return frontier, proof, rounds


def conflicts(a, b):
    return bool(a[0] & b[1] or a[1] & b[0])


def graph(top):
    return [sum(1 << i for i, b in enumerate(top) if conflicts(a, b)) for a in top]


def check(top, selection):
    if not selection or any(type(i) is not int or not 0 <= i < len(top) for i in selection):
        raise ValueError("Invalid vertex")
    for j, i in enumerate(selection):
        if any(not conflicts(top[i], top[k]) for k in selection[:j]):
            raise ValueError("Unproved separation")
    return [top[i] for i in selection]

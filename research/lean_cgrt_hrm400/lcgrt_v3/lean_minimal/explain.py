"""The short argument. A row denotes P(S) minus Q(S). An empty word means S itself."""

from lcgrt_v3.lean_orbit.graph import normalize
from lcgrt_v3.lean_orbit.sharp import EXAMPLE, verify

from .regions import DOWN, FIX, ORDER, UP, WORDS, saturate

ROWS = [
    ("a", None, None),
    ("aBa", "", "a"),
    ("aBb", "Aa", "A"),
    ("aB", "AaBb", "A"),
    ("aAaB", "B", "a"),
    ("aAbB", "AaB", "A"),
    ("bBaAbB", "aAbB", ""),
    ("aA", "AbB", "a"),
    ("BaA", "bBaA", ""),
    ("BbAaA", "BaA", ""),
    ("AaA", "BbAaA", ""),
    ("bA", "AaA", "A"),
    ("", "AbA", "A"),
    (None, "A", None),
]
DOUBLE = {3, 4, 6, 8}


def witness_graph():
    """Check the concrete example directly from the three operations, without word reduction."""
    fine, coarse, start = EXAMPLE
    seen = {start}
    todo = [start]
    full = (1 << len(fine)) - 1
    for x in todo:
        targets = [sum(1 << i for i, r in enumerate(rows) if r & x) for rows in (fine, coarse)]
        for y in (*targets, full ^ x):
            if y not in seen:
                seen.add(y)
                todo.append(y)
    if seen != set(verify(EXAMPLE)) or len(seen) != 126:
        raise ValueError("Example does not attain the bound")
    return sorted(seen)


def short_proof():
    """Verify the 91 triangular inclusions against the generated order derivations."""
    values = dict(zip(WORDS, verify(EXAMPLE)))
    prior = []
    proof = []
    used = set()
    for i, (p, q, t) in enumerate(ROWS, 1):
        if any((w, q) not in ORDER for w in prior):
            raise ValueError("Overlapping rows")
        if t is None:
            if (p, q) not in (("a", None), (None, "A")):
                raise ValueError("Unsupported extreme")
            tp = tq = None
        else:
            tp, tq = (normalize(t + w)[0] for w in (p, q))
            if (tq, tp) not in ORDER or tp == tq:
                raise ValueError("Missing contradiction")
        count = 1 + int(i in DOUBLE)
        if count == 2 and not (p in FIX["a"] and q in FIX["A"] and p in DOWN["A"] and q in UP["a"]):
            raise ValueError("Unsound split")
        mask = values.get(p, (1 << 18) - 1) & ~values.get(q, 0)
        at = {j for j in range(18) if mask >> j & 1}
        if len(at) != count or used & at or (count == 2 and len({(EXAMPLE[2] >> j) & 1 for j in at}) != 2):
            raise ValueError("Witness inconsistency")
        used |= at
        proof.append({"p": p, "q": q, "t": t, "tp": tp, "tq": tq, "minimum": count, "example": sorted(at)})
        prior.append(p)
    if len(used) != 18:
        raise ValueError("Insufficient witnesses")
    return proof


def relate(ids):
    """Match the 18 machine-selected regions to the 14-row argument and two-way splits."""
    top, _, _ = saturate("AA")
    if len(ids) != 18 or len(set(ids)) != 18:
        raise ValueError("Need distinct points")
    results = []
    unused = set(ids)
    for row in short_proof():
        p, q = row["p"], row["q"]
        matches = [k for k in ids if (p is None or p in top[k][0]) and (q is None or q in top[k][1])]
        if len(matches) != row["minimum"] or not set(matches) <= unused:
            raise ValueError("Different geometric decomposition")
        if len(matches) == 2 and not all(any("" in top[k][side] for k in matches) for side in (0, 1)):
            raise ValueError("Missing color")
        results.append({**row, "region_indices": matches})
        unused -= set(matches)
    return results

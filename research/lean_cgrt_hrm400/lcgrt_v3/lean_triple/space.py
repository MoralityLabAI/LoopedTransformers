"""Synthesize an example by separating critical pairs and sharing two constant points."""

from itertools import product

from .order import ALL, DOWN, INDEX, UP, WORDS, N, bits


def critical_pairs():
    critical = []
    for u in range(N):
        candidates = ALL ^ UP[u]
        for w in bits(DOWN[u] ^ (1 << u)):
            candidates &= UP[w]
        for v in bits(candidates):
            if (UP[v] ^ (1 << v)) & ~UP[u] == 0:
                critical.append((u, v))
    return critical


def transitive(t):
    return all(not t[j] & ~x for x in t for j in bits(x))


def frames(n):
    orders = [
        t for t in product(*[[m for m in range(1, 1 << n) if m >> i & 1] for i in range(n)]) if transitive(t)
    ]
    for a in orders:
        for b in orders:
            if any(x & ~y for x, y in zip(b, a)):
                continue
            for c in orders:
                if any(x & ~y for x, y in zip(c, b)):
                    continue
                for s in range(1, (1 << n) - 1):
                    yield a, b, c, s


def evaluate(case):
    a, b, c, s = case
    R = {"A": a, "B": b, "C": c}
    mask = (1 << len(a)) - 1
    m = [s]
    for w in WORDS[1:]:
        off = mask if w[0].islower() else 0
        z = m[INDEX[w[1:]]] ^ off
        m.append(off ^ sum(1 << i for i, r in enumerate(R[w[0].upper()]) if r & z))
    return m


def synthesize():
    needed = critical_pairs()
    found = {}
    for n in (2, 3):
        for case in frames(n):
            m = evaluate(case)
            const0 = const1 = (1 << n) - 1
            for val in m:
                const0 &= ~val
                const1 &= val
            # Constant points must be terminal in the coarsest relation.
            if any(case[0][i] != 1 << i for i in bits(const0 | const1)):
                continue
            for key in needed:
                u, v = key
                if key not in found and m[u] & ~m[v]:
                    found[key] = case, const0, const1
            if len(found) == len(needed):
                break
    rows = [[1, 2] for _ in range(3)]
    start = 2
    for pair in needed:
        case, c0, c1 = found[pair]
        mp = []
        for i in range(len(case[0])):
            if c0 >> i & 1:
                mp.append(0)
            elif c1 >> i & 1:
                mp.append(1)
            else:
                j = len(rows[0])
                mp.append(j)
                start |= ((case[-1] >> i) & 1) << j
                for row in rows:
                    row.append(0)
        for i, j in enumerate(mp):
            if j >= 2:
                for dest, src in zip(rows, case[:3], strict=True):
                    dest[j] = sum(1 << mp[k] for k in bits(src[i]))
    return (*rows, start)


def validate(case):
    n = len(case[0])
    mask = (1 << n) - 1
    if (
        len(case) != 4
        or not 0 <= case[-1] <= mask
        or any(
            len(r) != n
            or any(not 0 < m <= mask or not m >> i & 1 for i, m in enumerate(r))
            or not transitive(r)
            for r in case[:3]
        )
        or any(b & ~a or c & ~b for a, b, c in zip(*case[:3], strict=True))
    ):
        raise ValueError("Invalid nested frame")
    vals = evaluate(case)
    signed = vals + [mask ^ v for v in vals]
    if len(set(signed)) != 2 * N:
        raise ValueError("Example fails to separate all words")
    todo = [case[-1]]
    seen = set(todo)
    for s in todo:
        for v in [s ^ mask] + [sum(1 << i for i, r in enumerate(rows) if r & s) for rows in case[:3]]:
            if v not in seen:
                todo.append(v)
                seen.add(v)
    if seen != set(signed):
        raise ValueError("Word and direct traversals disagree")
    return signed


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    example = synthesize()
    print(len(example[0]), len(validate(example)), example, flush=True)
    (Path(sys.argv[1]) / "example.json").write_bytes(json.dumps(example).encode())

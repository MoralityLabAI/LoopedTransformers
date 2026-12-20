"""Search disjoint finite spaces for a set distinguishing all the normal forms."""

from random import Random

from .graph import table

WORDS = table()[0]


def transitive(rows):
    rows = rows.copy()
    for j, m in enumerate(rows):
        for i, r in enumerate(rows):
            if (r >> j) & 1:
                rows[i] |= m
    return rows


def sample(rng, n):
    fine = [1 << i for i in range(n)]
    for _ in range(rng.randrange(2, 2 * n)):
        fine[rng.randrange(n)] |= 1 << rng.randrange(n)
    coarse = fine.copy()
    for _ in range(rng.randrange(1, n + 1)):
        coarse[rng.randrange(n)] |= 1 << rng.randrange(n)
    return transitive(fine), transitive(coarse), rng.randrange(1, (1 << n) - 1)


def evaluate(fine, coarse, x):
    mask = (1 << len(fine)) - 1
    seen = {"": x}
    for w in WORDS[1:]:
        rows = coarse if w[0] in "aA" else fine
        inv = mask if w[0].islower() else 0
        y = seen[w[1:]] ^ inv
        seen[w] = inv ^ sum(1 << i for i, r in enumerate(rows) if r & y)
    return list(seen.values()) + [mask ^ v for v in seen.values()]


def drop(case, i):
    def cut(row):
        return (row & ((1 << i) - 1)) | ((row >> (i + 1)) << i)

    def remove(rows):
        return [cut(m) for j, m in enumerate(rows) if j != i]

    return remove(case[0]), remove(case[1]), cut(case[2])


def disjoint(cases):
    a, b, x = [], [], 0
    for fine, coarse, start in cases:
        shift = len(a)
        x |= start << shift
        a.extend(m << shift for m in fine)
        b.extend(m << shift for m in coarse)
    return a, b, x


def search(rounds):
    rng = Random(53)
    best = None
    for _ in range(rounds):
        selected = []
        for _ in range(300):
            dp = disjoint(selected)
            base = len(set(evaluate(*dp)))
            nxt = sample(rng, rng.randint(3, 7))
            if len(set(evaluate(*disjoint([*selected, nxt])))) > base:
                selected.append(nxt)
            if len(set(evaluate(*disjoint(selected)))) == 126:
                break
        case = disjoint(selected)
        if len(set(evaluate(*case))) != 126:
            continue
        while True:
            ids = list(range(len(case[0])))
            rng.shuffle(ids)
            for i in ids:
                candidate = drop(case, i)
                if len(set(evaluate(*candidate))) == 126:
                    case = candidate
                    break
            else:
                break
        if not best or len(case[0]) < len(best[0]):
            best = case
            print(len(best[0]), best, flush=True)
    return best


def merge(case, i, j):
    a, b, x = case

    def join(r):
        t = r.copy()
        t[i] |= 1 << j
        t[j] |= 1 << i
        return transitive(t)

    return drop((join(a), join(b), x), j)


def shrink(case, rng):
    while True:
        n = len(case[0])
        ids = [(i, j) for i in range(n) for j in range(n) if i != j]
        rng.shuffle(ids)
        for i, j in ids:
            m = merge(case, i, j)
            if len(set(evaluate(*m))) == 126:
                case = m
                break
        else:
            return case


if __name__ == "__main__":
    base = search(80)
    rng = Random(13)
    best = base
    for _ in range(32):
        t = shrink(base, rng)
        if len(t[0]) < len(best[0]):
            best = t
            print(len(t[0]), t)

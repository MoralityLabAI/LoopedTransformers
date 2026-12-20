"""Signed words, an explicit monotone proof graph and bit sets of all inclusions."""

from collections import deque
from functools import lru_cache
from itertools import pairwise, product

OPS = "abcCBA"
RANK = dict(zip(OPS, (-3, -2, -1, 1, 2, 3), strict=True))


def laws():
    rules = {}
    for x, y in product(OPS, repeat=2):
        if x.isupper() == y.isupper():
            rules[x + y] = max((x, y), key=lambda c: abs(RANK[c]))
    for x, y, z, t in product(OPS, repeat=4):
        p, i, q, j = map(RANK.get, (x, y, z, t))
        if p * i < 0 and i * q < 0 and q * j < 0 and p * (p - q) >= 0 and p * (i - j) >= 0:
            rules[x + y + z + t] = x + t
    return rules


RULES = laws()


def reduce(word):
    steps = []
    while True:
        for k in range(len(word)):
            for n in (2, 4):
                rule = word[k : k + n]
                if rule in RULES:
                    steps.append((word[:k], rule, word[k + n :]))
                    word = word[:k] + RULES[rule] + word[k + n :]
                    break
            else:
                continue
            break
        else:
            return word, steps


def table():
    words = [""]
    index = {"": 0}
    go = {op: [] for op in OPS}
    for w in words:
        for x in OPS:
            v, _ = reduce(x + w)
            if v not in index:
                index[v] = len(words)
                words.append(v)
            go[x].append(index[v])
    return words, index, go


WORDS, INDEX, GO = table()
N = len(WORDS)
ALL = (1 << N) - 1


def bits(mask):
    while mask:
        x = mask & -mask
        yield x.bit_length() - 1
        mask ^= x


def graph():
    edges = [{} for _ in WORDS]
    queue = deque()

    def add(i, j, step):
        if i != j and j not in edges[i]:
            edges[i][j] = step
            queue.append((i, j))

    for w in range(N):
        chain = [GO[x][w] if x != "I" else w for x in "abcICBA"]
        for k, (i, j) in enumerate(pairwise(chain)):
            add(i, j, (k, w))
    while queue:
        i, j = queue.popleft()
        for x in OPS:
            add(GO[x][i], GO[x][j], (x, i, j))

    @lru_cache(None)
    def reach(i):
        mask = 1 << i
        for j in edges[i]:
            mask |= reach(j)
        return mask

    up = [reach(i) for i in range(N)]
    down = [0] * N
    for i, m in enumerate(up):
        for j in bits(m):
            down[j] |= 1 << i
    covers = [(i, j) for i, ns in enumerate(edges) for j in ns if (up[i] & down[j]).bit_count() == 2]
    return edges, up, down, covers


EDGES, UP, DOWN, COVERS = graph()
FIX = {x: sum(1 << i for i, j in enumerate(GO[x]) if i == j) for x in OPS}


@lru_cache(maxsize=32768)
def extreme(mask, negative):
    order = UP if negative else DOWN
    return tuple(i for i in bits(mask) if (order[i] & mask) == 1 << i)


def basis(region):
    return extreme(region[0], False), extreme(region[1], True)


def describe(t):
    return [[WORDS[i] for i in side] for side in basis(t)]


def entails(i, j):
    return bool((UP[i] >> j) & 1)

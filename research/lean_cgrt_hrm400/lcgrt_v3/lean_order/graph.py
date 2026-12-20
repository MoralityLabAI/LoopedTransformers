"""Lift local inequalities through operator prefixes, and join the two search directions."""

import random
from typing import NamedTuple

from .algebra import frontier, le


class Task(NamedTuple):
    n: int
    src: int
    start: tuple
    dst: int
    end: tuple
    facts: tuple

    @classmethod
    def read(cls, row):
        n, a, p, b, q, facts = row

        def check_word(w):
            if len(w) > 24 or any(type(x) is not int or not 1 <= abs(x) <= n for x in w):
                raise ValueError("Invalid word")
            return tuple(w)

        if type(n) is not int or not 1 <= n <= 999999 or len(facts) > 96:
            raise ValueError("Invalid size")
        if any(
            type(i) is not int or not 0 <= i <= 63
            for i in [a, b, *(i for x, _, y, _ in facts for i in (x, y))]
        ):
            raise ValueError("Invalid variable")
        return cls(
            n,
            a,
            check_word(p),
            b,
            check_word(q),
            tuple((x, check_word(u), y, check_word(v)) for x, u, y, v in facts),
        )

    def dual(self):
        return Task(
            self.n,
            self.dst,
            neg(self.end),
            self.src,
            neg(self.start),
            tuple((y, neg(v), x, neg(u)) for x, u, y, v in self.facts),
        )


def neg(w):
    return tuple(-a for a in w)


class Node(NamedTuple):
    x: int
    word: tuple
    path: tuple


def source(t):
    return Node(t.src, t.start, ())


def fits(a, b):
    return a.x == b.x and le(a.word, neg(b.word))


def join(a, b):
    if not fits(a, b):
        raise ValueError("Unconnected frontiers")
    return a.path + tuple((j, neg(c)) for j, c in reversed(b.path))


def branches(t, node):
    for j, (x, u, y, v) in enumerate(t.facts):
        if x != node.x:
            continue
        for k in range(len(node.word) + 1):
            c = node.word[:k]
            if le(node.word, c + u):
                yield Node(y, c + v, node.path + ((j, c),))


def replay(t, path):
    w = t.start
    x = t.src
    for j, c in path:
        if (
            type(j) is not int
            or not 0 <= j < len(t.facts)
            or any(type(k) is not int or not 1 <= abs(k) <= t.n for k in c)
        ):
            raise ValueError("Invalid lift")
        a, u, y, v = t.facts[j]
        if a != x or not le(w, c + u):
            raise ValueError("Unjustified step")
        x, w = y, c + v
    if x != t.dst or not le(w, t.end):
        raise ValueError("Goal left open")
    return True


def covers(a, b):
    return a.x == b.x and le(a.word, b.word)


def minimal(nodes, seen=()):
    """Keep an antichain per variable and record a dominating witness for each deletion."""
    keep = []
    for i, x in enumerate(nodes):
        if any(covers(y, x) for y in seen) or any(covers(nodes[j], x) for j in keep):
            continue
        keep = [j for j in keep if not covers(x, nodes[j])]
        keep.append(i)
    return keep


def oracle(t, limit=80):
    """Breadth first reference, finite on the generated acyclic graphs."""
    seen = [source(t)]
    end = source(t.dual())
    for node in seen:
        if fits(node, end):
            return join(node, end)
        if len(node.path) >= limit:
            continue
        raw = list(branches(t, node))
        seen.extend(raw[i] for i in minimal(raw, seen))
    return None


def sample(n, depth, width, rng):
    def word():
        initial = rng.choice([-1, 1])
        return tuple(initial * ((-1) ** i) * rng.randint(1, n) for i in range(rng.randint(2, 5)))

    facts = [(i, word(), i + 1, word()) for i in range(depth) for _ in range(width)]
    rng.shuffle(facts)
    return Task(n, 0, word(), depth, word(), tuple(facts))


def corpus(seed, n, depth, width, count):
    """Keep the first solvable instances. No policy scores enter sampling."""
    rng = random.Random(seed)
    for _ in range(count):
        for _ in range(1000):
            t = sample(n, depth, width, rng)
            if oracle(t) is not None:
                yield t
                break
        else:
            raise RuntimeError("Too few provable tasks")


def weakness(w, n):
    low, l, r = frontier(w)

    def area(curve):
        return sum(
            v * ((curve[i + 1][0] if i + 1 < len(curve) else n + 2) - start)
            for i, (start, v) in enumerate(curve)
        )

    return (area(l) + area(r)) / (2 * n * (n + 1)) - low / n

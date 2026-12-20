"""Samples with paired early-stop, convergence and divergence opportunities."""

import random

from lcgrt_v3.lean_order.graph import Task


def problem(seed, n, depth, cyclic):
    rng = random.Random(seed)

    def word():
        s = rng.choice((-1, 1))
        return tuple(s * (-1) ** i * rng.randint(1, n) for i in range(rng.randint(1, 4)))

    width = rng.randint(2, 5)
    facts = []
    for a in range(depth):
        for _ in range(width):
            facts.append((a, word(), a + 1, word()))
    if cyclic:
        for _ in range(depth):
            a = rng.randrange(1, depth + 1)
            facts.append((a, word(), rng.randrange(a), word()))
    rng.shuffle(facts)
    t = Task(n, 0, word(), depth, word(), tuple(facts))
    return t.dual() if rng.randrange(2) else t


def dataset(train):
    start, count, levels = (24300, 128, 2) if train else (78100, 64, 4)
    for j in range(count * 2):
        n = levels + j // count
        yield start + j, problem(start + j, n, n + 1, bool(j % 2))

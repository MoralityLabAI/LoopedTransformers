"""Independent traversal from the definition of the minimum finite model."""

from collections import deque
from math import comb

from .api import minimum


def orbit_limit(n):
    """The published full orbit count for n comparable topologies."""
    return 2 * sum(comb(i + j, i) ** 2 for i in range(n + 1) for j in range(n + 1))


def frame(n):
    count = minimum(n)
    points = 2
    start = 2
    edges = []
    for i in range(1, n + 1):
        start |= 1 << points
        edges.append([points, 0, i])
        points += 1
    for i in range(1, n + 2):
        for j in range(1, n + 1):
            edges.append([points, 1, j])
            if i <= n:
                edges.append([points, 0, i])
            points += 1
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            start |= 1 << points
            edges.extend([[points, points + 1, i], [points + 1, points, j]])
            points += 2
    if count != points:
        raise ArithmeticError("Point mismatch")
    return {"size": count, "start": start, "edges": edges}


def traverse(n):
    if type(n) is not int or not 1 <= n <= 5:
        raise ValueError("Exhaustive traversal is reserved for n=1..5")
    model = frame(n)
    size = model["size"]
    start = model["start"]
    full = (1 << size) - 1
    levels = []
    prev = [1 << i for i in range(size)]
    for k in range(1, n + 1):
        row = [1 << i for i in range(size)]
        for i, j, r in model["edges"]:
            if k >= r:
                row[i] |= 1 << j
        for i, z in enumerate(row):
            if prev[i] & ~z or any(t & ~z for j, t in enumerate(row) if z & (1 << j)):
                raise ValueError("Bad nested preorder")
        levels.append(row)
        prev = row
    seen = {start}
    queue = deque([start])

    def visit(val):
        if val not in seen:
            seen.add(val)
            queue.append(val)

    while queue:
        s = queue.popleft()
        visit(full ^ s)
        for row in levels:
            visit(sum(1 << i for i, r in enumerate(row) if r & s))
    count = len(seen)
    if count != orbit_limit(n):
        raise ArithmeticError("Closure/complement orbit differs from expected cardinality")
    return {"n": n, "points": size, "start": start, "images": count}


if __name__ == "__main__":
    import json

    for n in range(1, 6):
        print(json.dumps(traverse(n)), flush=True)

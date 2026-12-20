"""Classical premise filter before transmission. Verify labels and restore local fact IDs."""

from typing import NamedTuple

from lcgrt_v3.lean_order.graph import Task, replay


class Context(NamedTuple):
    task: Task
    ids: tuple
    left: list
    right: list


def distances(t, size, cap):
    d = [cap] * size
    d[t.src] = 0
    todo = [t.src]
    for u in todo:
        for x, _, y, _ in t.facts:
            if x == u and d[y] > d[x] + 1:
                d[y] = d[x] + 1
                todo.append(y)
    return d


def curate(t, budget):
    if type(budget) is not int or budget < 0:
        raise ValueError("Expected nonnegative budget")
    size = 1 + max([t.src, t.dst, *(i for x, _, y, _ in t.facts for i in (x, y))])
    l = distances(t, size, budget + 1)
    r = distances(t.dual(), size, budget + 1)
    ids = []
    for j, (x, _, y, _) in enumerate(t.facts):
        if l[y] > l[x] + 1 or r[x] > r[y] + 1:
            raise ValueError("Invalid distance labels")
        if l[x] + 1 + r[y] <= budget:
            ids.append(j)
    return Context(t._replace(facts=tuple(t.facts[j] for j in ids)), tuple(ids), l, r)


def restore(t, ctx, path):
    replay(ctx.task, path)
    mapped = tuple((ctx.ids[j], tuple(w)) for j, w in path)
    replay(t, mapped)
    return mapped


def check(t, ctx, budget, i):
    edges = "[" + ",".join(f"({x},{y})" for x, _, y, _ in t.facts) + "]"
    mask = "[" + ",".join(str(j in ctx.ids).lower() for j in range(len(t.facts))) + "]"
    return f"theorem filter{i} : test {edges} {ctx.left} {ctx.right} {t.src} {t.dst} {budget} {mask} = true := by decide\n#print axioms filter{i}\n"

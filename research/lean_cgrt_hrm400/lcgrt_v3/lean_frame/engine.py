"""A decision at either a compatible meeting or the first exhausted frontier."""

from lcgrt_v3.lean_order.decide import term
from lcgrt_v3.lean_order.emit import HEAD, theorem
from lcgrt_v3.lean_order.fit import signature
from lcgrt_v3.lean_order.graph import (
    Node,
    Task,
    branches,
    covers,
    fits,
    join,
    replay,
    source,
    weakness,
)
from lcgrt_v3.lean_order.search import Search

IMPORT = HEAD.replace("import LeanOrder", "import Reply")


def features(t, seen, todo, steps):
    """Local numeric metadata. No oracle results, generated IDs or speculative expansions."""
    node = todo[-1]
    outs = [(weakness(u, t.n), weakness(v, t.n)) for x, u, _, v in t.facts if x == node.x]
    bottleneck = max([a for a, _ in outs], default=0)
    gap = sum(max(weakness(node.word, t.n) - a, 0) for a, _ in outs) / max(len(outs), 1)
    totals = [sum(row[k] for row in outs) / max(1, len(outs)) for k in (0, 1)]
    return (
        signature(node.word, t.n)
        + signature(t.end, t.n)
        + signature(t.start, t.n)
        + [
            len(todo) / 5,
            len(seen) / 10,
            steps / 5,
            len(node.path) / 5,
            len(node.word) / 6,
            len(outs) / 5,
            bottleneck,
            gap,
            *totals,
            sum(weakness(e.word, t.n) for e in todo) / len(todo),
        ]
    )


def invariant(t, basis):
    nodes = [Node(i, tuple(w), ()) for i, w in basis]
    if not any(covers(z, source(t)) for z in nodes):
        return False
    goal = source(t.dual())
    for z in nodes:
        if fits(z, goal) or any(not any(covers(y, b) for y in nodes) for b in branches(t, z)):
            return False
    return True


def negative(t, d, seen):
    basis = tuple((node.x, node.word) for node in seen)
    if not invariant(t.dual() if d else t, basis):
        raise ArithmeticError("Open frontier")
    return {"status": "refuted", "side": d, "basis": basis}


def script(t, result, i):
    if type(i) is not int or i < 0:
        raise ValueError("Invalid index")
    t = Task.read(t)
    if result["status"] == "proved":
        return theorem(t, [(j, tuple(c)) for j, c in result["path"]], i)
    if result["status"] != "refuted":
        raise ValueError("No proof for unknown result")
    d = result["side"]
    basis = result["basis"]
    if any(
        type(i) is not int or i < 0 or any(type(k) is not int or not 1 <= abs(k) <= t.n for k in w)
        for i, w in basis
    ):
        raise ValueError("Malformed negative certificate")
    if type(d) is not int or d not in (0, 1) or not invariant(t.dual() if d else t, basis):
        raise ValueError("Invalid closure")
    facts = "[" + ",".join(f"({term(x, u)},{term(y, v)})" for x, u, y, v in t.facts) + "]"
    s = "[" + ",".join(term(j, w) for j, w in basis) + "]"
    a = term(t.src, t.start)
    b = term(t.dst, t.end)
    op, label = ("reverse", "opposite") if d else ("direct", "sets")
    return (
        f"theorem counter{i} : Frame.Witness (Frame.space {t.n}) (Frame.{label} {t.n} {s})\n"
        f"    (Block.facts {facts}) {a} {b} :=\n"
        f"  Frame.{op} _ _ _ _ _ (by decide)\n#print axioms counter{i}\n"
    )


def directions(s):
    count = [sum(z["dir"] == d for z in s.log) for d in range(2)]
    return [features(s.tasks[d], s.seen[d], s.todo[d], count[d]) for d in range(2)]


def run(t, workers, mode, budget, controller=None, prune=True, rank="single"):
    if type(budget) is not int or not 0 <= budget <= 256:
        raise ValueError("Budget out of range")
    t = Task.read(t)
    s = Search(t, workers, rank, prune)
    while s.path is None and all(s.todo) and len(s.log) < budget:
        if mode == "forward":
            d = 0
        elif mode == "backward":
            d = 1
        elif mode == "alternate":
            d = len(s.log) % 2
        elif mode == "narrow":
            d = int(len(s.todo[1]) < len(s.todo[0])) if len(s.todo[1]) != len(s.todo[0]) else len(s.log) % 2
        elif mode == "area":
            f, b = directions(s)
            d = int((b[15], b[21] - b[4], b[17]) < (f[15], f[21] - f[4], f[17]))
        elif mode in ("linear", "single", "double"):
            d = controller.choose(mode, directions(s))
        else:
            raise ValueError("Unknown policy")
        if len(s.todo[d][-1].word) > 128:
            break
        s.expand(d)
    info = {
        "expanded": len(s.log),
        "dirs": "".join(str(z["dir"]) for z in s.log),
        "candidates": sum(z["raw"] for z in s.log),
        "retained": sum(len(z["kept"]) for z in s.log),
    }
    if s.path is not None:
        replay(t, s.path)
        return {**info, "status": "proved", "path": s.path}
    for d in (0, 1):
        if not s.todo[d]:
            return {**info, **negative(t, d, s.seen[d])}
    return {**info, "status": "unknown"}


def tape(t, models, d, cap):
    s = Search(t, models, "single")
    result = []
    for k in range(cap + 1):
        seen = list(s.seen[d])
        todo = s.todo[d]
        done = s.path is not None or not todo
        result.append((seen, not todo, None if done else features(s.tasks[d], seen, todo, k)))
        if done or k == cap:
            break
        s.expand(d)
    return result


def teach(t, models, cap):
    """The two DFS streams evolve independently up to the first decision."""
    forward, backward = [tape(t, models, d, cap) for d in (0, 1)]
    cost = {}
    choices = []
    certificate = None
    for k in range(cap, -1, -1):
        for i in range(k + 1):
            j = k - i
            if i >= len(forward) or j >= len(backward):
                continue
            x, empty, f = forward[i]
            y, dead, b = backward[j]
            pair = next(((p, q) for p in x for q in y if fits(p, q)), None)
            if pair or empty or dead:
                cost[i, j] = 0
                continue
            u, v = cost.get((i + 1, j), 999), cost.get((i, j + 1), 999)
            if min(u, v) < 999:
                cost[i, j] = 1 + min(u, v)
                if u != v:
                    choices.append(([f, b], int(v < u)))
    if (0, 0) not in cost:
        return None, choices, None
    i = j = 0
    while cost[i, j]:
        if cost.get((i + 1, j), 999) <= cost.get((i, j + 1), 999):
            i += 1
        else:
            j += 1
    x, empty, _ = forward[i]
    y, dead, _ = backward[j]
    pair = next(((p, q) for p in x for q in y if fits(p, q)), None)
    if pair:
        path = join(*pair)
        replay(t, path)
        certificate = {"status": "proved", "path": path}
    else:
        certificate = negative(t, int(dead), y if dead else x)
    return certificate, choices, (i, j)

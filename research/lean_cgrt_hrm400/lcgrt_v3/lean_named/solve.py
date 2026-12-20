"""Saturate inclusions on input suffixes, with an explanation for each pair."""

from collections import defaultdict, deque
from dataclasses import dataclass

from lcgrt_v3.lean_order.graph import Task


def endpoints(t):
    return [(t.src, t.start, t.dst, t.end), *t.facts]


def vocabulary(t):
    # Short suffixes first within each word. Deterministic IDs, including bare variables.
    return dict.fromkeys(
        (var, w[k:])
        for x, u, y, v in endpoints(t)
        for var, w in ((x, u), (y, v))
        for k in range(len(w), -1, -1)
    )


def positions(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


@dataclass
class Closure:
    task: Task
    terms: list
    goal: tuple
    why: dict
    pred: list
    popped: int

    @property
    def proved(self):
        return self.goal in self.why

    def trace(self):
        if not self.proved:
            raise ValueError("No positive trace")
        keep = set()
        todo = [self.goal]
        while todo:
            edge = todo.pop()
            if edge not in keep:
                keep.add(edge)
                todo.extend(self.why[edge][2:])
        # A rule only cites earlier discoveries. Preserve this topological order.
        return {pair: step for pair, step in self.why.items() if pair in keep}

    def support(self):
        return sorted({idx for rule, idx, *_ in self.trace().values() if rule == "fact"})

    def model(self):
        if self.proved:
            raise ValueError("No separating model")
        variables = [0] * (max(i for i, _ in self.terms) + 1)
        cs, os = {}, {}
        for (x, w), mask in zip(self.terms, self.pred, strict=True):
            if not w:
                variables[x] = mask
            else:
                g = cs if w[0] > 0 else os
                # Only the highest threshold with the same extension is needed.
                g[mask] = max(g.get(mask, 0), abs(w[0]))
        model = (
            (1 << len(self.terms)) - 1,
            [(k, v) for v, k in cs.items()],
            [(k, v) for v, k in os.items()],
            variables,
        )
        if not separates(self.task, model):
            raise ArithmeticError("Invalid saturation certificate")
        return model


def separates(t, model):
    cap, cs, os, variables = model

    def value(x, w):
        a = variables[x]
        for k in reversed(w):
            if k > 0:
                r = cap
                for j, b in cs:
                    if j >= k and a & b == a:
                        r &= b
                a |= r
            else:
                r = 0
                for j, b in os:
                    if j >= -k and a & b == b:
                        r |= b
                a = r
        return a

    return all(bool(value(x, u) & ~value(y, v)) == (j == 0) for j, (x, u, y, v) in enumerate(endpoints(t)))


def solve(task):
    t = Task.read(task)
    terms = list(vocabulary(t))
    ids = {term: j for j, term in enumerate(terms)}
    m = len(terms)
    succ = [0] * m
    pred = [0] * m
    agenda = deque()
    why = {}
    goal = (ids[t.src, t.start], ids[t.dst, t.end])

    def add(x, y, rule, idx=None, *deps):
        if (x, y) not in why:
            why[x, y] = (rule, idx, *deps)
            pred[y] |= 1 << x
            succ[x] |= 1 << y
            agenda.append((x, y))

    above, below = defaultdict(list), defaultdict(list)
    for j, (a, w) in enumerate(terms):
        add(j, j, "refl")
        if w:
            i = ids[a, w[1:]]
            if w[0] > 0:
                above[i].append((w[0], j))
                add(i, j, "grow")
            else:
                below[i].append((-w[0], j))
                add(j, i, "drop")
    for j, (x, u, y, v) in enumerate(t.facts):
        add(ids[x, u], ids[y, v], "fact", j)

    steps = 0
    while agenda and goal not in why:
        x, y = agenda.popleft()
        steps += 1
        # Reflexivity is essential here. Lifting C_j y ≤ C_j y proves
        # C_i C_j y ≤ C_j y when i ≤ j, and dually for interiors.
        wx, wy = terms[x][1], terms[y][1]
        if wy and wy[0] > 0:
            for k, z in above[x]:
                if k <= wy[0]:
                    add(z, y, "left", None, (x, y))
        if wx and wx[0] < 0:
            for k, z in below[y]:
                if k <= -wx[0]:
                    add(x, z, "right", None, (x, y))
        for z in positions(pred[x] & ~pred[y]):
            add(z, y, "trans", None, (z, x), (x, y))
        for z in positions(succ[y] & ~succ[x]):
            add(x, z, "trans", None, (x, y), (y, z))
    return Closure(t, terms, goal, why, pred, steps)


def restrict(t, indices):
    t = Task.read(t)
    if any(type(i) is not int or not 0 <= i < len(t.facts) for i in indices) or len(set(indices)) != len(
        indices
    ):
        raise ValueError("Invalid retrieval indices")
    return t._replace(facts=tuple(t.facts[i] for i in indices))


def curate(task, proposal=None):
    """Check an optional retrieved context, retry the full task on a miss and prune.

    Return original indices, a proof for just those indices and a countermodel
    per deletion from the final core. A refutation always uses every premise.
    """
    t = Task.read(task)
    ids = list(range(len(t.facts)))
    if proposal is not None:
        chosen = sorted(proposal)
        r = solve(restrict(t, chosen))
        if r.proved:
            ids = chosen
        elif chosen != ids:
            r = solve(t)
    else:
        r = solve(t)
    if not r.proved:
        return ids, r, []
    ids = [ids[i] for i in r.support()]
    # A failed deletion stays failed after other deletions, by monotonicity.
    for j in reversed(ids.copy()):
        trial = [i for i in ids if i != j]
        if solve(restrict(t, trial)).proved:
            ids = trial
    proof = solve(restrict(t, ids))
    cuts = [solve(restrict(t, [i for i in ids if i != j])) for j in ids]
    if not proof.proved or any(c.proved for c in cuts):
        raise ArithmeticError("Core validation failed")
    return ids, proof, cuts

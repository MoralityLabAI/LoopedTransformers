"""Structural candidate generation for applying and rewriting imported lemmas."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import log

from .host import rows

ACTIONS = ("apply", "simp", "back")
REL = {"Eq", "Iff"}
COMMON = {
    "Eq",
    "Iff",
    "LE.le",
    "LT.lt",
    "Membership.mem",
    "Set",
    "Not",
    "And",
    "Or",
    "Exists",
    "SetLike.coe",
    "Function.comp",
    "Set.instMembership",
}
DIM = 30


def tree(x):
    if type(x) is str:
        return ("?" if x.startswith("?") else x,)
    if type(x) is not list or not x or type(x[0]) is not str:
        raise ValueError("Malformed tree")
    return (tree(x[0])[0], *(tree(y) for y in x[1:]))


def walk(t):
    yield t
    for c in t[1:]:
        yield from walk(c)


def literal(h):
    return h not in ("?", "*", "_", "λ", "∀")


def constants(t):
    return frozenset(y[0] for y in walk(t) if literal(y[0]))


def sides(t):
    if len(t) >= 3 and t[0] in REL:
        return t[-2:]
    return ()


def match(p, q):
    """Reward alignment of repeated skeletons, treating parameters as wildcards."""
    if p[0] in ("_", "?"):
        return (0, 0, 1)
    if p[0] != q[0] or len(p) != len(q):
        return (0, 1, 0)
    hits, miss, free = 1, 0, 0
    for a, b in zip(p[1:], q[1:], strict=True):
        h, m, w = match(a, b)
        hits += h
        miss += m
        free += w
    return hits, miss, free


@dataclass(slots=True)
class Item:
    name: str
    module: str
    result: tuple
    heads: frozenset
    params: int
    syms: frozenset
    args: frozenset
    size: int


def parse(m, n, raw):
    t = tree(raw[0])
    ds = [tree(d) for d in raw[1]]
    return Item(
        n,
        m,
        t,
        frozenset(d[0] for d in ds if literal(d[0])),
        len(ds),
        constants(t),
        frozenset(c for d in ds for c in constants(d)),
        sum(1 for _ in walk(t)),
    )


def export(root):
    """Separate the read-only signature table from all supervision."""
    from .host import line, save

    book, labels = [], []
    for m, n, s, h, links in rows(root / "library.jsonl"):
        book.append([m, n, s])
        if links:
            labels.append([n, h, links])
    save(root / "signatures.jsonl", "".join(line(x) + "\n" for x in book))
    save(root / "teachers.jsonl", "".join(line(x) + "\n" for x in labels))


def ratio(a, b):
    return len(a & b) / max(1, len(a))


class Index:
    def __init__(self, root):
        self.items = {}
        self.lookup = defaultdict(list)
        self.postings = defaultdict(list)
        self.raw = {}
        self.scopes = {m: frozenset(s) for m, s in rows(root / "scopes.jsonl")}
        self.freq = Counter()
        for m, n, raw in rows(root / "signatures.jsonl"):
            if n.endswith(".congr_simp"):
                continue
            if n in self.items:
                raise ValueError("Duplicate premise")
            self.raw[n] = raw
            item = parse(m, n, raw)
            self.items[n] = item
            self.freq.update(item.syms)
            for k, part in enumerate((item.result, *sides(item.result))):
                if literal(part[0]):
                    self.lookup[k, part[0]].append(item)
                    if k == 0:
                        for token in item.syms:
                            self.postings[part[0], token].append(item)
        self.weight = {h: min(8.0, log((1 + len(self.items)) / c)) for h, c in self.freq.items()}

    def candidates(self, raw, origin=None, exclude=None):
        scope = self.scopes[origin] if origin is not None else None
        q = parse("", "", raw)
        parts = defaultdict(list)
        for sub in walk(q.result):
            if literal(sub[0]) and len(sub) > 1 and len(parts[sub[0]]) < 5:
                parts[sub[0]].append(sub)
        weight = {s: self.weight.get(s, 1.0) for s in q.syms}
        pool = []
        for k in range(3):
            pre = []
            keys = [q.result[0]] if k == 0 else sorted(parts, key=lambda h: -weight[h])[:12]
            for h in keys:
                options = self.lookup.get((k, h), ())
                if k == 0 and len(options) > 512:
                    rare = sorted(
                        (s for s in q.syms if s != h and s not in COMMON), key=lambda s: (-weight[s], s)
                    )
                    choices = {c.name: c for x in rare[:2] for c in self.postings[h, x]}
                    if choices:
                        options = choices.values()
                for c in options:
                    if c.name == exclude or (scope is not None and c.module not in scope):
                        continue
                    overlap = q.syms & c.syms
                    if h in COMMON and len(overlap) < 2 and len(q.syms) > 1:
                        continue
                    value = (
                        sum(weight[v] for v in sorted(overlap))
                        - 0.62 * len(c.syms - q.syms)
                        + 0.5 * len(c.heads & q.heads)
                    )
                    pre.append((-value, c.name, c))
            pre.sort(key=lambda row: row[:2])
            found = []
            for cost, _, c in pre[:55]:
                lhs = c.result if k == 0 else sides(c.result)[k - 1]
                options = [q.result] if k == 0 else parts[lhs[0]]
                hits, miss, free = max(
                    (match(lhs, r) for r in options), key=lambda a: (a[0] - 2 * a[1], a[2])
                )
                overlap = c.syms & q.syms
                both = (c.syms | c.args) & (q.syms | q.args)
                links = c.heads & q.heads
                rhs = sides(c.result)[2 - k] if k else c.result
                fits = int(rhs[0] in q.syms | q.heads)
                baseline = (
                    hits
                    + 0.2 * free
                    - 2 * miss
                    - cost * 0.45
                    - 0.12 * c.params
                    + 0.8 * len(links)
                    - 0.3 * (k == 2)
                    + 0.6 * fits
                )
                features = [int(k == j) for j in range(3)] + [
                    hits / 6,
                    miss / 4,
                    free / 6,
                    int(miss == 0),
                    cost / 12,
                    baseline / 15,
                    c.params / 10,
                    len(c.heads) / 5,
                    q.size / 25,
                    c.size / 25,
                    len(overlap) / 5,
                    ratio(c.syms, q.syms),
                    ratio(q.syms, c.syms),
                    len(both) / 10,
                    len(links) / 4,
                    ratio(c.heads, q.heads),
                    ratio(c.args, q.args | q.syms),
                    ratio(c.syms, q.args),
                    ratio(q.syms, c.args),
                    len(c.syms - q.syms) / 5,
                    len(q.syms - c.syms) / 5,
                    int(c.result[0] == q.result[0]),
                    int(lhs == q.result),
                    int(lhs in options),
                    fits,
                    int(rhs[0] in q.heads),
                    int(c.module.startswith("Mathlib.Topology.")),
                ]
                if len(features) != DIM:
                    raise ValueError("Dimension mismatch")
                found.append((baseline, (ACTIONS[k], c.name), features))
            pool.extend(sorted(found, key=lambda x: (-x[0], x[1]))[: 12 if k == 0 else 7])
        return sorted(pool, key=lambda x: (-x[0], x[1]))

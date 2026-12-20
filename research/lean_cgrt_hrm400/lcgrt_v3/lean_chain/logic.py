"""A deliberately narrow compiler from trusted Lean prefixes to finite Horn instances.

Only identifier arguments on a single homogeneous sort are supported. This is
a source heuristic, not an elaborator. Lean must check every emitted witness.
"""

import itertools
import re
from dataclasses import dataclass

ID = r"[^\W\d][\w']*"
BIND = re.compile(r"[({]([^{}()]+?)\s*:\s*([^(){}]+)[)}]")
Atom = tuple[str, ...]


@dataclass(frozen=True)
class Edge:
    term: str
    needs: tuple[Atom, ...]
    head: Atom


@dataclass
class Graph:
    facts: dict[Atom, str]
    goal: Atom
    edges: tuple[Edge, ...]
    names: set[str]


class Unsupported(ValueError):
    pass


def atom(text, symbols, allowed, scope=""):
    words = text.strip().split()
    if not words:
        raise Unsupported("Empty relation")
    pred, *args = words
    if symbols.get(scope + pred) != len(args) or not set(args) <= set(allowed):
        raise Unsupported("Expected a predicate over named points")
    return (scope + pred, *args)


def signature(text):
    types = [part.strip() for part in text.split("→")]
    if (
        len(types) in (2, 3)
        and types[-1] == "Prop"
        and len(set(types[:-1])) == 1
        and re.fullmatch(ID, types[0])
    ):
        return types[0], len(types) - 1
    return None


def schemas(name, text, symbols, scope):
    eq = re.fullmatch(r"Equivalence\s+([\w.']+)", text)
    if eq and symbols.get(scope + eq[1]) == 2:
        rel = scope + eq[1]
        xy = (rel, "x", "y")
        yield name + ".refl", ("x",), (), (rel, "x", "x"), True
        yield name + ".symm", ("x", "y"), (xy,), (rel, "y", "x"), False
        yield name + ".trans", ("x", "y", "z"), (xy, (rel, "y", "z")), (rel, "x", "z"), False
        return
    m = re.fullmatch(r"∀\s*([^,]+),\s*(.*)", text)
    if not m:
        return
    args = tuple(m[1].split())
    parts = m[2].split("→")
    if (
        len(set(args)) != len(args)
        or not 1 <= len(args) <= 3
        or not all(re.fullmatch(ID, a) for a in args)
        or len(parts) > 4
    ):
        return
    try:
        atoms = [atom(part, symbols, args, scope) for part in parts]
    except Unsupported:
        return
    if set(args) == {arg for a in atoms for arg in a[1:]}:
        yield name, args, tuple(atoms[:-1]), atoms[-1], True


def bindings(text):
    for names, typ in BIND.findall(text):
        if all(re.fullmatch(ID, n) for n in names.split()):
            for n in names.split():
                yield n, typ.strip()


def structures(pre, context):
    # Include one-line primitive fields only for structures with a visible local object.
    for match in re.finditer(
        rf"^structure\s+({ID})\b([^\n]*?)\bwhere\s*\n((?:[ \t][^\n]*\n)+)", pre, re.MULTILINE
    ):
        formals = [n for n, t in bindings(match[2]) if t.startswith("Type")]
        for obj, t in context.items():
            typ, *params = t.split()
            if typ != match[1]:
                continue
            rename = dict(zip(formals, params))
            for field, body in re.findall(rf"^  ({ID})\s*:\s*(.*)$", match[3], re.MULTILINE):
                yield obj + ".", field, body.strip(), rename


def compile_prefix(prefix, omit_facts=()):
    src = prefix.replace("\r\n", "\n").strip()
    last = list(re.finditer(rf"^(?:theorem|lemma)\s+{ID}\s+", src, re.MULTILINE))
    if not last or not src.endswith(":= by"):
        raise Unsupported("Missing declaration")
    pre = src[: last[-1].start()]
    decl = " ".join(src[last[-1].end() : -5].split())
    bind, sep, target = decl.rpartition(" : ")
    if not sep:
        raise Unsupported("Missing target")
    local = dict(bindings(bind))
    context = dict(bindings(" ".join(re.findall(r"^variable[s]?\s+(.+)$", pre, re.MULTILINE))))
    context.update(local)
    fields = [("", n, t, {}) for n, t in local.items()]
    fields.extend(structures(pre, context))
    sigs = {}
    for scope, n, t, rename in fields:
        sig = signature(t)
        if sig:
            sort, arity = sig
            sigs[scope + n] = rename.get(sort, sort), arity
    pred = target.split()[0]
    if pred not in sigs:
        raise Unsupported("No local signature for the goal predicate")
    sort = sigs[pred][0]
    points = [n for n, t in context.items() if t == sort]
    if not 1 <= len(points) <= 12:
        raise Unsupported("Point budget")
    symbols = {n: k for n, (s, k) in sigs.items() if s == sort}
    goal = atom(target, symbols, points)
    facts = {}
    for n, t in local.items():
        try:
            a = atom(t, symbols, points)
        except Unsupported:
            continue
        if n not in omit_facts:
            facts.setdefault(a, n)
    edges = []
    for scope, n, t, _ in fields:
        for term, args, body, head, explicit in schemas(scope + n, t, symbols, scope):
            if len(edges) + len(points) ** len(args) > 8192:
                raise Unsupported("Ground edge budget")
            for coords in itertools.product(points, repeat=len(args)):
                subst = dict(zip(args, coords))

                def ground(a, subst=subst):
                    return (a[0], *(subst[x] for x in a[1:]))

                label = " ".join([term, *coords]) if explicit else term
                needs = tuple(map(ground, body))
                h = ground(head)
                if h not in facts and h not in needs:
                    edges.append(Edge(label, needs, h))
    return Graph(facts, goal, tuple(dict.fromkeys(edges)), set(context))


def plan(graph):
    """Minimum additive proof-tree cost. Shared subproofs can only improve the emitted DAG."""
    cost = dict.fromkeys(graph.facts, 0)
    parent = {}
    changed = True
    while changed:
        changed = False
        for i, e in enumerate(graph.edges):
            if all(x in cost for x in e.needs):
                c = 1 + sum(cost[x] for x in e.needs)
                if e.head not in cost or cost[e.head] > c:
                    cost[e.head] = c
                    parent[e.head] = i
                    changed = True
    return trim(graph, parent) if graph.goal in cost else []


def trim(graph, parent):
    seen = set(graph.facts)
    out = []
    todo = [graph.goal]
    while todo:
        a = todo.pop()
        if a in seen:
            continue
        i = parent[a]
        need = [b for b in graph.edges[i].needs if b not in seen]
        if need:
            todo.extend([a, *reversed(need)])
        else:
            seen.add(a)
            out.append(i)
    return out


def render(graph, order):
    names = dict(graph.facts)
    if graph.goal in names:
        return ["exact " + names[graph.goal]]
    lines = []
    j = 0
    for i in order:
        e = graph.edges[i]
        proof = " ".join([e.term, *(names[b] for b in e.needs)])
        if e.head == graph.goal:
            return lines + ["exact " + proof]
        j += 1
        while f"chain{j}" in graph.names:
            j += 1
        names[e.head] = f"chain{j}"
        lines.append(f"have chain{j} : {' '.join(e.head)} := {proof}")
    return []

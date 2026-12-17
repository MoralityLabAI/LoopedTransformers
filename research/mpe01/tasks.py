"""Frozen tasks, public features, and replayable reference policies."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
import json
import math
from pathlib import Path
import random
import sys


MODULUS = 13
NODES = 6
BITS = 4
PAIRS = tuple(combinations(range(BITS), 2))
CLASSES = {"modular": MODULUS, "boolean": 16, "pointer": NODES, "lbf": 16}
TASKS = tuple(CLASSES)
SPLITS = ("train", "dev", "confirm")


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(data.encode()).hexdigest()


@dataclass(frozen=True)
class Case:
    task: str
    root: str
    tokens: tuple[int, ...]
    operation: int

    @property
    def id(self):
        return digest((self.task, self.tokens))


def bit_vector(value, width):
    return tuple((value >> i) & 1 for i in range(width))


def circle(value):
    angle = math.tau * value / MODULUS
    return (math.cos(angle), math.sin(angle))


def one_hot(value, n):
    return tuple(int(value == i) for i in range(n))


def syndrome(raw, checks):
    bits = bit_vector(raw, BITS)
    return (bits[0] ^ checks[0],) + tuple(
        bits[i - 1] ^ bits[i] ^ checks[i] for i in range(1, BITS)
    )


@lru_cache(maxsize=1)
def lbf_modules():
    # LBF research scripts use bare sibling imports and are also CLI entry points.
    directory = str(Path(__file__).resolve().parents[1] / "lite_braille_fresco")
    sys.path.insert(0, directory)
    try:
        from lbf20f_csp import Case as LBFCase, generate
        from lbf20m_factor import Factorized
    finally:
        sys.path.remove(directory)
    return LBFCase, generate, Factorized


def lbf_decode(case):
    cls, _, _ = lbf_modules()
    query, *context = case.tokens
    domains = tuple(context[:BITS])
    rows = [tuple(context[k:k + BITS]) for k in range(BITS, len(context), BITS)]
    edges = tuple((i, j, row) for (i, j), row in zip(PAIRS, rows) if row != (16,) * BITS)
    return cls(case.root, "mpe01", BITS, domains, edges), query


def observable(case):
    """Return (token position, features) using public tokens and local operations."""
    x = case.tokens
    if case.task == "modular":
        return ((2, circle(x[1])), (3, circle(x[2])))
    if case.task == "boolean":
        return ((1, tuple(1 - 2 * s for s in syndrome(x[0], x[1:]))),)
    if case.task == "pointer":
        return tuple((3 + i, one_hot(dst, NODES)) for i, dst in enumerate(x[2:]))
    # Query-conditioned, incident one-edge projections of the original CSP.
    # No residual solve, terminal support, witness or propagated domains.
    q = x[0]
    rows = [x[k:k + BITS] for k in range(1 + BITS, len(x), BITS)]
    incident = [row[q] if row[q] != 16 else 15 for (i, _), row in zip(PAIRS, rows) if i == 0]
    allowed = [x[2 + j] & mask for j, mask in enumerate(incident)]
    return ((1, bit_vector(x[1], 4) + tuple(b for mask in allowed for b in bit_vector(mask, 4))),)


@dataclass(frozen=True)
class Trace:
    initial: int
    states: tuple[int, ...]
    observations: tuple[int | None, ...]

    @property
    def answer(self):
        return self.observations[-1]


def rollout(case):
    """Exact policy. None means that the policy has yet to emit an answer."""
    x = case.tokens
    if case.task == "modular":
        op, a, b = x
        states = tuple((a + (1 - 2 * op) * (b * t // 4)) % MODULUS for t in range(1, 5))
        return Trace(a, states, (None,) * 3 + (states[-1],))
    if case.task == "boolean":
        state = x[0]
        states = []
        for i, target in enumerate(x[1:]):
            bits = bit_vector(state, BITS)
            predecessor = bits[i - 1] if i else 0
            state ^= (bits[i] ^ predecessor ^ target) << i
            states.append(state)
        return Trace(x[0], tuple(states), (None,) * 3 + (state,))
    if case.task == "pointer":
        state, hops, *edges = x
        states = []
        for _ in range(hops):
            state = edges[state]
            states.append(state)
        return Trace(x[0], tuple(states), (None,) * (hops - 1) + (state,))
    c, q = lbf_decode(case)
    _, _, factorized = lbf_modules()
    if c.domains[0] & (1 << q):
        engine = factorized(c, (1 << q, *c.domains[1:]), (0, 1), "mdd_components", Counter())
        answer = engine.answer({})[-1]
        # Union of domains in each diagram layer before residual feasibility.
        states = tuple(
            sum(
                (1 << a) for a in range(BITS) if any(row[-1] & (1 << a) for row in layer)
            )
            for layer in engine.dag.layers[1:]
        )
    else:
        answer, states = 0, (0, 0)
    return Trace(c.domains[-1], states + (answer,), (None, None, answer))


def verified(case, trace):
    """Independent finite checks of every transition and the task answer."""
    x = case.tokens
    if case.task == "modular":
        op, a, b = x
        expected = (a + (-b if op else b)) % MODULUS
        increments = [(b * (j + 1)) // 4 - (b * j) // 4 for j in range(4)]
        previous = (trace.initial, *trace.states[:-1])
        return (
            trace.initial == a and len(trace.states) == 4
            and all((new - old) % MODULUS == ((-d if op else d) % MODULUS)
                    for new, old, d in zip(trace.states, previous, increments))
            and trace.observations == (None,) * 3 + (expected,)
            and trace.states[-1] == expected
        )
    if case.task == "boolean":
        solutions = [value for value in range(16) if not any(syndrome(value, x[1:]))]
        masks = [(1 << (i + 1)) - 1 for i in range(BITS)]
        return (
            len(solutions) == 1 and trace.initial == x[0] and len(trace.states) == BITS
            and all(s == (solutions[0] & m) | (x[0] & ~m) for s, m in zip(trace.states, masks))
            and trace.observations == (None,) * 3 + (solutions[0],)
        )
    if case.task == "pointer":
        src, hops, *edges = x
        previous = (trace.initial, *trace.states[:-1])
        return (
            trace.initial == src and len(trace.states) == hops
            and all(0 <= old < NODES and edges[old] == new for old, new in zip(previous, trace.states))
            and trace.observations == (None,) * (hops - 1) + (trace.states[-1],)
        )
    c, q = lbf_decode(case)
    worlds = [w for w in product(range(4), repeat=4) if w[0] == q]
    support = lambda worlds: sum(1 << a for a in {w[-1] for w in worlds})
    prefix = tuple(
        support(w for w in worlds if all(c.domains[i] & 1 << a for i, a in enumerate(w))
                and all(rows[w[i]] & 1 << w[j] for i, j, rows in c.edges if min(i, j) <= k))
        for k in range(2)
    )
    answer = support(w for w in worlds if c.valid(w))
    return trace == Trace(c.domains[-1], prefix + (answer,), (None, None, answer))


def _roots(task):
    if task == "modular":
        for a in range(MODULUS):
            for b in range(a, MODULUS):
                root = digest((task, a, b))
                for x, y in sorted({(a, b), (b, a)}):
                    for op in range(2):
                        yield Case(task, root, (op, x, y), op)
    elif task == "boolean":
        for checks in product(range(2), repeat=BITS):
            for raw in range(16):
                # Group neighboring corruption variants and stratify by check vector.
                yield Case(task, digest((task, checks, raw // 2)), (raw, *checks), 0)
    elif task == "pointer":
        rng = random.Random(34173)
        for i in range(384):
            # The graph is a single cycle. One generator graph is one split unit.
            cycle = [0, *rng.sample(range(1, NODES), NODES - 1)]
            edges = [0] * NODES
            for a, b in zip(cycle, cycle[1:] + cycle[:1]):
                edges[a] = b
            root = digest((task, edges))
            for hops in (2, 3, 4, 5):
                yield Case(task, root, (i % NODES, hops, *edges), 0)
    else:
        _, generate, _ = lbf_modules()
        for c in generate("mpe01", BITS, 384, 314159, allow_unsat=True):
            relations = {(i, j): r for i, j, r in c.edges}
            public = (*c.domains, *(v for edge in PAIRS for v in relations.get(edge, (16,) * 4)))
            root = digest((task, public))
            for q in range(4):
                yield Case(task, root, (q, *public), 0)


def split_cases(task):
    unique = {c.id: c for c in _roots(task)}
    strata = {}
    for c in unique.values():
        key = c.tokens[1:] if task == "boolean" else ()
        strata.setdefault(key, set()).add(c.root)
    partitions = {split: set() for split in SPLITS}
    for members in strata.values():
        roots = sorted(members, key=lambda r: digest(("mpe01-v1", r)))
        n = len(roots)
        a, b = n * 3 // 5, n * 4 // 5
        for split, segment in zip(SPLITS, (roots[:a], roots[a:b], roots[b:])):
            partitions[split].update(segment)
    return {
        split: tuple(sorted((c for c in unique.values() if c.root in members), key=lambda c: c.id))
        for split, members in partitions.items()
    }


def is_deeper(case):
    return case.task == "pointer" and case.tokens[1] > 3

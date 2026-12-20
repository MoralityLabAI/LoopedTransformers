"""Elaborate graph traces into ordinary Lean proof terms. No tactic text comes from a model."""

import json
from pathlib import Path

from .graph import LAWS, OPS, moves, table, teacher, valid

HERE = Path(__file__).parent


def term(w):
    t = "x"
    for z in w[::-1]:
        t = f"(s.{z} {t})"
    return t


def proof(u, v):
    k, op = moves(u, len(u) + 1)[v]
    x = op[-1]
    if op.startswith("squash"):
        h = f"le_of_eq (s.i{x} {term(u[k + 2 :])})"
    elif op.startswith("dup"):
        h = f"le_of_eq (s.i{x} {term(u[k + 1 :])}).symm"
    else:
        h = f"s.{op} {term(u[k:] if op.startswith('ins') else u[k + 1 :])}"
    for f in reversed(u[:k]):
        h = f"s.m{f} ({h})"
    return h


def route(path):
    if not valid(path[0], path[-1], path):
        raise ValueError("Bad proof path")
    h = proof(path[-2], path[-1])
    for k in reversed(range(len(path) - 2)):
        h = f"le_trans ({proof(path[k], path[k + 1])}) ({h})"
    return h


def save(out, name, parts):
    (out / name).write_bytes(("\n\n".join(parts) + "\n").encode())


def training(out):
    paths = teacher()
    save(out, "train.json", [json.dumps(paths)])
    parts = [(HERE / "Core.lean").read_text(encoding="utf8")]
    for i, path in enumerate(paths):
        parts.append(f"theorem example{i} (x : X) : {term(path[0])} ≤ {term(path[-1])} :=\n  {route(path)}")
    save(out, "Teacher.lean", parts + ["end TwoClosures"])


def reductions(routes):
    for w, v in LAWS.items():
        yield (
            f"theorem reduce_{w} (x : X) : {term(w)} = {term(v)} :=\n"
            f"  le_antisymm\n    ({route(routes[w, v])})\n    ({route(routes[v, w])})"
        )


def transitions(states, rows):
    yield (
        "inductive Slot where\n  | "
        + " | ".join("q" + str(i) for i in range(len(states)))
        + "\n  deriving DecidableEq"
    )
    yield (
        "set_option maxHeartbeats 2000000 in\ninstance : Fintype Slot :=\n  Fintype.ofList ["
        + ", ".join(".q" + str(i) for i in range(len(states)))
        + "] (by intro i; cases i <;> decide)"
    )
    yield "def state : Slot → X → X\n" + "\n".join(f"  | .q{i}, x => {term(w)}" for i, w in enumerate(states))
    yield "set_option maxHeartbeats 2000000 in\ntheorem slots : Fintype.card Slot = 63 := by decide"
    for x in OPS:
        yield f"def go{x} : Slot → Slot\n" + "\n".join(
            f"  | .q{i} => .q{states.index(rows[x, w][0])}" for i, w in enumerate(states)
        )
        lines = [
            "set_option maxHeartbeats 4000000 in",
            f"theorem closed{x} (i : Slot) : ∀ x, s.{x} (state s i x) = state s (go{x} i) x := by",
            "  cases i with",
        ]
        for i, w in enumerate(states):
            _, steps = rows[x, w]
            h = "rfl"
            for pre, r, tail in steps:
                if pre:
                    raise ValueError("Non-prefix transition")
                step = f"reduce_{r} s {term(tail)}"
                h = step if h == "rfl" else f"Eq.trans ({h}) ({step})"
            lines.append(f"  | q{i} => exact fun x => {h}")
        yield "\n".join(lines)


def certificate(out, routes):
    paths = {(u, v): routes[u, v] for k, t in LAWS.items() for u, v in ((k, t), (t, k))}
    if not all(valid(u, v, p) for (u, v), p in paths.items()):
        raise ValueError("Unverified endpoints")
    save(
        out,
        "LeanOrbit.lean",
        [
            (HERE / "Core.lean").read_text(encoding="utf8"),
            *reductions(paths),
            *transitions(*table()),
            (HERE / "Bound.lean.in").read_text(encoding="utf8"),
        ],
    )


if __name__ == "__main__":
    import sys

    training(Path(sys.argv[1]))

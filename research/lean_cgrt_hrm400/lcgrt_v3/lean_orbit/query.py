"""Decide identities and emit an optional standalone Lean check. The rightmost letter acts first."""

import argparse
import json
from pathlib import Path

from .graph import table
from .sharp import EXAMPLE, verify

STATES, ROWS = table()
OPS = {"A": "coarse", "B": "fine", "c": "complement"}


def code(word):
    if not isinstance(word, str) or set(word) - OPS.keys():
        raise ValueError("Only A, B and c are allowed")
    sign = False
    state = ""
    for ch in reversed(word):
        if ch == "c":
            sign = not sign
        else:
            state = ROWS[ch.lower() if sign else ch, state][0]
    return STATES.index(state) + 63 * sign


def apply(word):
    fine, coarse, x = EXAMPLE
    for ch in reversed(word):
        if ch == "c":
            x ^= (1 << len(fine)) - 1
        else:
            rows = {"A": coarse, "B": fine}[ch]
            x = sum(1 << i for i, m in enumerate(rows) if x & m)
    return x


def members(x):
    return [i for i in range(len(EXAMPLE[0])) if (x >> i) & 1]


def decide(u, v):
    i, j = code(u), code(v)
    values = verify(EXAMPLE)
    a, b = apply(u), apply(v)
    if (values[i], values[j]) != (a, b) or (i == j) != (a == b):
        raise ValueError("Transition table and independent witness disagree")
    result = {"equal": i == j, "codes": [i, j]}
    if a != b:
        result.update(
            start=members(EXAMPLE[2]), left=members(a), right=members(b), differing_points=members(a ^ b)
        )
    return result


def lean_check(u, v):
    def word(w):
        return "[" + ", ".join("." + OPS[c] for c in w) + "]"

    equal = decide(u, v)["equal"]
    lhs, rhs = word(u), word(v)
    if equal:
        claim = (
            f"∀ (Y : Type) (a b : TopologicalSpace Y) (h : b ≤ a),\n"
            f"    run (pair h) {lhs} = run (pair h) {rhs}"
        )
        proof = "(exact_test _ _).mpr (by decide)"
    else:
        start = EXAMPLE[2]
        claim = (
            f"run (pair Example.nested) {lhs} (Example.decode {start}) ≠\n"
            f"    run (pair Example.nested) {rhs} (Example.decode {start})"
        )
        proof = "mt (Example.one_test _ _).mp (by decide)"
    return (
        "namespace TwoClosures\nset_option maxRecDepth 8192 in\n"
        f"theorem answer : {claim} :=\n  {proof}\n#print axioms answer\nend TwoClosures\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("u")
    parser.add_argument("v")
    parser.add_argument("--proof", type=Path)
    args = parser.parse_args()
    print(json.dumps(decide(args.u, args.v)))
    if args.proof:
        src = Path(__file__).with_name("LeanOrbit.lean").read_bytes()
        with args.proof.open("xb") as f:
            f.write(src + b"\n" + lean_check(args.u, args.v).encode())

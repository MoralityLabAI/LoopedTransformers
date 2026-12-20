"""Emit a finite cover by 697 compositions and their complements."""

from collections import deque
from pathlib import Path

from .order import GO, OPS, RULES, WORDS, N, reduce

WIDTH = 41
HEIGHT = 17
assert WIDTH * HEIGHT == N


def slot(i):
    return f"(.r{i // WIDTH}, .k{i % WIDTH})"


def term(w, x="x", s="s"):
    for c in reversed(w):
        x = f"({s}.{c} {x})"
    return x


def edges(w, limit):
    for k in range(len(w) + 1):
        pre, tail = w[:k], w[k:]

        def lift(proof, context=pre):
            for op in reversed(context):
                proof = f"s.m{op} ({proof})"
            return proof

        if tail:
            x = tail[0]
            z = term(tail[1:])
            if x.islower():
                yield pre + tail[1:], lift(f"s.d{x} {z}")
            if x in "abCB":
                yield pre + OPS[OPS.index(x) + 1] + tail[1:], lift(f"s.raise{x} {z}")
            if tail.startswith(x + x):
                yield pre + tail[1:], lift(f"le_of_eq (s.i{x} {term(tail[2:])})")
            if len(w) < limit:
                yield pre + x + tail, lift(f"le_of_eq (s.i{x} {z}).symm")
        if len(w) < limit:
            for x in "ABC":
                yield pre + x + tail, lift(f"s.d{x} {term(tail)}")


def path(u, v):
    q = deque([(u, [])])
    seen = {u}
    while q:
        w, trail = q.popleft()
        for z, proof in edges(w, max(len(u), len(v))):
            if z in seen:
                continue
            if z == v:
                for step in reversed(trail):
                    proof = f"le_trans ({step}) ({proof})"
                return proof
            q.append((z, trail + [proof]))
            seen.add(z)
    raise ValueError((u, v))


def transition(x, w):
    _, steps = reduce(x + w)
    h = "rfl"
    for pre, r, tail in steps:
        if pre:
            raise ValueError("Expected a prefix reduction")
        step = f"reduce_{r} s {term(tail)}"
        h = step if h == "rfl" else f"Eq.trans ({h}) ({step})"
    return h


def enum(name, prefix, n):
    tags = [prefix + str(i) for i in range(n)]
    return (
        f"inductive {name} where\n  | " + " | ".join(tags) + "\n  deriving DecidableEq\n\n"
        f"instance : Fintype {name} := Fintype.ofList ["
        + ", ".join("." + k for k in tags)
        + "] (by intro i; cases i <;> decide)\n\n"
        f"theorem card{name} : Fintype.card {name} = {n} := by decide"
    )


def table():
    yield enum("Row", "r", HEIGHT)
    yield enum("Col", "k", WIDTH)
    yield "abbrev Slot := Row × Col"
    for i in range(HEIGHT):
        lines = [f"def row{i} : Col → X → X"]
        lines += [f"  | .k{k}, x => {term(WORDS[i * WIDTH + k])}" for k in range(WIDTH)]
        yield "\n".join(lines)
    yield "def state : Slot → X → X\n" + "\n".join(f"  | (.r{i}, k) => row{i} s k" for i in range(HEIGHT))
    for x in OPS:
        for i in range(HEIGHT):
            lines = [
                f"theorem step{x}_{i} (k : Col) : ∃ j, ∀ x, s.{x} (state s (.r{i}, k) x) = state s j x := by",
                "  cases k with",
            ]
            for k in range(WIDTH):
                j = i * WIDTH + k
                h = transition(x, WORDS[j])
                lines.append(f"  | k{k} => exact ⟨{slot(GO[x][j])}, fun x => {h}⟩")
            yield "\n".join(lines)
        yield (
            f"theorem closed{x} (i : Slot) : ∃ j, ∀ x, s.{x} (state s i x) = state s j x := by\n"
            "  obtain ⟨r, k⟩ := i\n  cases r with\n"
            + "\n".join(f"  | r{i} => exact step{x}_{i} s k" for i in range(HEIGHT))
        )


def base():
    src = Path(__file__).with_name("Base.lean.in").read_text(encoding="utf8")
    red = [
        f"theorem reduce_{w} (x : X) : {term(w)} = {term(v)} :=\n  le_antisymm\n    ({path(w, v)})\n    ({path(v, w)})"
        for w, v in RULES.items()
    ]
    return src.replace("@REDUCTIONS@", "\n\n".join(red)).replace("@TABLE@", "\n\n".join(table()))


if __name__ == "__main__":
    import sys

    (Path(sys.argv[1]) / "TripleBase.lean").write_bytes(base().encode())

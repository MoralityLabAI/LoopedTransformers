"""Certify reachability of every output, then count them by disjoint intervals."""

import json
import sys
from pathlib import Path

from lcgrt_v3.lean_orbit.sharp import frame

from .order import INDEX, WORDS, N
from .space import validate

KINDS = dict(zip("ABC", ("coarse", "middle", "fine"), strict=True))


def masks(name, rows):
    data = [0] * 4
    for i, row in enumerate(rows):
        for j in range(len(rows)):
            if j == i or not (row >> j) & 1:
                continue
            if j in (0, 1):
                k = j
            elif abs(i - j) == 1:
                k = 2 + int(j > i)
            else:
                raise ValueError("Unsupported edge")
            data[k] |= 1 << i
    return (
        f"def {name}Mask : Masks := ⟨" + ", ".join(map(str, data)) + "⟩\n"
        f"theorem {name}OK : ∀ i, ({name}.rows i).map Fin.val = targets {name}Mask i.val := by decide\n"
        f"theorem {name}Start : {name}Mask.prev.getLsbD 0 = false := by decide"
    )


def render(case):
    values = validate(case)
    frames = "\n\n".join(frame(name, rows) for name, rows in zip(KINDS.values(), case[:3], strict=True))
    params = "\n\n".join(masks(name, r) for name, r in zip(KINDS.values(), case[:3], strict=True))
    leaves = []
    hits = []
    for i, w in enumerate(WORDS):
        p, n = f"p{i}", f"n{i}"
        a, b = values[i], values[N + i]
        leaves.extend([(a, p), (b, n)])
        step = "⟨[], rfl⟩"
        if w:
            kind = KINDS[w[0].upper()]
            if w[0].islower():
                p, n = n, p
                a, b = b, a
            tail = p[0] + str(INDEX[w[1:]])
            step = f"apply_closure {kind} .{kind} (fun _ _ => rfl) {kind}Mask {kind}OK {kind}Start {tail} rfl"
        hits.append(f"theorem {p} : hit {a} := {step}\ntheorem {n} : hit {b} := neg {p} rfl")
    blocks = []

    def tree(xs):
        if len(xs) == 1:
            return "leaf " + xs[0][1]
        mid = len(xs) // 2
        left, right = tree(xs[:mid]), tree(xs[mid:])
        name = "node" + str(len(blocks))
        blocks.append(
            f"theorem {name} : block {xs[0][0]} {xs[-1][0]} {len(xs)} :=\n"
            f"  merge ({left}) ({right}) (by decide) (by decide) (by decide)"
        )
        return name

    root = tree(sorted(leaves))
    src = Path(__file__).with_name("Sharp.lean.in").read_text(encoding="utf8")
    return (
        src.replace("@MASKS@", params)
        .replace("@FRAMES@", frames)
        .replace("@START@", str(case[-1]))
        .replace("@SIZE@", str(len(case[0])))
        .replace("@HITS@", "\n".join(hits))
        .replace("@BLOCKS@", "\n".join(blocks))
        .replace("@ROOT@", root)
    )


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    case = json.loads((folder / "example.json").read_text())
    (folder / "TripleSharp.lean").write_bytes(("import TripleBase\n\n" + render(case)).encode())

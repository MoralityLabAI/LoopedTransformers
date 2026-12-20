"""Render and check a finite, nested pair of preorders as ordinary Lean propositions."""

import sys
from pathlib import Path

from .witness import WORDS, evaluate, transitive

EXAMPLE = (
    [1, 10, 516, 8, 542, 96, 96, 384, 256, 512, 1536, 2048, 4096, 12288, 16384, 32776, 65536, 131072],
    [1537, 542, 524, 8, 542, 96, 96, 384, 384, 512, 1536, 3596, 12288, 12288, 49160, 32776, 196608, 196608],
    123700,
)


def verify(case):
    a, b, x = case
    n = len(a)
    if (
        not n
        or len(b) != n
        or not 0 <= x < 2**n
        or any(
            rows != transitive(rows) or any(not (0 <= m < 2**n and m & (1 << i)) for i, m in enumerate(rows))
            for rows in (a, b)
        )
        or any(f & ~c for f, c in zip(a, b))
    ):
        raise ValueError("Bad preorder")
    ys = evaluate(*case)
    if len(set(ys)) != 126:
        raise ValueError("Not separating")
    return ys


def frame(name, rows):
    n = len(rows)
    arms = [
        "  | " + (str(i) if i < n - 1 else "_") + " => " + str([j for j in range(n) if r >> j & 1])
        for i, r in enumerate(rows)
    ]
    return (
        f"def {name}Rows (i : Point) : List Point :=\n  match i.val with\n"
        + "\n".join(arms)
        + f"\n\ndef {name} : Frame := ⟨{name}Rows, by decide, by decide⟩"
    )


def render(case):
    ys = verify(case)
    fine, coarse, x = case
    n = len(fine)
    names = []
    hits = []
    for i, w in enumerate(WORDS):
        pos, neg = f"p{i}", f"n{i}"
        if i == 0:
            positive = "⟨[], rfl⟩"
            negative = "neg p0 (by decide)"
        else:
            j = WORDS.index(w[1:])
            kind = "fine" if w[0] in "bB" else "coarse"
            close = f"apply_closure {kind} .{kind} (fun _ _ => rfl)"
            if w[0].isupper():
                positive = f"{close} p{j} (by decide)"
                negative = f"neg {pos} (by decide)"
            else:
                negative = f"{close} n{j} (by decide)"
                positive = f"neg {neg} (by decide)"
        a = f"theorem {pos} : hit {ys[i]} := {positive}"
        b = f"theorem {neg} : hit {ys[i + 63]} := {negative}"
        hits.extend([a, b] if not w or w[0].isupper() else [b, a])
    names = [f"{k}{i}" for k in ("p", "n") for i in range(63)]
    conj = "(by simp)"
    for nm in reversed(names):
        conj = f"List.forall_mem_cons.mpr ⟨{nm},\n  {conj}⟩"
    template = Path(__file__).with_name("Sharp.lean.in").read_text(encoding="utf8")
    for key, v in {
        "SIZE": n,
        "START": x,
        "FRAMES": frame("fine", fine) + "\n\n" + frame("coarse", coarse),
        "HITS": "\n".join(hits),
        "VALUES": ", ".join(map(str, ys)),
        "CONJ": conj,
    }.items():
        template = template.replace(f"@{key}@", str(v))
    return template


def append(root):
    f = root / "LeanOrbit.lean"
    prefix = f.read_text(encoding="utf8").split("/-! A finite example")[0].rstrip()
    f.write_bytes((prefix + "\n\n" + render(EXAMPLE)).encode())


if __name__ == "__main__":
    append(Path(sys.argv[1]))

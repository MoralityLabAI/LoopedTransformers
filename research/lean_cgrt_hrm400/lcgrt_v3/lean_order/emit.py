"""Emit only validated proof links. The planner has no Lean text channel."""

import json
import sys
from hashlib import sha256
from pathlib import Path

from .graph import Task, corpus, oracle, replay

HEAD = """import LeanOrder
namespace Race.Batch
set_option maxRecDepth 8192
set_option maxHeartbeats 8000000
set_option linter.unusedVariables false
variable {Y : Type} [PartialOrder Y] (D : System Y)
"""
TAIL = "end Race.Batch\n"


def word(w):
    return "[" + ",".join(f"({'true' if a > 0 else 'false'},{abs(a)})" for a in w) + "]"


def theorem(t, path, i):
    t = Task.read(t)
    if type(i) is not int or i < 0:
        raise ValueError("Bad theorem name")
    replay(t, path)
    vs = {t.src, t.dst}
    for x, _, y, _ in t.facts:
        vs.update((x, y))

    def expr(x, w):
        return f"D.run {word(w)} x{x}"

    names = " ".join(f"x{j}" for j in sorted(vs))
    facts = "\n".join(f"    (h{j} : {expr(x, u)} ≤ {expr(y, v)})" for j, (x, u, y, v) in enumerate(t.facts))
    lines = [
        f"theorem path{i} ({names} : Y)",
        facts,
        f"    : {expr(t.src, t.start)} ≤ {expr(t.dst, t.end)} := by",
    ]
    state = t.start
    for j, c in path:
        lines.append(f"  refine D.link {word(state)} {word(c)} h{j} (by decide) ?_")
        state = c + t.facts[j][-1]
    lines.append(f"  exact D.stop {word(state)} {word(t.end)} x{t.dst} (by decide)")
    lines.append(f"#print axioms path{i}")
    return "\n".join(lines) + "\n"


def save(path, data):
    blob = data.encode()
    if path.exists():
        if path.read_bytes() != blob:
            raise ValueError("Replay mismatch for " + path.name)
    else:
        path.write_bytes(blob)


def dump(rows):
    return "".join(json.dumps(t, separators=(",", ":")) + "\n" for t in rows)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def training(root):
    root.mkdir(parents=True, exist_ok=True)
    cases = []
    proofs = []
    for n, d in [(2, 3), (3, 4)]:
        for t in corpus(11742 + n, n, d, 5, 64):
            for dual, u in enumerate((t, t.dual())):
                path = oracle(u)
                if path is None:
                    raise ArithmeticError("Missing dual")
                proofs.append(theorem(u, path, len(cases)))
                cases.append({"task": u, "path": path, "dual": dual})
    save(root / "train.jsonl", dump(cases))
    save(root / "Teachers.lean", HEAD + "\n".join(proofs) + TAIL)
    print(len(cases), "proofs", sum(len(t["path"]) for t in cases), "links", digest(root / "Teachers.lean"))


def checked(root, stem, count):
    lines = (root / (stem + ".txt")).read_text().splitlines()
    if len(lines) != count or any(
        s != f"'Race.Batch.path{i}' depends on axioms: [propext, Classical.choice, Quot.sound]"
        for i, s in enumerate(lines)
    ):
        raise ValueError("Expected a complete Lean axiom log for " + stem)


if __name__ == "__main__":
    training(Path(sys.argv[1]))

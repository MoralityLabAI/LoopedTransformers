"""Generate independent Lean checks of the explicit finite matrices."""

import sys
from pathlib import Path

from lcgrt_v3.lean_order.decide import term
from lcgrt_v3.lean_order.emit import TAIL, save

from .engine import IMPORT
from .finite import check_small
from .problems import dataset
from .traces import read, require


def matrix_script(t, model, i):
    require(check_small(t, model) and type(i) is int and i >= 0)
    n = model["points"]
    levels = model["levels"]
    mask = dict(zip(model["variables"], model["sets"], strict=True))
    weights = [mask.get(j, 0) for j in range(max(mask) + 1)]
    rows = list(zip(levels, model["neighbors"], strict=True))
    d = [[next((k for k, a in rows if a[p] >> q & 1), t.n + 1) for q in range(n)] for p in range(n)]
    facts = "[" + ",".join(f"({term(x, u)},{term(y, v)})" for x, u, y, v in t.facts) + "]"
    a = term(t.src, t.start)
    b = term(t.dst, t.end)
    return (
        f"def matrix{i} := Table.matrix {n} {d}\ndef value{i} := Table.values {n} {weights}\n"
        f"theorem table{i} : Frame.Witness (Table.space matrix{i}) (Table.sets value{i})\n"
        f"    (Block.facts {facts}) {a} {b} :=\n"
        f"  Table.refute _ _ _ _ _ (by decide) (by decide)\n#print axioms table{i}\n"
    )


def emit(root):
    tasks = dict(dataset(False))
    bodies = []
    for c in read(root, "certificates.jsonl"):
        if c["answer"]["status"] == "refuted" and c["matrix"] is not None:
            bodies.append(matrix_script(tasks[c["seed"]], c["matrix"], len(bodies)))
    save(root / "Tables.lean", IMPORT.replace("import Reply", "import SmallTable") + "\n".join(bodies) + TAIL)
    return len(bodies)


if __name__ == "__main__":
    print(emit(Path(sys.argv[1])), "independent matrix checks")

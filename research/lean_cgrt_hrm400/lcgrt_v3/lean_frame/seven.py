"""An explicit 19-premise question whose smallest counterexample has seven points."""

import asyncio
import json
import sys
from pathlib import Path

from lcgrt_v3.lean_order.algebra import le
from lcgrt_v3.lean_order.emit import TAIL, save, word
from lcgrt_v3.lean_order.graph import Task
from lcgrt_v3.lean_order.service import call

from .engine import IMPORT, term
from .matrices import matrix_script
from .service import client
from .traces import require


def question():
    ws = [(), (1,), (-1,), (1, -1), (-1, 1), (1, -1, 1), (-1, 1, -1)]
    ws = sorted(ws, key=lambda w: sum(le(z, w) for z in ws))
    hs = []
    for i, w in enumerate(ws):
        hs.extend([(0, (), 2 + i, w), (3 + i, w, 1, ())])
        if 0 < i < 6:
            hs.append((3 + i, (), 2 + i, ()))
    return Task(1, 0, (), 1, (), tuple(hs)), ws


async def demonstrate(root, weights):
    t, words = question()
    logs = {}
    async with client(root, weights) as session:
        for mode in ("linear", "single", "double", "narrow", "alternate", "forward", "backward"):
            ans = await call(session, "decide_inclusion", task=t, mode=mode, budget=64)
            require(ans["search"]["status"] == "refuted" and ans["matrix"]["points"] == 7)
            logs[mode] = {"search": ans["search"], "matrix": ans["matrix"]}
    save(root / "seven.json", json.dumps({"task": t, "results": logs}, indent=2) + "\n")
    print({mode: x["search"]["expanded"] for mode, x in logs.items()})
    facts = "[" + ",\n    ".join(f"({term(x, u)},{term(y, v)})" for x, u, y, v in t.facts) + "]"
    ws = "[" + ",".join(map(word, words)) + "]"
    body = matrix_script(t, logs["linear"]["matrix"], 700)
    head = IMPORT.replace("import Reply", "import Stair")
    proof = (
        head
        + f"def premises : Block.Rules :=\n    {facts}\n"
        + f"def steps : List Word := {ws}\n"
        + body
        + """
theorem seven_suffice : Frame.Witness (Table.space matrix700) (Table.sets value700)
    (Block.facts premises) Stair.goal Stair.dest := table700

theorem seven_needed {X : Type*} [Fintype X] (T : Chain X) (v : ℕ → Set X)
    (h : Frame.Witness T v (Block.facts premises) Stair.goal Stair.dest) :
    7 ≤ Fintype.card X :=
  Stair.lower T v steps premises (by decide) h

#print axioms seven_suffice
#print axioms seven_needed
"""
        + TAIL
    )
    save(root / "Seven.lean", proof)


if __name__ == "__main__":
    asyncio.run(demonstrate(Path(sys.argv[1]), Path(sys.argv[2])))

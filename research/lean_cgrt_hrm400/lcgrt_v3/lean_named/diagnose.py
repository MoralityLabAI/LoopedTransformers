"""Retrospective audit of the previous frame controller's decisions and misses."""

import json
import sys
from collections import Counter
from pathlib import Path

from lcgrt_v3.lean_order.emit import TAIL, dump, save

from .data import require, verify
from .emit import IMPORT, render
from .solve import solve


def run(root, frame, check):
    old = [json.loads(s) for s in (frame / "trials.jsonl").read_text().splitlines()]
    require(len(old) == 128)
    rows, names, bodies = [], [], []
    for case in old:
        r = solve(case["task"])
        name = "prior" + str(case["seed"])
        names.append(name)
        bodies.append(render(r, name))
        status = "proved" if r.proved else "refuted"
        require(all(a["status"] in ("unknown", status) for a in case["runs"].values()))
        rows.append(
            {
                "seed": case["seed"],
                "status": status,
                "linear": case["runs"]["linear"]["status"],
                "terms": len(r.terms),
                "pairs": len(r.why),
                "popped": r.popped,
            }
        )
    save(root / "prior.jsonl", dump(rows))
    save(root / "NamedPrior.lean", IMPORT + "".join(bodies) + TAIL)
    if check:
        verify(root, "NamedPrior", names)
        print(Counter((r["linear"], r["status"]) for r in rows))


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), "check" in sys.argv[3:])

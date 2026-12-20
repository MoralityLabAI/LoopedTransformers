"""Verify all decisions against the frozen checkpoints and regenerate the Lean statement."""

import json
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from .explain import rows
from .lower import selected
from .mesh import choose, load
from .order import basis, describe
from .plan import messages, parse
from .result import assemble
from .search import check, graph, saturate
from .space import synthesize, validate

CHECKPOINT = "f04cb53d9567de87e8fb8a8ee72b1f07e7db566054e349a57dfe3503b541e4d9"


def match_worker(top, edges, packet, models, method, batched):
    t = perf_counter()
    ids, widths = choose(top, edges, method, models, batched=batched)
    seconds = perf_counter() - t
    check(top, ids)
    if ids != packet["ids"] or widths != packet["widths"]:
        raise ValueError(f"{method} diverged from the stored decisions")
    print(method, len(ids), round(seconds, 3), flush=True)


def crosswalk(record, case):
    chosen, _ = selected(record)
    values = validate(case)
    indices = record["choices"]["loop"]["ids"]
    matches = []
    for i, t in zip(indices, chosen, strict=True):
        yes, no = basis(t)
        mask = (1 << len(case[0])) - 1
        for j in yes:
            mask &= values[j]
        for j in no:
            mask &= ~values[j]
        if mask.bit_count() != 1:
            raise ValueError("Expected a unique example point")
        matches.append({"id": i, "requirements": describe(t), "point": mask.bit_length() - 1})
    if sorted(m["point"] for m in matches) != list(range(35)):
        raise ValueError("Inconsistent correspondence")
    return matches


def run(root, reference=False):
    def read(file):
        return json.loads((root / file).read_text(encoding="utf8"))

    if sha256((root / "experts.pt").read_bytes()).hexdigest() != CHECKPOINT:
        raise ValueError("Wrong two-topology checkpoint")
    models = load(root)
    plan = read("plan.json")
    if (
        plan["messages"] != messages()
        or parse(plan["content"]) != plan["schedule"]
        or plan["schedule"] != "AAA"
        or plan["protocol"] != sha256(Path(__file__).with_name("PLAN.md").read_bytes()).hexdigest()
    ):
        raise ValueError("Planner record or protocol changed")
    first = read("attempt0.json")
    for record, expected in [(first, list(plan["schedule"])), (read("attempt1.json"), ["ABC"] * 3)]:
        top, _, sizes = saturate(expected)
        if record["waves"] != expected or record["sizes"] != sizes:
            raise ValueError("Graph mismatch")
        print(expected, sizes, flush=True)
        edges = graph(top)
        for method in ("loop", "linear", "degree"):
            match_worker(top, edges, record["choices"][method], models, method, not reference)
    case = read("example.json")
    if list(synthesize()) != case:
        raise ValueError("Different example")
    row_table = rows(case)
    points = crosswalk(first, case)
    proof = assemble(case, first).encode()
    if proof != Path(__file__).with_name("LeanTriple.lean").read_bytes():
        raise ValueError("Lean source differs")
    if (root / "LeanTriple.lean").exists() and (root / "LeanTriple.lean").read_bytes() != proof:
        raise ValueError("Different local copy")
    summary = {"sha256": sha256(proof).hexdigest(), "points": points, "short_proof": row_table}
    if (root / "summary.json").exists():
        if summary != read("summary.json"):
            raise ValueError("Different witness table")
    else:
        with (root / "summary.json").open("x", encoding="utf8") as out:
            json.dump(summary, out, indent=2)
    print("Source reproduced", len(proof), summary["sha256"])


if __name__ == "__main__":
    run(Path(sys.argv[1]), "--reference" in sys.argv[2:])

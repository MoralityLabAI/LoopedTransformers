"""Run the actual feedback loop on trusted, closed Lean goal exports."""

import asyncio
import json
import re
import sys
from pathlib import Path

from .host import kernel, line, save
from .search import Ledger, require, search
from .service import client

IDENTIFIER = re.compile(r"[A-Za-z][A-Za-z0-9_]*")


def read_cases(p):
    out = []
    for s in p.read_text(encoding="utf8").splitlines():
        if not s.startswith("REPROVE "):
            continue
        q = json.loads(s.removeprefix("REPROVE "))
        require(q["origin"] == "custom" and IDENTIFIER.fullmatch(q["target"]))
        out.append(q)
    require(out and len(out) == len({q["target"] for q in out}))
    return out


def tactic(actions):
    data = line([{"method": k, "lemmaName": name} for k, name in actions])
    return "premise_replay " + json.dumps(data, ensure_ascii=False)


def theorem(p, path):
    name = p["target"]
    require(IDENTIFIER.fullmatch(name))
    return (
        f"theorem proofOf{name} : {name} := by\n  unfold {name}\n  {tactic(path)}\n"
        f"#print axioms proofOf{name}\n\n"
    )


async def solve(root, modules, goals, out, mode="mesh", verify=False):
    require(IDENTIFIER.fullmatch(goals.stem))
    out.mkdir(exist_ok=True, parents=True)
    # The deployment host does not duplicate the MCP service's candidate index.
    proofs = [f"import {goals.stem}\n\n"]
    cases = read_cases(goals)
    records = []
    async with client(root, mode) as remote:
        with kernel(modules) as check:
            for p in cases:
                ledger = Ledger(p, check)
                result = await search(ledger, mode, None, remote)
                path = result["winner"]
                if path is not None:
                    proofs.append(theorem(p, path))
                records.append(
                    {
                        "target": p["target"],
                        "mode": mode,
                        "search": result,
                        "checked": list(ledger.data.items()),
                    }
                )
                print(p["target"], line(path), flush=True)
    save(out / "Solutions.lean", "".join(proofs))
    save(out / "solutions.jsonl", "".join(line(r) + "\n" for r in records))
    if verify:
        verify_proofs(out)


def verify_proofs(out):
    records = [json.loads(s) for s in (out / "solutions.jsonl").read_text(encoding="utf8").splitlines()]
    lines = (out / "Solutions.txt").read_text(encoding="utf8").splitlines()
    names = [r["target"] for r in records if r["search"]["winner"] is not None]
    for name, s in zip(names, lines, strict=True):
        require(s.startswith(f"'proofOf{name}' ") and "sorry" not in s)
        deps = s.removeprefix(f"'proofOf{name}' ")
        if deps != "does not depend on any axioms":
            require(deps.startswith("depends on axioms: [") and deps.endswith("]"))
            require(
                set(deps.split("[", 1)[1][:-1].split(", ")) <= {"propext", "Classical.choice", "Quot.sound"}
            )


if __name__ == "__main__":
    asyncio.run(
        solve(
            *(Path(s) for s in sys.argv[1:5]),
            sys.argv[5] if len(sys.argv) > 5 else "mesh",
            "check" in sys.argv[6:],
        )
    )

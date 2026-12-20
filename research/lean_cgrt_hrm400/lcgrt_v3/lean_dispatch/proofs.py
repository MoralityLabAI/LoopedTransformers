"""Independent Lean replay for the union, including paths outside the chosen budget."""

import json
import sys
from pathlib import Path

from ..lean_reprove.host import line, save
from ..lean_reprove.proofs import commands
from ..lean_reprove.search import require
from .audit import ledger_for
from .programs import cases, path_for, read


def header():
    here = Path(__file__).parent
    prior = here.parent / "lean_reprove"
    text = (prior / "BaseLibrary.lean").read_text(encoding="utf8")
    for d, files in ((prior, ("Wire", "View", "Engine")), (here, ("Dispatch", "Confirm"))):
        for stem in files:
            src = (d / (stem + ".lean")).read_text(encoding="utf8")
            text += "\n" + "\n".join(s for s in src.splitlines() if not s.startswith("import ")) + "\n"
    return (
        text
        + """
open Dispatch
set_option maxHeartbeats 1000000
set_option maxRecDepth 8192
set_option Elab.async false

"""
    )


def create(root, split, verify=False):
    script = [header()]
    names = []
    index = []
    for i, p in enumerate(cases(root, split)):
        r = read(path_for(root, split, i))
        ledger_for(p, r)
        for path, v in r["checked"]:
            if v["status"] == "blocked":
                target = p["target"]
                require(
                    target in {"MonoidHom.mk.congr_simp", "OneHom.mk.congr_simp", "Quotient.lift.congr_simp"}
                )
                script.append(
                    f'run_cmd unless (← getEnv).contains `{target} do throwError "missing collision"\n'
                )
            if v["status"] != "solved":
                continue
            name = f"verified{len(names)}"
            out = {k: v[k] for k in ("status", "axioms", "used")}
            script.append(commands(p, path, name))
            names.append((name, p["target"], out))
            index.append({"number": i, "label": name, "target": p["target"], "path": path, "used": v["used"]})
    title = split.title() + "Proofs"
    save(root / (title + ".lean"), "".join(script))
    save(root / (title + ".jsonl"), "".join(line(d) + "\n" for d in index))
    if verify:
        lines = (root / (title + ".txt")).read_text(encoding="utf8").splitlines()
        require(len(lines) == 2 * len(names))
        for (n, t, out), s, a in zip(names, lines[::2], lines[1::2], strict=True):
            name, result = s.split(" ", 1)
            require(name == t and json.loads(result) == out)
            if out["axioms"]:
                start = f"'{n}' depends on axioms: ["
                require(a.startswith(start) and a.endswith("]"))
                require(sorted(a[len(start) : -1].split(", ")) == sorted(out["axioms"]))
            else:
                require(a == f"'{n}' does not depend on any axioms")
    print(split, len(names), "checked paths for", len({n for _, n, _ in names}), "statements")


if __name__ == "__main__":
    create(Path(sys.argv[1]), sys.argv[2], "check" in sys.argv[3:])

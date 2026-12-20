"""Generate a Lean module that reconstructs every distinct successful derivation."""

import json
import sys
from pathlib import Path

from .host import line, save
from .search import panel, require
from .service import MODES

HEAD = """import BaseLibrary
import Engine
open Lean Elab Command Reprove
set_option maxHeartbeats 1000000
set_option maxRecDepth 8192
set_option Elab.async false

-- The environment lacks the target modules. Each command declares the reconstructed
-- theorem at the exported type, with a new name that is ineligible for retrieval.
private def replay (text : String) (n : Name) : CommandElabM Unit := do
  let .ok (p,actions) := (Json.parse text).bind (fromJson? (α := Problem × Array Action))
    | throwError "bad certificate"
  let out ← liftTermElabM (build p actions n)
  unless (out.getObjValAs? String "status") == .ok "solved" do
    throwError "unclosed goal"
  logInfo m!"{p.target} {out.compress}"

"""


def distinct(p, record):
    require(record["origin"] == p["origin"] and record["name"] == p["target"])
    ledger = {line(k): r for k, r in record["checked"]}
    require(len(ledger) == len(record["checked"]))
    wins = []
    for name in MODES:
        proof = record["policies"][name]["winner"]
        if proof is not None:
            require(ledger[line(proof)]["status"] == "solved")
    for path, r in record["checked"]:
        if r["status"] == "solved":
            wins.append((path, r))
    return wins


def commands(p, path, name):
    encoded = line([p, [{"method": k, "lemmaName": n} for k, n in path]])
    # Only the closed data literal is interpolated. Lean parses its JSON as data.
    literal = json.dumps(encoded, ensure_ascii=False)
    return f"run_cmd replay {literal} {chr(96)}{name}\n#print axioms {name}\n\n"


def create(root, verify=False):
    script = [HEAD]
    expected = []
    n = 0
    for i, p in enumerate(panel(root)):
        row = json.loads((root / "cases" / f"{i:03d}.json").read_text(encoding="utf8"))
        for path, r in distinct(p, row):
            label = f"reproof{n}"
            script.append(commands(p, path, label))
            expected.extend([p["target"] + " " + line(r), label])
            n += 1
    save(root / "Reproofs.lean", "".join(script))
    if verify:
        lines = (root / "Reproofs.txt").read_text(encoding="utf8").splitlines()
        for j, (e, s) in enumerate(zip(expected, lines, strict=True)):
            if j % 2 == 0:
                target, result = e.split(" ", 1)
                a, b = s.split(" ", 1)
                require(a == target and json.loads(result) == json.loads(b))
            else:
                require(
                    s.startswith(f"'{e}' depends on axioms: [") or s == f"'{e}' does not depend on any axioms"
                )
    print(n, "distinct successful scripts")


if __name__ == "__main__":
    create(Path(sys.argv[1]), "check" in sys.argv[2:])

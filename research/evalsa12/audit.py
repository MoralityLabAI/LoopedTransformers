"""Reject Lean axioms beyond standard foundations, missing certificates, and source holes."""
import json
import re
import sys
from pathlib import Path

mode, log = sys.argv[1:3]
text = Path(log).read_text()
matches = re.findall(r"'([^']+)' (?:depends on axioms:\s*\[([^\]]*)\]|does not depend on any axioms)", text)
names = {name for name, _ in matches}
allowed = {"propext", "Classical.choice", "Quot.sound"}
for name, axioms in matches:
    unknown = {a.strip() for a in axioms.split(",") if a.strip()} - allowed
    if unknown:
        raise SystemExit(f"{name}: unexpected axioms {unknown}")
if mode == "abstract":
    expected = {"EVALSA12." + n for n in (
        "transfer_on_columns", "accumulate_transfer", "basis_transfer",
        "tree_correct", "root_correct", "cut_cardinality", "pow_two_strict",
        "cut_width", "basis_optimal", "basis_achievable")}
elif mode == "concrete":
    manifest = json.loads(Path("generated/manifest.json").read_text())
    expected = {"EVALSAReplay." + r["theorem"] for r in manifest["receipts"]}
else:
    raise SystemExit("unknown audit mode")
if names != expected or len(matches) != len(expected):
    raise SystemExit(f"certificate inventory mismatch: missing {expected-names}, extra {names-expected}, records={len(matches)}")
if re.search(r"\b(sorryAx|Lean\.ofReduceBool)\b", text):
    raise SystemExit("forbidden axiom")
print(f"PASS {mode}: {len(expected)} named theorems, only standard foundational axioms")

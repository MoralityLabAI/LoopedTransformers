"""Unspent Lean source files at the pinned commit, by top-level pool, with theorem counts.

Touched = 69-file spent inventory + SInt + every file in the OLR-08A registry (all roles) + the
OLR-08A declared fresh roster + the campaign 1 registry (all roles) + both campaign 2 rosters.
Theorem count = lines declaring a theorem or lemma (a rough proxy for selectable roots).
"""
import ast
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

src, inv_p, a08_p, run08_p, c1_reg_p, c2_dir = map(Path, sys.argv[1:7])
inv = json.loads(inv_p.read_text(encoding="utf-8"))
touched = set(inv["spent_files"]) | set(inv["reserved_files"])
touched |= {r["file"] for r in json.loads(a08_p.read_text(encoding="utf-8"))}
tree = ast.parse(run08_p.read_text(encoding="utf-8"))
fresh = next(ast.literal_eval(n.value) for n in tree.body
             if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "FRESH")
touched |= {f"src/Init/Data/{f}/{n}.lean" for fams in fresh.values() for f, ns in fams.items() for n in ns}
touched |= {r["file"] for r in json.loads(c1_reg_p.read_text(encoding="utf-8"))}
for name in ("calibration_roster.json", "calibration_roster_amended.json"):
    touched |= set(json.loads((c2_dir / name).read_text(encoding="utf-8")))
thm = re.compile(r"^\s*(@\[[^\]]*\]\s*)?((private|protected|nonrec)\s+)*(theorem|lemma)\s", re.M)
pools = defaultdict(list)
for p in sorted(src.glob("src/**/*.lean")):
    rel = p.relative_to(src).as_posix()
    parts = rel.split("/")
    pool = "/".join(parts[1:3]) if parts[1] == "Init" else parts[1]
    if rel in touched or "SInt" in parts or rel.endswith("SInt.lean"):
        continue
    n = len(thm.findall(p.read_text(encoding="utf-8", errors="replace")))
    pools[pool].append((n, rel))
print(f"touched files: {len(touched)}")
print(f"{'pool':24s} {'files':>6s} {'>=10 thms':>10s} {'>=30 thms':>10s} {'theorems':>9s}")
rows = sorted(pools.items(), key=lambda kv: -sum(n for n, _ in kv[1]))
for pool, fs in rows[:18]:
    print(f"{pool:24s} {len(fs):6d} {sum(n >= 10 for n, _ in fs):10d} {sum(n >= 30 for n, _ in fs):10d} {sum(n for n, _ in fs):9d}")
init_data = pools.get("Init/Data", [])
print("\nunspent src/Init/Data files with >=10 theorems:", sorted((n, f) for n, f in init_data if n >= 10)[::-1][:20])
std = [x for k, v in pools.items() if k == "Std" for x in v]
print("\ntop unspent src/Std files:", sorted(std, reverse=True)[:12])

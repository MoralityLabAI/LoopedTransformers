"""Campaign 2 (PR 399) counterparts of the OLR-09 review's archive checks. Read-only.

Input: the committed run archive results/olr08b_pr399/cal/olr08b-cal_AUDIT.zip (or the unpacked
run directory). Every search checkpoint is verified against its .sha256 seal before use.

1. Reachability bounds: certified lower bound L from the union of every replay-certified closure
   in all 15 specs; exhaustion upper bound from roots whose search exhausted its finite action
   space and that no spec solved; the review's G1b quantity L/n - F(S2, 300).
2. Duplicate (state, tactic) steps across the queues of one shared-budget episode. Lean is
   deterministic, so a state is identified by the tactic path from the root.

Usage: python -I check_campaign2.py <olr08b-cal_AUDIT.zip or run dir>
"""
import hashlib
import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

src = Path(sys.argv[1])


def entries():
    """Yield (spec, name, bytes, seal) for every search checkpoint."""
    if src.is_dir():
        for p in sorted(src.glob("*_b*_m*_d*_w*/*.json")):
            yield p.parent.name, p.name, p.read_bytes(), p.with_suffix(".sha256").read_text().strip()
        return
    with zipfile.ZipFile(src) as z:
        names = set(z.namelist())
        for n in sorted(names):
            parts = n.split("/")
            if len(parts) == 3 and parts[0] == "run" and "_b" in parts[1] and parts[2].endswith(".json"):
                seal = n[:-5] + ".sha256"
                yield parts[1], parts[2], z.read(n), z.read(seal).decode().strip()


rows = defaultdict(dict)
for spec, name, raw, seal in entries():
    if hashlib.sha256(raw).hexdigest() != seal:
        raise SystemExit(f"seal mismatch {spec}/{name}")
    r = json.loads(raw)
    rows[spec][r["id"]] = r
specs = sorted(rows)
ids = set(rows[specs[0]])
assert all(set(v) == ids for v in rows.values()), "unpaired specs"
n = len(ids)
if src.is_file():
    print(f"archive sha256 {hashlib.sha256(src.read_bytes()).hexdigest()}")


def fate(r):
    if r["solved"]:
        return "solved"
    m = r["meter"]
    lim = m["limits"]
    if m["steps"] >= lim[0]:
        return "censored_steps"
    if m["rpcs"] >= lim[1]:
        return "censored_rpcs"
    if m["hb_raw"] >= lim[2]:
        return "censored_hb"
    return "exhausted"


print(f"== 1. Reachability bounds on {n} hard roots, {len(specs)} specs (all seals verified)")
for s in specs:
    print(f"   {s:24s} {dict(Counter(fate(r) for r in rows[s].values()))}")
solved_any = {k for s in specs for k, r in rows[s].items() if r["solved"]}
exhausted = {k for s in specs for k, r in rows[s].items() if fate(r) == "exhausted"}
upper = n - len(exhausted - solved_any)
s2 = sum(r["solved"] for r in rows["s2_b300_m0_d3_w0"].values())
print(f"   certified lower bound  L = {len(solved_any)}/{n} = {len(solved_any)/n:.2%}")
print(f"   exhaustion upper bound U = {upper}/{n} = {upper/n:.2%} ({len(exhausted)} roots exhausted in some spec)")
print(f"   G1b = L/n - F(S2, 300) = {len(solved_any)/n:.2%} - {s2/n:.2%} = {(len(solved_any)-s2)/n*100:+.2f} pp")
print(f"   oracle-ordering headroom over S2@300: between {(len(solved_any)-s2)/n*100:+.2f} pp "
      f"and {(upper-s2)/n*100:+.2f} pp")
only = Counter()
for k in solved_any:
    who = [s for s in specs if rows[s][k]["solved"]]
    if len(who) == 1:
        only[who[0]] += 1
print(f"   roots solved by exactly one spec: {dict(only)}")

print("\n== 2. Duplicated (state, tactic) steps across queues of one episode")
print(f"   {'spec':24s} {'steps':>7s} {'duplicate':>9s} {'share':>6s}")
for s in specs:
    total = dup = 0
    for r in rows[s].values():
        queues = r["queues"]
        pos = {a: 0 for a in queues}
        paths = {a: [] for a in queues}
        seen = set()
        for a in r["schedule"]:
            e = queues[a][pos[a]]
            pos[a] += 1
            parent = paths[a][e["parent_events"][-1]] if e["parent_events"] else ()
            key = (*parent, e["tactic"])
            paths[a].append(key)
            total += 1
            dup += key in seen
            seen.add(key)
        assert all(pos[a] == len(queues[a]) for a in queues), "schedule does not cover every event"
    print(f"   {s:24s} {total:7d} {dup:9d} {dup/max(1,total):6.1%}")

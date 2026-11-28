#!/usr/bin/env python3
"""OLR-09 check A-archive: what the campaign 1 audit archive says about
(1) the validity conditions of the four exhaustion certificates,
(2) states that are dead by the crude obligation-count bound, and
(3) duplicated (state, tactic) work across the queues of shared-budget arms.

Reads ONLY the calibration directories (cal_*) of the OLR-08B audit archive.
That cohort is spent. No evaluation outcome exists in the archive and none is read.

Usage:  python3 -I a_audit_archive.py <olr08b-full_AUDIT.zip>
"""
from __future__ import annotations

import collections
import hashlib
import json
import sys
import zipfile

DEPTH = 3  # run08.DEPTH at blob 5bcf3a518eeb


def rows(z: zipfile.ZipFile, stage: str):
    for n in sorted(z.namelist()):
        if n.startswith(stage + "/") and n.endswith(".json"):
            yield json.loads(z.read(n))


def exhaustion_report(z: zipfile.ZipFile) -> None:
    print("== 1. Exhaustion certificates: validity conditions E1 (no premise timeout) and E2 (no resource-truncated step)")
    for stage in sorted({n.split("/")[0] for n in z.namelist() if n.startswith("cal_")}):
        for r in rows(z, stage):
            if r["fate"] != "exhausted_finite_action_space":
                continue
            prem_fail = sum(1 for j in r["meter"]["rpc_journal"] if j["op"] == "premises" and j["ok"] is not True)
            ev = [e for q in r["queues"] for e in q["events"]]
            resource = sum(1 for e in ev if e.get("error_category") == "resource")
            cats = collections.Counter(e.get("error_category", "?").split(":")[0] for e in ev)
            print(
                f"  {stage:26s} {r['decl'][:44]:44s} steps={r['steps']:5d} "
                f"premise_timeouts={prem_fail} resource_truncated_steps={resource} "
                f"clean={'YES' if prem_fail == 0 and resource == 0 else 'NO'}"
            )
            print(f"      categories: {dict(sorted(cats.items()))}")


def dead_state_report(z: zipfile.ZipFile) -> None:
    print("\n== 2. States dead by the crude obligation-count bound (ngoals > remaining depth)")
    print("   A child created at depth d+1 has DEPTH-(d+1) steps left. With independent goals it needs >= ngoals steps.")
    print(f"   {'stage':26s} {'steps':>8s} {'children':>9s} {'dead':>7s} {'dead%':>6s} {'steps in dead subtrees':>22s} {'share':>6s}")
    for stage in sorted({n.split("/")[0] for n in z.namelist() if n.startswith("cal_")}):
        steps = children = dead = wasted = 0
        for r in rows(z, stage):
            for q in r["queues"]:
                ev = q["events"]
                dead_ids = set()
                for i, e in enumerate(ev):
                    steps += 1
                    if e["ok"] and isinstance(e.get("ngoals"), int) and e["ngoals"] > 0 and e["depth"] + 1 < DEPTH:
                        children += 1
                        if e["ngoals"] > DEPTH - (e["depth"] + 1):
                            dead += 1
                            dead_ids.add(i)
                wasted += sum(1 for e in ev if dead_ids.intersection(e["parent_events"]))
        print(
            f"   {stage:26s} {steps:8d} {children:9d} {dead:7d} {100*dead/max(1,children):5.1f}% "
            f"{wasted:22d} {100*wasted/max(1,steps):5.1f}%"
        )


def duplicate_report(z: zipfile.ZipFile) -> None:
    print("\n== 3. Duplicated (state, tactic) steps across queues of one episode")
    print("   The system is deterministic, so a state is identified by the tactic path that reached it.")
    print(f"   {'stage':26s} {'steps':>8s} {'distinct':>9s} {'duplicate':>10s} {'share':>6s}")
    for stage in sorted({n.split("/")[0] for n in z.namelist() if n.startswith("cal_")}):
        total = distinct = 0
        for r in rows(z, stage):
            seen = set()
            for q in r["queues"]:
                ev = q["events"]
                for e in ev:
                    path = tuple(ev[i]["tactic"] for i in e["parent_events"])
                    seen.add((path, e["tactic"]))
                    total += 1
            distinct += len(seen)
        print(f"   {stage:26s} {total:8d} {distinct:9d} {total-distinct:10d} {100*(total-distinct)/max(1,total):5.1f}%")


def fate_report(z: zipfile.ZipFile) -> None:
    print("\n== 4. Fates and reachability bounds on the 214-root cohort")
    solved_any: dict[str, bool] = collections.defaultdict(bool)
    exhausted_any: dict[str, bool] = collections.defaultdict(bool)
    n = 0
    for stage in sorted({nm.split("/")[0] for nm in z.namelist() if nm.startswith("cal_")}):
        fates = collections.Counter()
        for r in rows(z, stage):
            fates[r["fate"]] += 1
            solved_any[r["id"]] |= bool(r["solved"])
            # an exhaustion certificate is only about the depth-3 system; all cal_* arms use DEPTH = 3
            exhausted_any[r["id"]] |= r["fate"] == "exhausted_finite_action_space"
        n = max(n, sum(fates.values()))
        print(f"   {stage:26s} {dict(sorted(fates.items()))}")
    lo = sum(solved_any.values())
    ex = sum(1 for k, v in exhausted_any.items() if v and not solved_any[k])
    print(f"   certified lower bound  L = {lo}/{n} = {100*lo/n:.2f}%  (union of all replay-certified closures, every arm and budget)")
    print(f"   exhaustion upper bound U = {n-ex}/{n} = {100*(n-ex)/n:.2f}%  ({ex} roots exhausted in some arm and solved in none)")
    both = [k for k, v in exhausted_any.items() if v and solved_any[k]]
    print(f"   roots exhausted in one arm AND solved in another (would refute a certificate): {len(both)}")


def main() -> None:
    path = sys.argv[1]
    print("archive sha256", hashlib.sha256(open(path, "rb").read()).hexdigest())
    with zipfile.ZipFile(path) as z:
        exhaustion_report(z)
        dead_state_report(z)
        duplicate_report(z)
        fate_report(z)


if __name__ == "__main__":
    main()

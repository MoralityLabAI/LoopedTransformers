"""Relate saved premise references to the actual MCP packets and executed steps."""

import argparse
from collections import Counter
from pathlib import Path

from lcgrt_v3.lean_guidance.library import IDENT
from lcgrt_v3.lean_guidance.trial import freeze
from lcgrt_v3.lean_mesh.audit import check, read

from .trial import MODES


def compare(run, offline):
    gold = read(offline / "references.json")
    summary = read(run / "summary.json")
    keys = [item["key"] for item in read(run / "plan.json")["tasks"]]
    indexed = {(r["task"], r["mode"]): r for r in summary}
    check(len(summary) == len(indexed) == len(keys) * 2, "Incomplete trial")
    totals = {m: Counter() for m in MODES}
    counts = Counter()
    records = []
    for k in keys:
        policies = {}
        for m in MODES:
            row = read(run / f"{k}-{m}.json")
            check(row["accepted"] == indexed[k, m]["accepted"], "Unpaired result")
            queries = row.get("queries", [])
            packets = [q["packet"] for q in queries if "packet" in q]
            refs = set(gold[k])
            root = {e["name"] for e in packets[0] if e["source"].startswith("Mathlib.")} if packets else set()
            seen = {e["name"] for p in packets for e in p if e["source"].startswith("Mathlib.")}
            typed = {
                e["name"]
                for p in packets
                for e in p
                if e["source"].startswith("Mathlib.") and "signature" in e
            }
            tried = {n for n in seen if any(n in IDENT.findall(s["tactic"]) for s in row.get("steps", []))}
            chosen = [q.get("script", []) for q in queries if "usage" in q]
            totals[m].update(
                tasks=1,
                references=len(refs),
                references_on_loaded=len(refs) if packets else 0,
                root_hits=len(refs & root),
                any_hits=len(refs & seen),
                typed_hits=len(refs & typed),
                used_names=len(tried),
                nonempty_scripts=sum(bool(s) for s in chosen),
                hit_tasks=int(bool(refs & seen)),
                loaded=int(bool(packets)),
            )
            records.append(
                {
                    "task": k,
                    "mode": m,
                    "root": sorted(root & refs),
                    "any": sorted(seen & refs),
                    "printed": sorted(typed & refs),
                    "attempted": sorted(tried),
                }
            )
            if packets:
                policies[m] = (packets[0], chosen, [s["tactic"] for s in row["steps"]])
        if len(policies) == 2:
            a, b = policies.values()
            counts.update(
                paired_loads=1,
                changed_packet=int(a[0] != b[0]),
                changed_script=int(a[1] != b[1]),
                changed_tactics=int(a[2] != b[2]),
            )
    result = {"by_policy": totals, "pairs": counts, "records": records}
    freeze(run / "diagnostics.json", result)
    print(totals, counts)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("offline", type=Path)
    compare(**vars(parser.parse_args()))

"""Post-run coverage of qualified Mathlib names. No reference text goes to search."""

import argparse
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from lcgrt_v3.lean_mesh.audit import check, read
from lcgrt_v3.lean_mesh.context import rs

from . import library
from .split import problems
from .trial import MODES, freeze


def diagnostics(folder, run, sources):
    queries = problems(folder / "fresh/queries.json")
    check(len(read(run / "summary.json")) == len(queries) * len(MODES), "Complete the live trial first")
    names = SimpleNamespace(index={name for name, _, _ in library.entries(folder / "geometry.jsonl")})
    source = read(sources)
    records = []
    totals = {mode: Counter() for mode in MODES}
    for key, p in queries.items():
        matches = [
            t for t in rs.extract_tactic_theorems_from_source(p.path, source[p.path]) if t.task_id == key
        ]
        check(len(matches) == 1 and matches[0].prefix_code == p.prefix, "Changed source")
        relevant = library.references(names, matches[0].ground_truth_tactics)
        for mode in MODES:
            record = read(run / f"{key}-{mode}.json")
            packets = [q["packet"] for q in record.get("queries", []) if "packet" in q]
            choices = [
                {e["name"] for e in packet if e["source"].startswith("Mathlib.")} for packet in packets
            ]
            first = choices[0] if choices else set()
            all_names = set().union(*choices)
            first_hit = relevant & first
            any_hit = relevant & all_names
            totals[mode].update(
                tasks=1,
                eligible=int(bool(relevant)),
                references=len(relevant),
                at_root=len(first_hit),
                any_step=len(any_hit),
                hit_tasks=int(bool(any_hit)),
                names_at_root=len(first),
            )
            records.append(
                {
                    "key": key,
                    "mode": mode,
                    "references": sorted(relevant),
                    "at_root": sorted(first_hit),
                    "any_step": sorted(any_hit),
                }
            )
    freeze(run / "coverage.json", {"totals": totals, "records": records})
    print(json.dumps(totals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("folder", "run", "sources"):
        parser.add_argument(name, type=Path)
    diagnostics(**vars(parser.parse_args()))

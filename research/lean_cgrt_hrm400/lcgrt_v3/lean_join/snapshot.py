"""Take a reproducible prefix of the append-only compiler log."""

import argparse
import json
from pathlib import Path

from lcgrt_v3.lean_focus.kernel import digest, write
from lcgrt_v3.lean_router.split import read

from .screen import check, ordered, source


def select(root):
    out = root / "join"
    seen = set()
    tasks = []
    with (out / "screen.jsonl").open("rb") as f:
        for t in ordered(read(out / "pool.json")):
            if t["module"] in seen:
                continue
            line = f.readline()
            if not line.endswith(b"\n"):
                break
            r = json.loads(line)
            src = source(t, "refine ⟨?w, ?left, ?right⟩\nrecordTargets")
            if t["key"] != r["key"] or r["source"] != digest(src) or check(r["result"]) != r["formed"]:
                raise ValueError("Inconsistent screen")
            if r["formed"]:
                seen.add(t["module"])
                tasks.append(
                    {
                        "key": t["key"],
                        "module": t["module"],
                        "header": t["header"],
                        "goals": r["result"]["targets"],
                    }
                )
    return tasks


def snapshot(root, n, verify=False):
    filename = {120: "train.json", 180: "panel.json"}[n]
    tasks = select(root)
    if len(tasks) < n:
        raise ValueError(f"Only {len(tasks)} formed")
    out = root / "join" / filename
    if not verify:
        write(out, tasks[:n])
    if read(out) != tasks[:n]:
        raise ValueError("Changed snapshot")
    print(n, "formed", digest(tasks[:n]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("n", type=int)
    ap.add_argument("--verify", action="store_true")
    snapshot(**vars(ap.parse_args()))

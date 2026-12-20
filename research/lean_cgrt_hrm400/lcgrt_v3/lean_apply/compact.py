"""Match the reduced MCP response to the already compiled one-support script, byte for byte."""

import argparse
import json
from pathlib import Path


def lines(f):
    return [json.loads(s) for s in f.read_bytes().splitlines()]


def read(f):
    return json.loads(f.read_bytes())


def verify(folder):
    full = folder / "join"
    small = folder / "small"
    ablated = folder / "ablation"
    original = {x["packet"]["key"]: x["packet"] for x in read(full / "received.json")}
    records = read(small / "received.json")
    if not records:
        raise ValueError("Missing compact trials")
    before = after = 0
    for rec, job, control, trial in zip(
        records,
        lines(small / "jobs.jsonl"),
        lines(ablated / "jobs.jsonl"),
        read(ablated / "results.json"),
        strict=True,
    ):
        k = trial["key"]
        packet = rec["packet"]
        result = trial["programs"][1]
        if (
            result["worker"] != "first"
            or not result["passed"]
            or job["context"] != control["context"]
            or job["attempts"][0] != control["attempts"][1]
            or job["reduced"] is not None
            or rec["schedule"]["key"] != k
            or rec["schedule"]["schedules"]["joined"][0] != result["sha256"]
        ):
            raise ValueError("Compact script or context differs from the successful first-hint trial")
        if packet["key"] != k or packet["packet"] != original[k]["packet"][:2] or len(packet["packet"]) != 2:
            raise ValueError("Changed evidence")
        for x in (original[k], packet):
            n = len(json.dumps(x["packet"], ensure_ascii=False, separators=(",", ":")).encode())
            if n != x["evidence_bytes"] or n > 800:
                raise ValueError("Incorrect byte count")
        before += original[k]["evidence_bytes"]
        after += packet["evidence_bytes"]
        print(trial["name"], original[k]["evidence_bytes"], packet["evidence_bytes"])
    print("total", before, after)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    verify(ap.parse_args().folder)

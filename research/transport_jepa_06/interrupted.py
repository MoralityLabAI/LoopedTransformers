"""Export only diagnostic records of the four interrupted fits, without weights."""

import sys
from pathlib import Path

import torch

import analyse as a

if __name__ == "__main__":
    data = {}
    for path in Path(sys.argv[1]).glob("288-*.pt"):
        if int(path.name.split("-")[1]) < 729:
            continue
        state = torch.load(path, map_location="cpu", weights_only=True)
        s, w, arm, *_ = state["key"]
        data[s, arm] = {
            "seed": s,
            "width": w,
            "arm": arm,
            "complete": False,
            "rows": state["rows"],
        }
        print(s, arm, state["rows"][-1]["step"])
    a.bundle(data, Path("evidence/interrupted.jsonl.gz"))

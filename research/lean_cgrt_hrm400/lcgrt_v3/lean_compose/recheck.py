"""Recompile each complete witness in a fresh Lean process in a trusted Lake environment."""

import argparse
import json
import sys
from pathlib import Path

if __package__:
    from ..lean_router.standalone import verify
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lean_router"))
    from standalone import verify


def recheck(proofs, out):
    sources = sorted(proofs.glob("*.lean"))
    if not sources:
        raise ValueError("No proofs")
    with out.open("x", encoding="utf8", newline="\n") as stream:
        for path in sources:
            result = verify(path)
            print(json.dumps(result), file=stream, flush=True)
            print(path.name, flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("proofs", type=Path)
    a.add_argument("out", type=Path)
    recheck(**vars(a.parse_args()))

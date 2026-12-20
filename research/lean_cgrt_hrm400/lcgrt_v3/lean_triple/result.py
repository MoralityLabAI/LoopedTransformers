"""Build a standalone Mathlib proof using the original ordered worker selection."""

import json
import sys
from pathlib import Path

from .base import base
from .lower import lower
from .sharp import render


def statement(case):
    src = Path(__file__).with_name("Result.lean.in").read_text(encoding="utf8")
    return src.replace("@START@", str(case[-1]))


def assemble(case, record):
    parts = [base(), render(case), lower(record), statement(case)]
    return "\n\n".join(part.rstrip() for part in parts) + "\n"


if __name__ == "__main__":
    root = Path(sys.argv[1])
    case = json.loads((root / "example.json").read_text())
    record = json.loads((root / "attempt0.json").read_text())
    (root / "TripleResult.lean").write_bytes(
        ("import TripleSharp\nimport TripleLower\n\n" + statement(case)).encode()
    )
    (root / "LeanTriple.lean").write_bytes(assemble(case, record).encode())

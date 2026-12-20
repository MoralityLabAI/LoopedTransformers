"""Export trusted Desingularization development sources for host-side splitting."""

import argparse
import json
import re
from pathlib import Path

FILTER = re.compile(r"test_|ood_family|ordinary_test|20261204|arg-03|mirror|\.lake|crypt", re.IGNORECASE)
IMPORT = re.compile(r"^\s*import\s+([A-Za-z0-9_.]+)", re.MULTILINE)
BAD = re.compile(
    r"\b(?:axiom|sorry|admit|native_decide|elab|run_cmd|macro|unsafe|partial|extern)\b|#eval|#print"
)


def collect(project):
    root = project.resolve(strict=True)
    for f in sorted((root / "Desingularization").rglob("*.lean")):
        name = f.relative_to(root).as_posix()
        if not f.resolve().is_relative_to(root) or FILTER.search(name):
            continue
        source = f.read_text(encoding="utf8")
        deps = IMPORT.findall(source)
        if not deps or not all(m == "Mathlib" or m.startswith("Desingularization.") for m in deps):
            continue
        if BAD.search(source):
            continue
        yield name, source


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("project", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    files = dict(collect(args.project))
    if not files:
        raise ValueError("No eligible files")
    with args.destination.open("x", encoding="utf8") as out:
        json.dump(files, out, ensure_ascii=False)
    print(len(files), "modules")

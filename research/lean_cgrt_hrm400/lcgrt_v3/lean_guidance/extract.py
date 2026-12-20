"""Run in the Lean environment on a trusted Resolutions checkout. Export pure development leaves."""

import argparse
import json
import re
from pathlib import Path


def extract(project, out):
    root = project.resolve(strict=True)
    sources = {}
    for f in sorted((root / "Desingularization").rglob("*.lean")):
        name = f.relative_to(root).as_posix()
        if not f.resolve().is_relative_to(root) or re.search(
            r"test_|ood_family|ordinary_test|20261204|arg-03|mirror|\.lake|crypt", name, re.IGNORECASE
        ):
            continue
        s = f.read_text(encoding="utf8")
        imports = re.findall(r"^\s*import\s+([A-Za-z0-9_.]+)", s, re.MULTILINE)
        if not imports or any(m != "Mathlib" for m in imports):
            continue
        if re.search(
            r"\b(?:axiom|sorry|admit|native_decide|elab|run_cmd|macro|unsafe|partial|extern)\b|#eval|#print",
            s,
        ):
            continue
        sources[name] = s
    if not sources:
        raise ValueError("No compatible leaf modules")
    with out.open("x", encoding="utf8") as f:
        json.dump(sources, f)
    print(len(sources), "candidate modules")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("project", type=Path)
    parser.add_argument("out", type=Path)
    extract(**vars(parser.parse_args()))

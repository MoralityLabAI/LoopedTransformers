#!/usr/bin/env python3
"""Compile CATLOOP's Lean certificates and record their actual axiom closure."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

EXPECTED_VERSION = "4.34.1"
ALLOWED_FOUNDATIONS = {"propext", "Quot.sound"}
EXPECTED_THEOREMS = (
    "Catloop.Lens.compose_assoc",
    "Catloop.Lens.compose_identity",
    "Catloop.Lens.identity_compose",
    "Catloop.Lens.compose_reverse",
    "Catloop.transpose_twice",
    "Catloop.add_zero_int",
    "Catloop.zero_add_int",
    "Catloop.mul_one_int",
    "Catloop.one_mul_int",
    "Catloop.sumFin_zero",
    "Catloop.sumFin_delta",
    "Catloop.matrix_identity_right",
    "Catloop.matrix_add_zero_right",
    "Catloop.copy_pullback",
    "Catloop.input_cotangent",
    "Catloop.shared_gradient_sum",
    "Catloop.tangent_pullback_duality",
    "Catloop.run_add",
    "Catloop.replay_from_checkpoint",
    "Catloop.run_congr",
)


def verify(lean: str, timeout: int = 120) -> dict:
    """Fail closed on a missing compiler, unexpected version, or untrusted proof."""
    source = Path(__file__).with_name("Catloop.lean")
    source_text = source.read_text(encoding="utf-8")
    forbidden = re.search(
        r"\b(?:sorry|admit|native_decide|ofReduceBool)\b"
        r"|(?m:^\s*(?:axiom|unsafe)\b)",
        source_text,
    )
    if forbidden:
        raise ValueError(f"forbidden proof construct: {forbidden.group(0).strip()}")
    printed = tuple(re.findall(r"^#print axioms (\S+)$", source_text, re.MULTILINE))
    if printed != EXPECTED_THEOREMS:
        raise ValueError("the axiom-audit targets differ from the expected theorem list")
    version_run = subprocess.run(
        [lean, "--version"], text=True, capture_output=True, check=True, timeout=timeout
    )
    version = version_run.stdout.strip()
    if not re.search(r"\bversion " + re.escape(EXPECTED_VERSION) + r"\b", version):
        raise ValueError(f"expected Lean {EXPECTED_VERSION}; found {version}")
    with tempfile.TemporaryDirectory(prefix="catloop-lean-") as work:
        compiled = subprocess.run(
            [lean, "-o", str(Path(work) / "Catloop.olean"), source.name],
            cwd=source.parent,
            text=True,
            capture_output=True,
            timeout=timeout,
        )
    if compiled.returncode != 0:
        raise RuntimeError(compiled.stdout + compiled.stderr)
    if compiled.stderr.strip():
        raise RuntimeError(f"unexpected Lean diagnostics: {compiled.stderr}")
    entries = []
    pattern = re.compile(
        r"^'([^']+)' (?:does not depend on any axioms|depends on axioms: \[([^]]*)\])$"
    )
    for line in compiled.stdout.splitlines():
        match = pattern.fullmatch(line)
        if match is None:
            raise ValueError(f"unexpected Lean output: {line}")
        axioms = sorted(x.strip() for x in (match.group(2) or "").split(",") if x.strip())
        unknown = set(axioms) - ALLOWED_FOUNDATIONS
        if unknown:
            raise ValueError(f"unexpected axioms for {match.group(1)}: {sorted(unknown)}")
        entries.append({"theorem": match.group(1), "axioms": axioms})
    if tuple(row["theorem"] for row in entries) != EXPECTED_THEOREMS:
        raise ValueError("Lean did not return an axiom audit for every expected theorem")
    return {
        "schema_version": "catloop.lean_receipt.v1",
        "status": "passed",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "lean_version": version,
        "source": "research/catloop/lean/Catloop.lean",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "verification_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "theorem_count": len(entries),
        "custom_axioms": [],
        "allowed_foundations": sorted(ALLOWED_FOUNDATIONS),
        "theorems": entries,
        "scope": "Integer tangent algebra and matrices; typed lenses; deterministic replay.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", default="lean", help="Lean 4.34.1 executable")
    parser.add_argument("--output", type=Path, help="Optional JSON receipt path")
    args = parser.parse_args()
    receipt = verify(args.lean)
    encoded = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")


if __name__ == "__main__":
    main()

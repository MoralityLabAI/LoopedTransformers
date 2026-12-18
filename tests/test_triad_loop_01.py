"""Regression tests for TRIAD-LOOP-01 Track 1A 4-model LSA catalog and invariants."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "research" / "triad_loop_01") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "research" / "triad_loop_01"))

from lsa_four_model_catalog import (
    aleph_parameter_breakdown,
    basil_parameter_breakdown,
    build_four_model_catalog,
)


def test_exact_zero_residual_parameter_accounting() -> None:
    b = basil_parameter_breakdown()
    a = aleph_parameter_breakdown()
    assert b["unique_trainable_parameters"] == 1_000_251_648
    assert b["exact_residual"] == 0
    assert a["unique_trainable_parameters"] == 999_352_320
    assert a["exact_residual"] == 0


def test_four_model_catalog_all_verified() -> None:
    cat = build_four_model_catalog(weight_diff_path=None)
    assert set(cat["models"].keys()) == {"huginn_0125", "basil_1b", "basil_1b_tsd", "aleph_a_1b"}
    for name, entry in cat["models"].items():
        assert entry["complete"] is True, f"{name} extraction incomplete"
        assert len(entry["cells"]) == 8
        for ck, cell in entry["cells"].items():
            assert cell["status"] == "VERIFIED", f"{name}.{ck} not verified"
            assert cell["sha256"], f"{name}.{ck} missing sha256"
    assert cat["basil_partition_lattice_R4"]["untied_refines_basil"] is True
    assert cat["comparative_invariants"]["basil_1b_R4"]["executed_blocks"] == 29
    assert cat["comparative_invariants"]["huginn_0125_r32_k8"]["executed_blocks"] == 132
    assert cat["comparative_invariants"]["aleph_a_1b_R2"]["executed_blocks"] == 24


def test_triad_loop_01_receipts_and_manifest() -> None:
    import hashlib
    import json

    triad_dir = REPO_ROOT / "research" / "triad_loop_01"
    manifest = json.loads((triad_dir / "SHA256SUMS.json").read_text(encoding="utf-8"))
    for rel, expected in manifest["files"].items():
        actual = hashlib.sha256((triad_dir / rel).read_bytes()).hexdigest()
        assert actual == expected, f"Manifest hash mismatch for {rel}"
    for fname in (
        "basil_tsd_weight_diff.json",
        "bpd_coda_01_results.json",
        "basil_nested_grid.json",
        "commutators_comparison.json",
    ):
        data = json.loads((triad_dir / fname).read_text(encoding="utf-8"))
        exp = data.pop("sha256")
        act = hashlib.sha256(json.dumps(data, sort_keys=True).encode("utf-8")).hexdigest()
        assert act == exp, f"Embedded SHA-256 mismatch in {fname}"


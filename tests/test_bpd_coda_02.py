"""Regression tests for BPD-CODA-02 live XDNA2 NPU truncated-coda bridge receipts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CODA02_DIR = REPO_ROOT / "research" / "bpd_coda_02"


def test_bpd_coda_02_receipt_and_invariants() -> None:
    p = CODA02_DIR / "bpd_coda_02_results.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    exp = data.pop("sha256")
    act = hashlib.sha256(json.dumps(data, sort_keys=True).encode("utf-8")).hexdigest()
    assert act == exp
    assert data["schema"] == "bpd_coda_02.live_bridge_eval.v1"
    assert data["split"]["root_disjoint"] is True

    for tag in ("basil_1b", "basil_1b_tsd"):
        arms = {a["label"]: a for a in data["models"][tag]["arms"]}
        assert "FULL_D7" in arms
        # Ridge bridge slashes P0_KL by >10x vs raw truncation at D2
        assert arms["D2_bphi_split_dual"]["mean_p0_kl_vs_d7"] < 0.1 * arms["D2_raw"]["mean_p0_kl_vs_d7"]
        # CATLOOP-13 split_dual beats unified on Pass-1 KL at D2, D3, D5 for both models
        for k in (2, 3, 5):
            assert arms[f"D{k}_bphi_split_dual"]["mean_p1_kl_vs_d7"] < arms[f"D{k}_bphi_unified"]["mean_p1_kl_vs_d7"]
        # ker(P_head) loophole cosine > 0.97 with bridge vs < 0.40 raw at D2
        assert arms["D2_bphi_split_dual"]["mean_lat0_ker_cos_vs_d7"] > 0.97
        assert arms["D2_raw"]["mean_lat0_ker_cos_vs_d7"] < 0.40


def test_bpd_coda_02_sha256_manifest() -> None:
    manifest = json.loads((CODA02_DIR / "SHA256SUMS.json").read_text(encoding="utf-8"))
    for rel, expected in manifest["files"].items():
        actual = hashlib.sha256((CODA02_DIR / rel).read_bytes()).hexdigest()
        assert actual == expected, f"Manifest hash mismatch for {rel}"

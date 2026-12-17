"""Synthetic unit fixtures for root accounting and missing-evidence behavior."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

from prepare_evidence import prepare, primary_pairs


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.template = json.loads((Path(__file__).parent / "pilot.json").read_text())

    def test_repeated_cases_are_one_root_and_missing_shams_stay_empty(self):
        pairs = [
            {"case_id": "synthetic-a/clean", "root_id": "synthetic-a", "candidate_correct": 1, "control_correct": 0},
            {"case_id": "synthetic-a/corrupt", "root_id": "synthetic-a", "candidate_correct": 0, "control_correct": 0},
            {"case_id": "synthetic-b/clean", "root_id": "synthetic-b", "candidate_correct": 0, "control_correct": 1},
        ]
        pilot, audit = prepare(pairs, [], self.template)
        self.assertEqual((audit["n_units"], audit["n_cases"]), (2, 3))
        self.assertEqual(audit["observed_equal_root_mean"], "-1/4")
        self.assertEqual(pilot["pilot"][0]["paired_effect"], "1/2")
        self.assertEqual(pilot["pilot"][0]["sham_effects"], [])
        self.assertFalse(pilot["units_independent"])

    def test_empty_run_does_not_fabricate_observations(self):
        pilot, audit = prepare([], [], self.template)
        self.assertEqual(pilot["pilot"], [])
        self.assertIsNone(audit["observed_equal_root_mean"])

    def test_duplicate_case_rejected(self):
        row = {"case_id": "synthetic-a", "root_id": "synthetic-a", "candidate_correct": 1, "control_correct": 0}
        with self.assertRaisesRegex(ValueError, "Unique"):
            prepare([row, row], [], self.template)

    def test_patch_sham_cannot_calibrate_prefix_deletion(self):
        row = {"case_id": "synthetic-a", "root_id": "synthetic-a", "candidate_correct": 1, "control_correct": 0}
        sham = {"root_id": "synthetic-a", "sham_id": "s0", "paired_effect": "0",
                "dose_match_verified": True, "evidence_ref": "synthetic-fixture",
                "contrast_id": "donor_patch_k3"}
        with self.assertRaisesRegex(ValueError, "contrast_id"):
            prepare([row], [sham], self.template)

    def test_unverified_dose_cannot_calibrate_shams(self):
        row = {"case_id": "synthetic-a", "root_id": "synthetic-a", "candidate_correct": 1, "control_correct": 0}
        sham = {"root_id": "synthetic-a", "sham_id": "s0", "paired_effect": "0",
                "contrast_id": "coda3_vs_coda7", "dose_match_verified": False,
                "evidence_ref": "synthetic-fixture"}
        with self.assertRaisesRegex(ValueError, "Matched-dose"):
            prepare([row], [sham], self.template)

    def test_raw_extraction_keeps_both_sides_and_rejects_mismatched_noise(self):
        raw = [{"case_id": "synthetic-a/" + side, "root_id": "synthetic-a",
                "side": side, "arm": "prefix", "stage": stage,
                "noise_id": 10, "correct": int(stage == 3)}
               for side in ("clean", "corrupt") for stage in (3, 7)]
        self.assertEqual(len(primary_pairs(raw)), 2)
        raw[1]["noise_id"] = 11
        with self.assertRaisesRegex(ValueError, "noise_id"):
            primary_pairs(raw)


if __name__ == "__main__":
    unittest.main()

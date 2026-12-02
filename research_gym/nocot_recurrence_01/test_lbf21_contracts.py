"""Adversarial receipt-contract checks using disposable synthetic fixtures.

These tests validate audit behavior.  Fixture scores and mocked placements
carry no evidence about a model or about benchmark performance.
"""

import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    from . import lbf21
except ImportError:
    import lbf21


class ReceiptContractTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="lbf21-contract-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "fixture"
        lbf21.make_fixture(self.root, roots_per_domain=6)
        self.reg = lbf21.load_json(self.root / "registration.frozen.json")
        self.rows = lbf21.load_jsonl(self.root / "receipts.jsonl")

    def selected(self, **criteria):
        chosen = {
            "suite": "reasoning",
            "bank": "fixture_a",
            "arm": self.reg["primary"]["treatment"],
            "seed": self.reg["seeds"][0],
        }
        chosen.update(criteria)
        return [row for row in self.rows if all(row[k] == v for k, v in chosen.items())]

    def reseal(self):
        self.reg = lbf21.freeze_registration(self.reg)
        for row in self.rows:
            row["registration_sha256"] = self.reg["registration_sha256"]

    def rewrite_trace(self, row, **changes):
        path = self.root / row["loop_witness"]["path"]
        trace = lbf21.load_json(path)
        trace.update(changes)
        lbf21.write_json(path, trace)
        row["loop_witness"]["sha256"] = lbf21.file_digest(path)

    def sync_wire(self, row):
        wire = row.get("wire")
        usage = None
        if isinstance(wire, dict):
            usage = {
                key: wire[key]
                for key in ("prompt_tokens", "completion_tokens", "total_tokens")
                if key in wire
            }
            if "reasoning_tokens" in wire:
                usage["completion_tokens_details"] = {"reasoning_tokens": wire["reasoning_tokens"]}
        self.rewrite_trace(
            row,
            wire=wire,
            usage=usage,
            operational_status=row["operational_status"],
            finish_reason=row["finish_reason"],
        )

    def set_grade(self, row, correct):
        row["graded_correct"] = correct
        path = self.root / row["grader_receipt_path"]
        receipt = lbf21.load_json(path)
        receipt["graded_correct"] = correct
        lbf21.write_json(path, receipt)
        row["grader_receipt_sha256"] = lbf21.file_digest(path)

    def mark_reasoned(self, row):
        row["wire"]["reasoning_tokens"] = 1
        row["wire"]["total_tokens"] = 14
        self.sync_wire(row)

    def inspect(self, rows=None):
        return lbf21.inspect_rows(self.reg, self.rows if rows is None else rows, self.root)

    def analyze(self, rows=None):
        return lbf21.analyze(
            self.reg,
            self.rows if rows is None else rows,
            self.root,
            bootstrap_reps=100,
        )

    def test_fixture_origin_blocks_scientific_status_even_when_bounds_pass(self):
        for key in (
            "independent_roots_attested", "positive_control_passed", "two_clean_probe_draws",
            "native_parity_passed", "sham_calibrated", "collector_qualified",
            "inventory_membership_verified",
        ):
            self.reg[key] = True
        self.reseal()
        # Force the numerical gate open to test the independent origin gate.
        artificial_summary = {
            "cluster_count": 1000,
            "hoeffding": {"one_sided_lower": 0.5, "two_sided_interval": [-0.001, 0.001]},
        }
        with patch.object(lbf21, "paired_summary", return_value=artificial_summary):
            report, _ = self.analyze()
        self.assertTrue(report["gain_bound_passes"])
        self.assertTrue(report["equivalence_bound_passes"])
        self.assertEqual(report["evidence_status"], "qualification_only")
        self.assertIn("synthetic_fixture_qualification_only", report["provenance_blockers"])
        self.assertFalse(report["measured_reasoning_gain_supported"])
        self.assertFalse(report["reasoning_gain_with_equivalent_measured_knowledge_supported"])

    def test_fixture_cannot_be_resealed_as_a_sealed_readout(self):
        self.reg["sealed_readout"] = True
        with self.assertRaisesRegex(lbf21.ContractError, "public fixture cannot be a sealed readout"):
            lbf21.freeze_registration(self.reg)

    def test_duplicate_rows_are_rejected_before_counts_can_increase(self):
        with self.assertRaisesRegex(lbf21.ContractError, "duplicate item/arm/draw"):
            self.inspect([self.rows[0], copy.deepcopy(self.rows[0])])

    def test_missing_primary_receipt_blocks_the_result_and_preserves_its_slot(self):
        removed = self.selected()[0]
        remaining = [row for row in self.rows if row is not removed]
        report, _ = self.analyze(remaining)
        self.assertIn(list(lbf21.receipt_key(removed)), report["audit"]["missing_slots"])
        self.assertIn("incomplete_registered_matrix", report["provenance_blockers"])
        self.assertIn("incomplete_primary_pairs", report["provenance_blockers"])
        self.assertIn(
            [removed["bank"], removed["item_id"], removed["seed"]],
            report["unpaired_primary_slots"]["reasoning"],
        )
        self.assertFalse(report["measured_reasoning_gain_supported"])

    def test_model_and_prompt_identity_drift_are_rejected(self):
        for field in ("checkpoint_sha256", "runtime_sha256", "adapter_sha256", "prompt_sha256"):
            rows = copy.deepcopy(self.rows)
            rows[0][field] = lbf21.digest(["tampered identity", field])
            with self.subTest(field=field), self.assertRaisesRegex(lbf21.ContractError, "drift"):
                self.inspect(rows)

    def test_absent_usage_with_absent_wire_stays_blind(self):
        row = self.selected()[0]
        row["wire"] = None
        self.sync_wire(row)
        assessed, audit, _ = self.inspect()
        tested = next(r for r in assessed if lbf21.receipt_key(r) == lbf21.receipt_key(row))
        self.assertEqual(tested["verdict"], "blind")
        self.assertEqual(tested["floor_correct"], 0)
        self.assertEqual(audit["witness_counts"]["blind"], 1)
        report, _ = self.analyze()
        self.assertIn("incomplete_primary_pairs", report["provenance_blockers"])

    def test_normalized_wire_requires_the_original_usage_evidence(self):
        row = self.selected()[0]
        self.rewrite_trace(row, usage=None)
        with self.assertRaisesRegex(lbf21.ContractError, "usage evidence absent"):
            self.inspect()

    def test_absent_reasoning_counter_cannot_become_a_witnessed_zero(self):
        row = self.selected()[0]
        row["wire"].pop("reasoning_tokens")
        self.sync_wire(row)
        assessed, _, _ = self.inspect()
        tested = next(r for r in assessed if lbf21.receipt_key(r) == lbf21.receipt_key(row))
        self.assertEqual(tested["verdict"], "blind")

    def test_trace_bytes_must_match_the_committed_digest(self):
        row = self.selected()[0]
        path = self.root / row["loop_witness"]["path"]
        trace = lbf21.load_json(path)
        trace["latency_ms"] += 1
        lbf21.write_json(path, trace)
        with self.assertRaisesRegex(lbf21.ContractError, "loop trace hash mismatch"):
            self.inspect()

    def test_requested_depth_must_match_the_registered_arm(self):
        self.selected()[0]["requested_r"] = 99
        with self.assertRaisesRegex(lbf21.ContractError, "depth disagrees with arm"):
            self.inspect()

    def test_observed_depth_must_match_the_request_even_after_rehashing(self):
        row = self.selected()[0]
        self.rewrite_trace(row, visits_per_forward=[1])
        with self.assertRaisesRegex(lbf21.ContractError, "requested and executed recurrence disagree"):
            self.inspect()

    def test_every_generated_token_needs_its_own_forward_observation(self):
        row = self.selected()[0]
        row["wire"]["completion_tokens"] = 3
        row["wire"]["total_tokens"] = 15
        self.sync_wire(row)
        # The existing one-token visit trace and 'all observed' flag remain.
        with self.assertRaisesRegex(lbf21.ContractError, "does not cover each generated token"):
            self.inspect()

    def test_explicitly_incomplete_token_trace_is_rejected(self):
        row = self.selected()[0]
        self.rewrite_trace(row, all_generated_tokens_observed=False)
        with self.assertRaisesRegex(lbf21.ContractError, "incomplete token observation"):
            self.inspect()

    def test_a_fabricated_grade_boolean_cannot_replace_the_grader_receipt(self):
        row = self.selected()[0]
        row["graded_correct"] = not row["graded_correct"]
        with self.assertRaisesRegex(lbf21.ContractError, "grader receipt disagrees: graded_correct"):
            self.inspect()

    def test_a101_excludes_the_entire_bad_draw_while_preserving_the_clean_draw(self):
        affected = self.selected()
        for row in affected[:2]:
            self.mark_reasoned(row)
        assessed, audit, excluded = self.inspect()
        bad_key = ("reasoning", "fixture_a", self.reg["primary"]["treatment"], 151)
        good_key = (*bad_key[:-1], 163)
        self.assertIn(bad_key, excluded)
        self.assertNotIn(good_key, excluded)
        cell = next(c for c in audit["cells"] if (c["suite"], c["bank"], c["arm"], c["seed"]) == bad_key)
        self.assertEqual(cell["measured"], 6)
        self.assertEqual(cell["nonvalid_union"], 2)
        self.assertTrue(cell["a101_excluded"])
        # All six rows in that cell lose eligibility, including clean rows.
        report, exported = self.analyze()
        self.assertEqual(len(report["unpaired_primary_slots"]["reasoning"]), 6)
        clean_draw = [r for r in exported["reasoning"] if r["case_id"].startswith("fixture_a:")]
        self.assertEqual(len(clean_draw), 6)
        self.assertTrue(all(r["case_id"].endswith(":163") for r in clean_draw))
        self.assertEqual(len(assessed), len(self.rows))

    def test_reasoned_answer_below_a101_threshold_counts_as_wrong(self):
        row = self.selected()[0]
        self.set_grade(row, True)
        self.mark_reasoned(row)
        assessed, _, excluded = self.inspect()
        key = (row["suite"], row["bank"], row["arm"], row["seed"])
        self.assertNotIn(key, excluded)  # One of six is below the 20% limit.
        tested = next(r for r in assessed if lbf21.receipt_key(r) == lbf21.receipt_key(row))
        self.assertTrue(tested["graded_correct"])
        self.assertEqual(tested["verdict"], "reasoned")
        self.assertEqual(tested["floor_correct"], 0)
        report, exported = self.analyze()
        self.assertEqual(report["unpaired_primary_slots"]["reasoning"], [])
        case_id = f"{row['bank']}:{row['item_id']}:{row['seed']}"
        exported_case = next(r for r in exported["reasoning"] if r["case_id"] == case_id)
        self.assertEqual(exported_case["candidate_correct"], 0)

    def test_empty_truncated_and_transport_failures_remain_missing(self):
        original = self.selected()[0]
        for status, finish in (("empty", "stop"), ("truncated", "length"), ("transport_error", "error")):
            rows = copy.deepcopy(self.rows)
            row = next(r for r in rows if lbf21.receipt_key(r) == lbf21.receipt_key(original))
            row["operational_status"], row["finish_reason"] = status, finish
            self.sync_wire(row)
            with self.subTest(status=status):
                assessed, _, _ = self.inspect(rows)
                tested = next(r for r in assessed if lbf21.receipt_key(r) == lbf21.receipt_key(row))
                self.assertEqual(tested["verdict"], "missing")
                report, _ = self.analyze(rows)
                self.assertIn("incomplete_primary_pairs", report["provenance_blockers"])

    def test_item_ids_are_namespaced_by_suite_and_source_bank(self):
        same_id = [i for i in self.reg["inventory"] if i["suite"] == "reasoning" and i["item_id"] == "0"]
        self.assertEqual({i["bank"] for i in same_id}, {"fixture_a", "fixture_b"})
        assessed, audit, _ = self.inspect()
        self.assertEqual(len(assessed), len(self.rows))
        self.assertEqual(audit["missing_slots"], [])

    def test_duplicate_identity_within_one_source_bank_is_rejected(self):
        self.reg["inventory"].append(copy.deepcopy(self.reg["inventory"][0]))
        with self.assertRaisesRegex(lbf21.ContractError, "duplicate source-bank item"):
            lbf21.freeze_registration(self.reg)

    def test_placement_retains_every_rung_for_each_item(self):
        # Mock only the upstream numerical placer.  The receipt checks still run.
        chosen_items = [next(i for i in self.reg["inventory"] if i["suite"] == suite) for suite in sorted(lbf21.SUITES)]
        chosen_keys = {lbf21.item_key(i) for i in chosen_items}
        self.reg["inventory"] = chosen_items
        self.reg["arms"] = {"r1": 1, "r3": 3}
        self.reg["seeds"] = [151]
        self.reg["data_kind"] = "external_benchmark"
        self.rows = [r for r in self.rows if lbf21.item_key(r) in chosen_keys and r["arm"] in self.reg["arms"] and r["seed"] == 151]
        for item in chosen_items:
            item["rungs"] = ["rung_a", "rung_b"]
        for row in self.rows:
            row["rungs"] = ["rung_a", "rung_b"]
            row["loop_witness"]["kind"] = "engine_counter"
            self.rewrite_trace(row, kind="engine_counter")
        self.reseal()
        tables = {"rung_a": (0, 0, 0, 100, "fixture_a"), "rung_b": (0, 0, 0, 100, "fixture_a")}
        fake_placer = SimpleNamespace(
            RUNGS=tables, RUNGS_NCKI=tables,
            place=lambda counts: {"received_counts": counts},
            place_ncki=lambda counts: {"received_counts": counts},
        )
        with patch.object(lbf21, "import_placer", return_value=fake_placer):
            result = lbf21.placement(self.reg, self.rows, self.root, "unused-mocked-placer.py")
        self.assertEqual(len(result["placements"]), 4)
        for placed in result["placements"].values():
            self.assertEqual(set(placed["rung_counts"]), {"rung_a", "rung_b"})
            self.assertTrue(all(count[1] == 1 for count in placed["rung_counts"].values()))
            self.assertEqual(placed["floor"]["received_counts"], placed["rung_counts"])

    def test_synthetic_data_cannot_receive_official_indices(self):
        with patch.object(lbf21, "import_placer") as import_spy:
            with self.assertRaisesRegex(lbf21.ContractError, "synthetic rows cannot receive published benchmark indices"):
                lbf21.placement(self.reg, self.rows, self.root, "never-opened.py")
            import_spy.assert_not_called()

    def test_editing_any_frozen_gate_invalidates_the_registration_seal(self):
        self.reg["scientific_floor"] = 0.001
        with self.assertRaisesRegex(lbf21.ContractError, "registration hash mismatch"):
            self.inspect()


if __name__ == "__main__":
    unittest.main()

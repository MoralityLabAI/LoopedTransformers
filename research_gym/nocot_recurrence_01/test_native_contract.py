"""Pure mutation checks for registered native direct-answer receipts."""

import copy
import unittest

try:
    from .native_contract import (
        ReceiptError,
        object_hash,
        summarize_native,
        validate_native_rows,
    )
except ImportError:
    from native_contract import (
        ReceiptError,
        object_hash,
        summarize_native,
        validate_native_rows,
    )

ARMS = ["native", "sham"]
UNIT = "physical_transformer_block"


def fixture():
    return [
        {
            "root_id": str(root),
            "domain": "symbolic",
            "arm": arm,
            "depth": depth,
            "seed": 1,
            "checkpoint_sha256": "1" * 64,
            "parameter_hash_after": "1" * 64,
            "prompt_sha256": object_hash(root),
            "prediction": root % 2,
            "target": root % 2,
            "correct": True,
            "observed_visits": 2 * depth,
            "expected_visits": 2 * depth,
            "visit_unit": UNIT,
            "answer_kind": "terminal_class",
            "text_cot_tokens": 0,
            "latency_ms": 0.1,
        }
        for root in range(4)
        for arm in ARMS
        for depth in (1, 2)
    ]


def validate(rows, **overrides):
    options = dict(
        planned_depths=[1, 2],
        planned_arms=ARMS,
        planned_case_count=4,
        visit_rule="twice_depth",
        visit_unit=UNIT,
    )
    options.update(overrides)
    return validate_native_rows(rows, **options)


def config():
    return {
        "gym": "fixture",
        "depths": [1, 2],
        "bootstrap_reps": 100,
        "registration_spec": {
            "arms": ARMS,
            "eval_case_count": 4,
            "visit_rule": "twice_depth",
            "visit_unit": UNIT,
        },
    }


class NativeContractTests(unittest.TestCase):
    def test_registered_physical_visit_multiplier(self):
        self.assertEqual(validate(fixture())["rows"], 16)

    def test_receipt_mutations_are_rejected(self):
        mutations = [
            (
                {"observed_visits": 999, "expected_visits": 999},
                "visits contradict registration",
            ),
            ({"visit_unit": "invented_counter"}, "visit unit"),
            ({"correct": False}, "contradicts"),
            ({"parameter_hash_after": "2" * 64}, "parameters changed"),
            ({"observed_visits": None}, "native visits differ"),
            ({"text_cot_tokens": 1}, "CoT"),
            ({"latency_ms": float("nan")}, "latency"),
        ]
        for mutation, message in mutations:
            with self.subTest(mutation=mutation):
                rows = fixture()
                rows[0].update(mutation)
                with self.assertRaisesRegex(ReceiptError, message):
                    validate(rows)

    def test_aleph_requires_every_physical_block_hook(self):
        rows = fixture()
        for row in rows:
            row["observed_visits"] = row["expected_visits"] = row["depth"]
            row["visit_unit"] = "shared_core_pass"
            row["physical_block_visits"] = [
                row["depth"] if 1 <= index <= 10 else 1 for index in range(14)
            ]
        validate(rows, visit_rule="aleph_schedule", visit_unit="shared_core_pass")
        rows[0]["physical_block_visits"][2] = 0
        with self.assertRaisesRegex(ReceiptError, "physical schedule"):
            validate(rows, visit_rule="aleph_schedule", visit_unit="shared_core_pass")
        del rows[0]["physical_block_visits"]
        with self.assertRaisesRegex(ReceiptError, "physical hook vector"):
            validate(rows, visit_rule="aleph_schedule", visit_unit="shared_core_pass")

    def test_depth_drift_is_rejected_even_with_stable_row_hash(self):
        rows = fixture()
        rows[1]["parameter_hash_after"] = rows[1]["checkpoint_sha256"] = "2" * 64
        with self.assertRaisesRegex(ReceiptError, "checkpoint changed"):
            validate(rows)

    def test_missing_arm_or_single_cell_is_rejected(self):
        rows = fixture()
        for incomplete in (rows[:-1], [row for row in rows if row["arm"] == "native"]):
            with self.assertRaisesRegex(ReceiptError, "incomplete paired matrix"):
                validate(incomplete)

    def test_removing_a_case_from_every_cell_is_rejected(self):
        rows = [row for row in fixture() if row["root_id"] != "0"]
        with self.assertRaisesRegex(ReceiptError, "planned case count mismatch"):
            validate(rows)

    def test_count_and_arms_must_be_declared(self):
        for override, message in (
            ({"planned_case_count": None}, "case count"),
            ({"planned_arms": None}, "planned arms"),
        ):
            with self.assertRaisesRegex(ReceiptError, message):
                validate(fixture(), **override)

    def test_adapter_metadata_cannot_remove_a_registered_arm(self):
        result = {
            "rows": [row for row in fixture() if row["arm"] == "native"],
            "metadata": {"arms": ["native"]},
        }
        with self.assertRaisesRegex(ReceiptError, "incomplete paired matrix"):
            summarize_native(result, config())

    def test_changed_target_across_seeds_is_rejected(self):
        second = copy.deepcopy(fixture())
        for row in second:
            row["seed"] = 2
            row["target"] = 1 - row["target"]
            row["correct"] = row["prediction"] == row["target"]
        with self.assertRaisesRegex(ReceiptError, "task identity changed"):
            validate(fixture() + second)

    def test_case_count_is_enforced_for_each_seed(self):
        second = copy.deepcopy(fixture())
        for row in second:
            row["seed"] = 2
        second = [row for row in second if row["root_id"] != "0"]
        with self.assertRaisesRegex(ReceiptError, "case count mismatch for seed 2"):
            validate(fixture() + second)

    def test_checkpoint_count_uses_unique_tensor_identity(self):
        validated = validate(fixture())
        self.assertEqual(validated["checkpoint_identities"], 1)
        self.assertEqual(validated["arm_seed_groups"], 2)
        second = copy.deepcopy(fixture())
        for row in second:
            row["seed"] = 2
            row["checkpoint_sha256"] = row["parameter_hash_after"] = "2" * 64
        validated = validate(fixture() + second)
        self.assertEqual(validated["checkpoint_identities"], 2)
        self.assertEqual(validated["arm_seed_groups"], 4)
        self.assertEqual(validated["unique_task_roots"], 4)
        self.assertEqual(validated["per_seed_case_counts"], {"1": 4, "2": 4})

    def test_duplicate_receipt_is_rejected(self):
        rows = fixture()
        rows.append(copy.deepcopy(rows[0]))
        with self.assertRaisesRegex(ReceiptError, "duplicate"):
            validate(rows)

    def test_summary_requires_declared_case_count(self):
        registration = config()
        del registration["registration_spec"]["eval_case_count"]
        with self.assertRaisesRegex(ReceiptError, "case count"):
            summarize_native({"rows": fixture()}, registration)

    def test_single_registered_seed_rejects_changed_or_extra_seeds(self):
        registration = config()
        registration["seed"] = 1
        changed = copy.deepcopy(fixture())
        for row in changed:
            row["seed"] = 2
        for rows in (changed, fixture() + changed):
            with self.assertRaisesRegex(ReceiptError, "registered seeds"):
                summarize_native({"rows": rows}, registration)

    def test_explicit_multiseed_plan_rejects_missing_seed(self):
        registration = config()
        registration["planned_seeds"] = [1, 2]
        with self.assertRaisesRegex(ReceiptError, "registered seeds"):
            summarize_native({"rows": fixture()}, registration)

    def test_explicit_config_registration_is_supported(self):
        registration = config()
        registration.update(registration.pop("registration_spec"))
        report = summarize_native({"rows": fixture()}, registration)
        self.assertEqual(report["validation"]["paired_cases"], 4)

    def test_repeated_seed_scores_keep_root_and_domain_weight(self):
        rows = fixture()
        second = copy.deepcopy(rows)
        for row in second:
            row["seed"] = 2
        rows += second
        for row in rows:
            row["domain"] = "large" if row["root_id"] != "3" else "small"
            if row["root_id"] != "3":
                correct = row["depth"] == 2
            elif row["seed"] == 1:
                correct = row["depth"] == 1
            else:
                correct = row["depth"] == 2
            row["prediction"] = row["target"] if correct else 1 - row["target"]
            row["correct"] = correct
        report = summarize_native({"rows": rows}, config())
        for effect in report["depth_effects"]:
            self.assertEqual(effect["roots"], 4)
            self.assertAlmostEqual(effect["delta"], 0.5)

    def test_native_scores_never_receive_official_indices(self):
        report = summarize_native({"rows": fixture(), "metadata": {}}, config())
        self.assertIsNone(report["official_ncri"])
        self.assertIsNone(report["official_ncki"])
        self.assertFalse(report["scientific_confirmation"])
        self.assertFalse(report["official_benchmark_eligibility"]["eligible"])


if __name__ == "__main__":
    unittest.main()

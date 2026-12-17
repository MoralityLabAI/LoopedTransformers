"""Adversarial checks for fixture custody, typed rewrites and captured records."""

import copy
import os
import unittest
from unittest.mock import patch

from research.catloop import gym, proposer


class GymTests(unittest.TestCase):
    def test_oracle_and_negative_controls_across_depths(self):
        result = gym.run_offline(30)
        self.assertEqual(result["summary"]["accepted"], 90)
        self.assertEqual(result["summary"]["rejected"], 90)
        self.assertTrue(all(not r["verification"]["passed"] for r in result["records"] if r["origin"] == "negative_control"))

    def test_changed_fixture_cannot_be_relabelled_train(self):
        task = gym.make_task("test", 0)
        task["split"] = "train"
        self.assertFalse(gym.verify(task, gym.oracle(task))["passed"])

    def test_changed_values_or_hash_rejected(self):
        task = gym.make_task("train", 0)
        task["values"]["x"][0][0] += 1
        self.assertFalse(gym.verify(task, gym.oracle(task))["passed"])

    def test_wrong_shape_and_rule_preconditions(self):
        task = gym.make_task("train", 0)
        expression = copy.deepcopy(task["expression"])
        expression["args"][1]["shape"] = [99, 99]
        with self.assertRaises(ValueError):
            gym.rewrite(expression, "add_zero_right", [])
        action = {"kind": "rewrite", "rule": "compose_identity_right", "path": []}
        self.assertFalse(gym.verify(task, action)["passed"])

    def test_malformed_paths_and_code_payloads(self):
        task = gym.make_task("dev", 0)
        for path in ([True], [-1], [2], [0] * 100, "__import__('os')"):
            action = {"kind": "rewrite", "rule": "add_zero_right", "path": path}
            self.assertFalse(gym.verify(task, action)["passed"])

    def test_tied_weights_require_all_contributions(self):
        task = gym.make_task("test", 3)
        action = {"kind": "accumulate", "gradient": task["contributions"][-1]}
        self.assertFalse(gym.verify(task, action)["passed"])
        self.assertTrue(gym.verify(task, gym.oracle(task))["passed"])

    def test_schedule_exact_optimum_and_invalid_types(self):
        task = gym.make_task("test", 4)
        for interval in (0, -1, True, 1.0, task["loops"] + 1):
            self.assertFalse(gym.verify(task, {"kind": "schedule", "interval": interval})["passed"])
        action = gym.oracle(task)
        self.assertTrue(gym.verify(task, action)["passed"])
        self.assertEqual(gym.segment_slots(task["loops"], action["interval"]),
                         min(gym.segment_slots(task["loops"], k) for k in range(1, task["loops"] + 1)))

    def test_origin_and_hash_retained(self):
        task = gym.make_task("train", 0)
        record = gym.make_record(task, gym.oracle(task), origin="structural_oracle")
        self.assertEqual(record["record_sha256"], gym.digest({k: v for k, v in record.items() if k != "record_sha256"}))
        self.assertFalse(record["training_ready"])

    def test_missing_inkling_is_blocked_with_zero_calls(self):
        with patch.dict(os.environ, {}, clear=True):
            result = proposer.capture()
        self.assertEqual(result["summary"]["status"], "blocked_missing_inkling_route")
        self.assertEqual(result["summary"]["model_calls"], 0)

    def test_proposer_rejects_remote_fallback_and_code(self):
        with patch.dict(os.environ, {"INKY_BASE_URL": "https://example.com/v1", "INKY_MODEL": "paid"}, clear=True), \
                self.assertRaises(ValueError):
            proposer.route_from_env()
        with self.assertRaises(ValueError):
            proposer._decode("__import__('os').system('id')")


if __name__ == "__main__":
    unittest.main()

"""Capture metadata, repair receipts, and authentication failure boundaries."""

import io
import json
import unittest
import urllib.error
from unittest.mock import Mock, patch

from research.catloop import gym, proposer, tail_gym


class ProposerTests(unittest.TestCase):
    def setUp(self):
        self.route = {"base": "http://127.0.0.1:8000/v1", "model": "Inkling-2-Mini",
                      "key": None, "local": True}

    def response(self, action):
        return io.BytesIO(json.dumps({
            "model": "Inkling-2-Mini", "usage": {"prompt_tokens": 100, "completion_tokens": 25},
            "choices": [{"message": {"content": json.dumps(action)}, "finish_reason": "stop"}],
        }).encode())

    def capture(self, opener, **options):
        with patch.object(proposer, "route_from_env", return_value=self.route), \
                patch.object(proposer.urllib.request, "build_opener", return_value=opener):
            return proposer.capture(**options)

    def assert_final_hash(self, record):
        self.assertEqual(record["record_sha256"],
                         gym.digest({k: v for k, v in record.items() if k != "record_sha256"}))

    def test_valid_response_hash_includes_capture_metadata(self):
        task = gym.make_task("train", 0)
        opener = Mock()
        opener.open.return_value = self.response(gym.oracle(task))
        result = self.capture(opener, count=1)
        self.assertEqual(result["summary"]["status"], "completed")
        self.assertEqual(result["summary"]["accepted"], 1)
        self.assertEqual(result["summary"]["parsed_proposals"], 1)
        record = result["records"][0]
        self.assert_final_hash(record)
        self.assertEqual(record["capture"]["usage"]["completion_tokens"], 25)
        changed = dict(record)
        changed["capture"] = {"returned_model": "modified"}
        self.assertNotEqual(record["record_sha256"],
                            gym.digest({k: v for k, v in changed.items() if k != "record_sha256"}))

    def test_wrong_action_then_repair_preserves_both_hashed_attempts(self):
        task = gym.make_task("train", 0)
        opener = Mock()
        opener.open.side_effect = [self.response({"kind": "unsupported"}), self.response(gym.oracle(task))]
        result = self.capture(opener, count=1)
        self.assertEqual(result["summary"]["parsed_proposals"], 2)
        self.assertEqual(result["summary"]["accepted"], 1)
        self.assertEqual(result["summary"]["rejected"], 1)
        for record in result["records"]:
            self.assert_final_hash(record)

    def test_valid_json_rejection_counts_as_completed_capture(self):
        opener = Mock()
        opener.open.return_value = self.response({"kind": "unsupported"})
        result = self.capture(opener, count=1, repairs=0)
        self.assertEqual(result["summary"]["status"], "completed")
        self.assertEqual(result["summary"]["accepted"], 0)
        self.assertEqual(result["summary"]["parsed_proposals"], 1)

    def test_authentication_failure_stops_after_one_hashed_attempt(self):
        for status in (401, 403):
            with self.subTest(status=status):
                opener = Mock()
                opener.open.side_effect = urllib.error.HTTPError(self.route["base"], status, "refused", {}, None)
                result = self.capture(opener, count=5)
                self.assertEqual(opener.open.call_count, 1)
                self.assertEqual(result["summary"]["status"], "failed_capture")
                self.assertEqual(result["summary"]["stop_reason"], "authentication_rejected")
                self.assert_final_hash(result["records"][0])

    def test_transport_failure_has_explicit_status(self):
        opener = Mock()
        opener.open.side_effect = OSError("offline")
        result = self.capture(opener, count=2, repairs=0)
        self.assertEqual(result["summary"]["status"], "failed_capture")
        self.assertEqual(result["summary"]["capture_errors"], 2)
        self.assertEqual(result["summary"]["parsed_proposals"], 0)
        for record in result["records"]:
            self.assert_final_hash(record)

    def test_partial_capture_keeps_valid_and_failed_attempts(self):
        task = gym.make_task("train", 0)
        opener = Mock()
        opener.open.side_effect = [self.response(gym.oracle(task)), OSError("offline")]
        result = self.capture(opener, count=2, repairs=0)
        self.assertEqual(result["summary"]["status"], "partial_capture")
        self.assertEqual(result["summary"]["accepted"], 1)
        self.assertEqual(result["summary"]["capture_errors"], 1)

    def test_tail_capture_uses_reviewed_tail_verifier(self):
        task = tail_gym.make_tasks("train", 1)[0]
        opener = Mock()
        opener.open.side_effect = [self.response({"kind": "unsupported"}), self.response(tail_gym.oracle(task))]
        result = self.capture(opener, count=1, gym_version="tail")
        self.assertEqual(result["summary"]["gym_version"], "tail")
        self.assertEqual(result["summary"]["accepted"], 1)
        self.assertEqual(result["summary"]["rejected"], 1)
        for record in result["records"]:
            self.assert_final_hash(record)
            self.assertEqual(record["verifier_source_sha256"], tail_gym.source_sha256())
            self.assertEqual(record["origin"], "inkling_model")

    def test_nonfinite_metadata_is_a_hashed_capture_failure(self):
        opener = Mock()
        opener.open.return_value = io.BytesIO(b'{"usage": {"prompt_tokens": NaN}}')
        result = self.capture(opener, count=1, repairs=0)
        self.assertEqual(result["summary"]["status"], "failed_capture")
        self.assert_final_hash(result["records"][0])


if __name__ == "__main__":
    unittest.main()

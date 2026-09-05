"""Supervisor guards; no training or official data access."""
import copy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from research_gym.scripts import finish_intellect3_counterfactual_phase5_v0_3_1 as q

class SupervisorTests(unittest.TestCase):
    def registration(self):
        runs = [{"ordinal": i + 1, "policy": p, "seed": s,
                 "artifact_stem": f"phase5_matched_{p}_seed{s}"}
                for i, (p, s) in enumerate((p, s) for p in
                  ("tied_looped", "single_visit", "demo_output_ablated")
                  for s in (251, 263, 277))]
        return {"run_order": runs, "schedule": {"epochs_per_run": 40,
                "maximum_parallel_runs": 1, "stop_or_tune_from_intermediate_results": False},
                "frozen_inputs": {"data": {"path": "data", "sha256": "ok"}},
                "authorization": {"smoke_receipt_sha256": "ok"}}

    def test_registered_schedule_and_hashes(self):
        reg = self.registration()
        with patch.object(q, "sha", return_value="ok"):
            q.check_schedule(reg)
            for field, value in (("epochs_per_run", 1), ("maximum_parallel_runs", 2),
                                 ("stop_or_tune_from_intermediate_results", True)):
                bad = copy.deepcopy(reg)
                bad["schedule"][field] = value
                with self.assertRaises(RuntimeError):
                    q.check_schedule(bad)
            bad = copy.deepcopy(reg)
            bad["run_order"].reverse()
            with self.assertRaises(RuntimeError):
                q.check_schedule(bad)
        with patch.object(q, "sha", return_value="changed"):
            with self.assertRaises(RuntimeError):
                q.check_schedule(reg)

    def test_receipt_checks_identity_and_artifact_bytes(self):
        run = self.registration()["run_order"][0]
        with tempfile.TemporaryDirectory() as tmp, patch.object(q, "EXP", Path(tmp)):
            paths = q.paths(run)
            for path in paths.values():
                path.write_text("artifact")
            receipt = {"status": "passed", "decision": {"run_commit_authorized": True},
                       "run": run, "artifacts": {
                           artifact: {"sha256": q.sha(paths[key])} for key, artifact in
                           (("metrics", "metrics"), ("deterministic", "deterministic_metrics"),
                            ("checkpoint", "checkpoint"))}}
            paths["receipt"].write_text(json.dumps(receipt))
            q.check_receipt(run)
            paths["checkpoint"].write_text("corrupted")
            with self.assertRaises(RuntimeError):
                q.check_receipt(run)

    def test_partial_artifacts_refuse_restart(self):
        reg = self.registration()
        with tempfile.TemporaryDirectory() as tmp, patch.object(q, "EXP", Path(tmp)):
            q.paths(reg["run_order"][0])["stderr"].write_text("failure")
            with self.assertRaisesRegex(RuntimeError, "Partial"):
                q.pending_runs(reg)

    def test_completed_successor_cannot_skip_missing_predecessor(self):
        reg = self.registration()
        with tempfile.TemporaryDirectory() as tmp, patch.object(q, "EXP", Path(tmp)):
            q.paths(reg["run_order"][1])["receipt"].write_text("{}")
            with self.assertRaisesRegex(RuntimeError, "predecessor"):
                q.pending_runs(reg)

    def test_refuse_unrelated_index_before_staging(self):
        with patch.object(q, "git", return_value="unrelated.txt"), patch.object(q.subprocess, "run") as run:
            with self.assertRaises(RuntimeError):
                q.commit_exact([Path("result.json")], "Record result")
            run.assert_not_called()

    def test_live_trainer_blocks_launch(self):
        with patch.object(q.subprocess, "check_output", return_value=q.TRAINER):
            with self.assertRaisesRegex(RuntimeError, "live"):
                q.assert_no_trainer()

    @unittest.skipUnless(q.os.name == "nt", "Windows supervisor")
    def test_training_failure_preserves_logs_and_never_commits_or_validates(self):
        reg = self.registration()
        with tempfile.TemporaryDirectory() as tmp, patch.object(q, "EXP", Path(tmp)), \
             patch.object(q, "ROOT", Path(tmp)), patch.object(q, "assert_clean"), \
             patch.object(q, "assert_no_trainer"), patch.object(q, "source_snapshot", return_value={}), \
             patch.object(q, "assert_sources"), patch.object(q, "check_schedule"), \
             patch.object(q, "call", side_effect=subprocess.CalledProcessError(1, "trainer")) as call, \
             patch.object(q, "commit_exact") as commit:
            with self.assertRaises(subprocess.CalledProcessError):
                q.execute(reg, reg["run_order"][:1])
            self.assertEqual(call.call_count, 1)
            self.assertEqual(call.call_args.args[0], q.TRAINER)
            commit.assert_not_called()
            paths = q.paths(reg["run_order"][0])
            self.assertTrue(paths["stdout"].exists())
            self.assertTrue(paths["stderr"].exists())
            self.assertFalse(paths["receipt"].exists())

if __name__ == "__main__":
    unittest.main()

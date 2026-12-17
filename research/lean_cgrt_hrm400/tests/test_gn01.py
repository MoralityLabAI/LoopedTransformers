import gzip
import json
import tempfile
import unittest
from pathlib import Path

from lcgrt.gn01 import digest, json_bytes, plan, prepare


class IntakeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cohort = {"train": {"train1": "algebra"}, "dev": {"dev1": "order"},
                       "reserved_roots": ["sealed"], "reserved_families": ["held"]}
        self.rows = [self.row("train1", "algebra", "a", "⊢ True"),
                     self.row("dev1", "order", "b", "⊢ 1 = 1")]

    def row(self, root, family, tag, goal):
        ref = {"status": "independently_replayed", "receipt_sha256": "c" * 64,
               "axioms": [], "goals_after": [], "tactic": "rfl"}
        return {"id": tag, "root": root, "family": family, "theorem_sha256": digest(tag.encode()),
                "goals_before": [goal], "reference": ref, "teacher": ref | {"tactic": "simp"}}

    def inputs(self):
        raw = b"".join(json_bytes(r) for r in self.rows)
        cohort = json_bytes(self.cohort)
        audit = {"schema": "gn01.independent-audit.v1", "status": "passed",
                 "replay": "independent_whole_proof", "rights_review": "approved",
                 "rows_sha256": digest(raw), "cohort_sha256": digest(cohort),
                 "teacher_model": "fixture-only", "teacher_revision": "a" * 40,
                 "mathlib_commit": "b" * 40, "lean_version": "4.19.0",
                 "verifier_sha256": "c" * 64, "rights_receipt_sha256": "d" * 64,
                 "lineage_audit_sha256": "e" * 64}
        attestation = json_bytes(audit)
        for name, data in [("rows", raw), ("cohort", cohort), ("audit", attestation)]:
            (self.root / name).write_bytes(data)
        return digest(attestation)

    def build(self, pin=None):
        actual = self.inputs()
        return prepare(self.root / "rows", self.root / "cohort", self.root / "audit",
                       pin or actual, self.root / "data" / "gn01")

    def test_valid_pair_and_plan(self):
        receipt = self.build()
        base = self.root / "data" / "gn01"
        self.assertEqual(receipt["split_counts"], {"train": 1, "val": 1})
        self.assertEqual(receipt["paired_different_tactics"], 1)
        train = [json.loads(gzip.decompress((base / arm / "train.jsonl.gz").read_bytes()))
                 for arm in ("reference", "teacher")]
        self.assertEqual([r["tactic"] for r in train], ["rfl", "simp"])
        self.assertEqual(train[0]["goals_before"], train[1]["goals_before"])
        self.assertEqual((base / "reference/val.jsonl.gz").read_bytes(),
                         (base / "teacher/val.jsonl.gz").read_bytes())
        jobs = plan(self.root, "gn01")["jobs"]
        self.assertEqual(len(jobs), 24)
        self.assertEqual(len({tuple(x) for x in jobs}), 24)

    def test_audit_pin(self):
        with self.assertRaisesRegex(ValueError, "audit pin mismatch"):
            self.build("0" * 64)

    def test_tampered_rows(self):
        pin = self.inputs()
        (self.root / "rows").write_bytes(b"{}\n")
        with self.assertRaisesRegex(ValueError, "audit input mismatch"):
            prepare(self.root / "rows", self.root / "cohort", self.root / "audit", pin, self.root / "out")

    def test_reserved_root(self):
        self.cohort["reserved_roots"].append("train1")
        with self.assertRaisesRegex(ValueError, "root overlap"):
            self.build()

    def test_family_overlap(self):
        self.cohort["dev"]["dev1"] = "algebra"
        with self.assertRaisesRegex(ValueError, "family overlap"):
            self.build()

    def test_cross_split_theorem(self):
        self.rows[1]["theorem_sha256"] = self.rows[0]["theorem_sha256"]
        with self.assertRaisesRegex(ValueError, "theorem collision"):
            self.build()

    def test_cross_split_input(self):
        self.rows[1]["goals_before"] = self.rows[0]["goals_before"]
        with self.assertRaisesRegex(ValueError, "visible-input collision"):
            self.build()

    def test_untrusted_receipt(self):
        self.rows[0]["teacher"]["status"] = "claimed"
        with self.assertRaisesRegex(ValueError, "untrusted continuation"):
            self.build()

    def test_axiom(self):
        self.rows[0]["teacher"]["axioms"] = ["sorryAx"]
        with self.assertRaisesRegex(ValueError, "unexpected axiom"):
            self.build()

    def test_no_silent_truncation(self):
        self.rows.append(self.row("train1", "algebra", "long", "⊢ " + "x" * 400))
        self.rows.append(self.row("train1", "algebra", "space", "⊢ 2 = 2"))
        self.rows[-1]["teacher"]["tactic"] = "exact  rfl"
        receipt = self.build()
        self.assertEqual(receipt["input_counts"]["train_context_excluded"], 1)
        self.assertEqual(receipt["input_counts"]["train_tactic_excluded"], 1)
        self.assertEqual(receipt["split_counts"]["train"], 1)

    def test_dedup(self):
        self.rows.append(self.row("train1", "algebra", "duplicate", "⊢ True"))
        self.assertEqual(self.build()["split_counts"]["train"], 1)

    def test_immutable(self):
        self.build()
        with self.assertRaisesRegex(ValueError, "output already exists"):
            self.build()

    def test_shard_tamper(self):
        self.build()
        (self.root / "data/gn01/teacher/train.jsonl.gz").write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "shard hash mismatch"):
            plan(self.root, "gn01")

    def test_stale_pack(self):
        self.build()
        (self.root / "data/gn01/teacher/packed_tlm").mkdir()
        with self.assertRaisesRegex(ValueError, "packed cache"):
            plan(self.root, "gn01")


if __name__ == "__main__":
    unittest.main()

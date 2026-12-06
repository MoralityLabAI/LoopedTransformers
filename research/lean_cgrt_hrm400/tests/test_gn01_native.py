"""Engineering-only smoke on artificial rows. No Lean or teacher model is used."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from lcgrt import config, tactic_lm
from lcgrt.gn01 import PRESETS, digest, json_bytes, prepare


class NativeTrainerContract(unittest.TestCase):
    def test_actual_pack_and_four_native_architectures(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cohort = {"train": {"r": "A"}, "dev": {"d": "B"},
                      "reserved_roots": [], "reserved_families": []}
            rows = []
            for name, family, goal in (("r", "A", "⊢ True"), ("d", "B", "⊢ 1 = 1")):
                ref = {"status": "independently_replayed", "receipt_sha256": "c" * 64,
                       "axioms": [], "goals_after": [], "tactic": "rfl"}
                rows.append({"id": name, "root": name, "family": family,
                             "theorem_sha256": digest(name.encode()), "goals_before": [goal],
                             "reference": ref, "teacher": ref | {"tactic": "simp"}})
            raw = b"".join(json_bytes(r) for r in rows)
            frozen = json_bytes(cohort)
            audit = json_bytes({"schema": "gn01.independent-audit.v1", "status": "passed",
                                "replay": "independent_whole_proof", "rights_review": "approved",
                                "rows_sha256": digest(raw), "cohort_sha256": digest(frozen),
                                "teacher_model": "synthetic_fixture_only", "teacher_revision": "a" * 40,
                                "mathlib_commit": "b" * 40, "lean_version": "4.19.0",
                                "verifier_sha256": "c" * 64, "rights_receipt_sha256": "d" * 64,
                                "lineage_audit_sha256": "e" * 64})
            for name, data in (("rows", raw), ("cohort", frozen), ("audit", audit)):
                (root / name).write_bytes(data)
            prepare(root / "rows", root / "cohort", root / "audit", digest(audit), root / "data" / "gn01")
            with patch.object(config, "DATA_ROOT", root / "data"):
                stores = [tactic_lm.Store(tactic_lm.pack("gn01/" + arm, "train"))
                          for arm in ("reference", "teacher")]
                val = [tactic_lm.Store(tactic_lm.pack("gn01/" + arm, "val"))
                       for arm in ("reference", "teacher")]
            self.assertEqual([s.n for s in stores + val], [1, 1, 1, 1])
            np.testing.assert_array_equal(stores[0].enc, stores[1].enc)
            np.testing.assert_array_equal(val[0].dec, val[1].dec)
            self.assertNotEqual(stores[0].dec.tobytes(), stores[1].dec.tobytes())
            batch = stores[1].batch(np.array([0]), "cpu")
            # Crop padding for the engineering smoke only, without changing native weights or targets.
            enc_len = int(stores[1].el[0])
            dec_len = int(stores[1].dl[0]) + 1
            for key in ("enc", "enc_mask"):
                batch[key] = batch[key][:, :enc_len]
            for key in ("dec_in", "target"):
                batch[key] = batch[key][:, :dec_len]
            for preset in PRESETS:
                with self.subTest(preset=preset):
                    torch.manual_seed(131)
                    cfg = tactic_lm.PRESETS[preset]
                    model = tactic_lm.TacticLM(cfg)
                    self.assertTrue(1_400_000 <= tactic_lm.count_parameters(model)["total"] <= 1_600_000)
                    opt = torch.optim.AdamW(model.parameters(), lr=.0005)
                    if cfg.arch == "trm":
                        loss, _, _ = model.act_step(None, batch, np.random.default_rng(131))
                    else:
                        loss = tactic_lm.nll(model, batch)
                    self.assertTrue(bool(torch.isfinite(loss)))
                    opt.zero_grad()
                    loss.backward()
                    self.assertTrue(all(bool(torch.isfinite(p.grad).all())
                                        for p in model.parameters() if p.grad is not None))
                    opt.step()


if __name__ == "__main__":
    unittest.main()

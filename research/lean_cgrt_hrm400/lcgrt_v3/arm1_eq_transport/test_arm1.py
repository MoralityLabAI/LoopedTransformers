"""Unit tests for Arm 1: Structured Looped Reasoner + LSA/BPD Steering on Equality Transport."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from lcgrt_v3.common import (
    bpd_nullspace_update,
    keep_leak,
    matched_tangent_sham,
    sphere_preserving_patch,
    split_head_fiber,
    unprotected_svd_update,
)
from ppt_gym.equality_search import plan
from ppt_gym.equality_suite import SUITE_SEED
from lcgrt_v3.arm1_eq_transport.dataset import generate_dev_dataset
from lcgrt_v3.arm1_eq_transport.lean_cert import LeanBatchCertifier
from lcgrt_v3.arm1_eq_transport.models import (
    FlatMatched,
    LCGRTv3Loop,
    LegacyLoop,
    collate_frames,
    compute_step_loss,
    count_parameters,
)
from lcgrt_v3.arm1_eq_transport.search import (
    batch_search_neural_best_first,
    search_bibfs_capped,
    search_hamming_best_first,
    search_neural_best_first,
)

torch.set_num_threads(2)


class TestArm1EqTransport(unittest.TestCase):
    def test_seal_rejects_frozen_suite_seed(self):
        with self.assertRaises(ValueError):
            generate_dev_dataset(seed=SUITE_SEED, n_train_systems=4, n_val_id=2, n_val_ood=2)

    def test_param_matching_and_forward_shapes(self):
        loop = LCGRTv3Loop()
        flat = FlatMatched()
        leg = LegacyLoop()
        p_loop = count_parameters(loop)
        p_flat = count_parameters(flat)
        p_leg = count_parameters(leg)
        for p in (p_loop, p_flat, p_leg):
            self.assertGreaterEqual(p, 180_000)
            self.assertLessEqual(p, 300_000)
        self.assertLess(abs(p_loop - p_flat) / p_loop, 0.05)
        self.assertLess(abs(p_loop - p_leg) / p_loop, 0.08)

        # ContractiveAdapter starts strictly contractive
        audit = loop.adapter.spectral_audit(k=8)
        self.assertLess(audit["ws_sigma1"], 1.0)
        self.assertEqual(audit["ws_sv_gt1"], 0)

    def test_mini_dataset_disjoint_search_and_lean_cert(self):
        ds = generate_dev_dataset(seed=20261299, n_train_systems=6, n_val_id=3, n_val_ood=2)
        lin_tr = {c.lineage for c in ds["train_cases"]}
        lin_id = {c.lineage for c in ds["val_id_cases"]}
        lin_ood = {c.lineage for c in ds["val_ood_cases"]}
        self.assertTrue(lin_tr.isdisjoint(lin_id))
        self.assertTrue(lin_tr.isdisjoint(lin_ood))
        self.assertTrue(lin_id.isdisjoint(lin_ood))

        # Forward + loss on collated frames
        batch = collate_frames(ds["train_frames"][:8])
        loop = LCGRTv3Loop()
        out = loop(batch, K=4, return_trace=True, return_move_feats=True)
        self.assertEqual(len(out["loop_states"]), 4)
        self.assertEqual(out["move_feats"].shape[-1], 128)
        loss, stats = compute_step_loss(out, batch)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreaterEqual(stats["move_acc"], 0.0)

        # Search + real Lean 4.19.0 standalone + lgym certification
        case = ds["val_id_cases"][0]
        ref = plan(case)
        self.assertTrue(ref["found"])
        res_h = search_hamming_best_first(case, cap=32)
        res_b = search_bibfs_capped(case, cap=64)
        res_n = search_neural_best_first(loop, case, cap=16, K=4)
        res_batch = batch_search_neural_best_first(loop, ds["val_id_cases"], cap=16, K=4)
        self.assertIsInstance(res_h["found"], bool)
        self.assertIsInstance(res_b["found"], bool)
        self.assertIsInstance(res_n["found"], bool)
        self.assertEqual(res_n["found"], res_batch[0]["found"])
        self.assertEqual(res_n["expansions"], res_batch[0]["expansions"])
        self.assertEqual(res_n["words"], res_batch[0]["words"])

        with tempfile.TemporaryDirectory() as td:
            cert = LeanBatchCertifier(Path(td))
            key, script = cert.register(case, ref["words"])
            self.assertEqual(script[-1], "exact w")
            receipt = cert.certify_all_standalone(filename="unit_cert.lean")
            self.assertEqual(receipt["returncode"], 0)
            self.assertTrue(receipt["all_axiom_free"])
            self.assertEqual(receipt["certified_axiom_free"], 1)
            self.assertTrue(cert.is_verified(key))

            lgym_rec = cert.spot_check_lgym(max_checks=1)
            if not lgym_rec.get("skipped"):
                self.assertTrue(lgym_rec["all_axiom_free"])
                self.assertEqual(lgym_rec["passed"], 1)

    def test_lsa_fiber_and_bpd_nullspace_invariants(self):
        loop = LCGRTv3Loop()
        hw = loop.head_readout_matrix().detach()
        self.assertEqual(tuple(hw.shape), (17, loop.d_model))

        rng = torch.Generator().manual_seed(42)
        s = torch.randn((4, 23, loop.d_model), generator=rng)
        direction = torch.randn((1, 23, loop.d_model), generator=rng)
        obs, dark = split_head_fiber(direction, hw)
        # Exact orthogonality and reconstruction
        self.assertLess((obs + dark - direction).abs().max().item(), 1e-5)
        self.assertLess(abs((obs * dark).sum().item()), 1e-4)
        self.assertLess((dark @ hw.T).abs().max().item(), 1e-4)

        patched, info = sphere_preserving_patch(s, dark, chord_frac=0.20)
        self.assertLess(info["radius_rel_err"], 1e-5)
        self.assertAlmostEqual(info["mean_chord_frac"], 0.20, places=3)

        sham, sinfo = matched_tangent_sham(s, chord_frac=0.20, rng=rng, head_weight=hw, dark_only=True)
        self.assertLess(sinfo["radius_rel_err"], 1e-5)
        self.assertAlmostEqual(sinfo["mean_chord_frac"], 0.20, places=3)
        self.assertEqual(sham.shape, s.shape)

        # BPD float64 exact null-space protection invariant
        np_rng = np.random.default_rng(7)
        X_keep = np_rng.standard_normal((64, 128))
        X_new = np_rng.standard_normal((32, 128))
        R = np_rng.standard_normal((32, 1))
        D_bpd, binfo = bpd_nullspace_update(X_keep, X_new, R, ridge_rel=1e-2)
        D_unp, _ = unprotected_svd_update(X_new, R, ridge_rel=1e-2)
        self.assertLess(binfo["keep_leak"], 1e-13)
        self.assertLess(keep_leak(X_keep, D_bpd), 1e-13)
        self.assertGreater(keep_leak(X_keep, D_unp), 1e-2)


if __name__ == "__main__":
    unittest.main()

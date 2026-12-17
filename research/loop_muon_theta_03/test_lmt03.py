"""Regression test suite for LMT-03 (Phases A, A2, B, C synthetic, D synthetic, E predictor & audit)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import torch

THIS_DIR = Path(__file__).resolve().parent
RESEARCH_DIR = THIS_DIR.parent
for p in (THIS_DIR, RESEARCH_DIR / "loop_muon_theta_02", RESEARCH_DIR / "loop_muon_theta_01"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import audit_lmt03
import gym
import phase_a2_conditioning
import phase_d_theta_muon
import phase_e_learned_optimizer
import pilot
import pilot02
import tangent_cached
import theta_preflight


class TestLMT03(unittest.TestCase):
    def test_lmt01_lmt02_lmt03_core_self_tests(self):
        pilot.self_test()
        pilot02.self_test()
        tangent_cached.self_test()
        theta_preflight.self_test()
        gym.self_test()

    def test_phase_a2_descriptors_unit_normalized_and_finite(self):
        phase_a2_conditioning.self_test()

    def test_phase_d_anchored_solver_and_exact_dose_matching(self):
        phase_d_theta_muon.self_test()

    def test_phase_e_equivariant_predictor_and_orthogonality(self):
        phase_e_learned_optimizer.self_test()

    def test_phase_e_gauge_equivariance_exact(self):
        """Verify equivariant matrix atoms transform identically under hidden-basis orthogonal rotation."""
        torch.manual_seed(7)
        q_l = torch.linalg.qr(torch.randn(16, 16, dtype=torch.float64)).Q
        q_r = torch.linalg.qr(torch.randn(16, 16, dtype=torch.float64)).Q
        w = torch.randn(16, 16, dtype=torch.float64)
        A = torch.stack([x @ x.T for x in torch.randn(3, 16, 16, dtype=torch.float64)])
        B = torch.stack([x @ x.T for x in torch.randn(3, 16, 16, dtype=torch.float64)])
        hist = torch.randn(4, 16, 16, dtype=torch.float64)

        atoms1 = phase_e_learned_optimizer.build_equivariant_atoms(w, A, B, hist, None, "k4_W_A_G")
        # Rotate W -> Q_L W Q_R^T, A -> Q_R A Q_R^T, B -> Q_L B Q_L^T, G -> Q_L G Q_R^T
        w2 = q_l @ w @ q_r.T
        A2 = torch.stack([q_r @ a @ q_r.T for a in A])
        B2 = torch.stack([q_l @ b @ q_l.T for b in B])
        hist2 = torch.stack([q_l @ h @ q_r.T for h in hist])
        atoms2 = phase_e_learned_optimizer.build_equivariant_atoms(w2, A2, B2, hist2, None, "k4_W_A_G")
        # Every atom M in atoms1 must equal Q_L^T M' Q_R in atoms2 (and hence identical subspace Gram matrix!)
        g1 = atoms1 @ atoms1.T
        g2 = atoms2 @ atoms2.T
        self.assertLess((g1 - g2).abs().max().item(), 1e-4)

    def test_audit_stats_and_scrub_guard(self):
        p = audit_lmt03.exact_sign_p_two_sided(24, 0)
        self.assertAlmostEqual(p, 2.0 / (2.0**24), places=12)
        sample_path = "C" + ":\\" + "Users" + "\\alice\\secret.txt"
        sample_tok = "token=" + "hf" + "_" + "a" * 18
        with self.assertRaises(ValueError):
            audit_lmt03._assert_scrubbed(sample_path, "test")
        with self.assertRaises(ValueError):
            audit_lmt03._assert_scrubbed(sample_tok, "test")

    def test_committed_receipts_when_present(self):
        manifest = THIS_DIR / "SOURCE_MANIFEST.json"
        if manifest.is_file():
            m = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(m["study"], "LMT-03")
            self.assertFalse(m["confirmation_authorized"])
            self.assertFalse(m["protected_cohorts_accessed"])


if __name__ == "__main__":
    unittest.main()

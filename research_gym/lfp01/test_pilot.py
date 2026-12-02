import unittest
import numpy as np
import pilot


class TestPilot(unittest.TestCase):
    def test_spectral_identity_and_dose(self):
        for nonnormal in (False, True):
            w, v = pilot.fixture(nonnormal)
            est, lam, arms, p, residual = pilot.fit(w, v)
            np.testing.assert_allclose(est, w, atol=1e-10)
            np.testing.assert_allclose(p @ p, p, atol=1e-10)
            np.testing.assert_allclose(w @ p, p @ w, atol=1e-10)
            self.assertAlmostEqual(lam, -1.24)
            mode = arms['late_spectral'][0]
            e = w + mode @ (w-np.eye(8))
            np.testing.assert_allclose(np.sort(np.linalg.eigvals(e)), np.sort(np.r_[.2, pilot.EIG[1:]]), atol=1e-10)
            self.assertAlmostEqual(np.linalg.norm(mode), np.linalg.norm(arms['late_sham_norm'][0]))
            self.assertAlmostEqual(np.linalg.norm(residual @ mode.T), np.linalg.norm(residual @ arms['late_sham_dose'][0].T))

    def test_fixed_points_and_prefix(self):
        for nonnormal in (False, True):
            w, v = pilot.fixture(nonnormal)
            _, _, arms, _, _ = pilot.fit(w, v)
            q, h, _ = pilot.roots(v, 777, 32)
            base = pilot.rollout(w, q, h, depth=3)
            for mode, ridge in arms.values():
                if mode is not None:
                    np.testing.assert_array_equal(pilot.rollout(w, q, h, mode, ridge, depth=4)[:4], base)
                    np.testing.assert_array_equal(pilot.rollout(w, q, q, mode, ridge, depth=8), np.broadcast_to(q, (9, *q.shape)))

    def test_receipt(self):
        for nonnormal in (False, True):
            f = pilot.campaign(nonnormal)
            a = f['arms']
            self.assertAlmostEqual(a['late_spectral']['late_rho'], .72)
            self.assertEqual(a['late_spectral']['early_relative_drift'], 0.)
            self.assertLess(a['late_spectral']['depths']['8']['mean_state_error'], a['late_scalar']['depths']['8']['mean_state_error'])
            for arm in a.values():
                for d in arm['depths'].values():
                    self.assertEqual(len(d['paired_correct']), 256)
                    self.assertEqual(d['paired_correct'].count('1'), d['correct'])


if __name__ == '__main__':
    unittest.main()

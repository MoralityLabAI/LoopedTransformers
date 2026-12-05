import unittest

import numpy as np

from research.catloop.checkpoint import loop_vjp, mask_for_visit, plan_replay
from research.catloop.examples import build_unrolled, recurrent_feeds
from research.catloop.ir import evaluate, vjp


class CheckpointTests(unittest.TestCase):
    def test_replay_matches_unrolled_shared_gradient_with_noise(self):
        feeds = {k: v for k, v in recurrent_feeds(2, 4, seed=73).items() if k != "mask"}
        seed = np.ones_like(feeds["h"])
        for depth in (1, 7, 17):
            graph = build_unrolled(2, 4, depth)
            full_feeds = {
                **feeds,
                **{
                    f"mask_{t}": mask_for_visit((2, 4), 91, t, 0.7)
                    for t in range(depth)
                },
            }
            reference = vjp(graph, full_feeds, seed)
            for slots in sorted({min(depth, 2), 6, depth}):
                out, grads, receipt = loop_vjp(
                    feeds,
                    depth,
                    seed,
                    budget_bytes=slots * 64,
                    seed=91,
                    keep_probability=0.7,
                )
                np.testing.assert_allclose(
                    out, evaluate(graph, full_feeds), rtol=2e-13, atol=2e-13
                )
                for name in feeds:
                    np.testing.assert_allclose(
                        grads[name], reference[name], rtol=3e-12, atol=3e-13
                    )
                self.assertLessEqual(
                    receipt["observed_peak_retained_state_bytes"], slots * 64
                )

    def test_invalid_budget_and_inputs_fail_before_work(self):
        for args in ((4, 64, 63), (0, 64, 100), (4, 0, 100), (True, 64, 100)):
            with self.assertRaises(ValueError):
                plan_replay(*args)
        with self.assertRaises(ValueError):
            mask_for_visit((2, 3), 1, 0, float("nan"))

    def test_rng_replay_ignores_global_rng(self):
        first = mask_for_visit((10, 12), 5, 3, 0.5)
        np.random.seed(7)
        np.random.random(1000)
        np.testing.assert_array_equal(first, mask_for_visit((10, 12), 5, 3, 0.5))
        self.assertFalse(np.array_equal(first, mask_for_visit((10, 12), 5, 4, 0.5)))

    def test_budget_changes_schedule_and_replay_work(self):
        full = plan_replay(64, 32, 64 * 32)
        segment = plan_replay(64, 32, 16 * 32)
        prefix = plan_replay(64, 32, 2 * 32)
        self.assertEqual(full.strategy, "full")
        self.assertEqual(full.replay_forward_calls, 0)
        self.assertEqual(segment.strategy, "segments")
        self.assertLess(segment.replay_forward_calls, prefix.replay_forward_calls)
        self.assertEqual(prefix.strategy, "prefix")
        self.assertEqual(prefix.replay_forward_calls, 2016)


if __name__ == "__main__":
    unittest.main()

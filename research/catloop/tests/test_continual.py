"""Matched-budget and split-custody tests for the tiny CPU student."""

import unittest

from research.catloop.continual import bounded_pilot, pilot


class ContinualTests(unittest.TestCase):
    def test_determinism_budgets_and_no_test_acquisition(self):
        options = {"seeds": (11, 23), "rounds": 5, "batch_size": 4, "count": 20}
        result = pilot(**options)
        self.assertEqual(result, pilot(**options))
        self.assertFalse(result["baby_goblin_checkpoint_trained"])
        for arm in result["results"]:
            self.assertEqual(arm["training_examples"], 20)
            self.assertEqual(arm["updates"], 5)
            self.assertEqual(arm["parameters"], 50)
            for step in arm["trace"]:
                self.assertTrue(all(":train:" in root for root in step["training_root_ids"]))

    def test_bounded_child_fit(self):
        result = bounded_pilot(seeds=(11,), rounds=2, batch_size=2, count=10)
        self.assertEqual(result["resource_limits"]["address_space_bytes"], 2 * 1024**3)
        self.assertLess(result["resource_limits"]["peak_rss_kib"], 2 * 1024**2)

    def test_reject_unbounded_work(self):
        with self.assertRaises(ValueError):
            pilot(seeds=(1, 1))
        with self.assertRaises(ValueError):
            pilot(rounds=1000000)


if __name__ == "__main__":
    unittest.main()

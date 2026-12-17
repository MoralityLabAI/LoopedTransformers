"""Statistical invariants for the CPU-only LBF-21 analysis helper."""

import math
import unittest

try:
    from .lbf21_stats import paired_summary, required_clusters_for_hoeffding, required_sham_roots
except ImportError:
    from lbf21_stats import paired_summary, required_clusters_for_hoeffding, required_sham_roots


def record(root, domain, baseline, treatment):
    return {
        "cluster_id": root,
        "domain": domain,
        "baseline": baseline,
        "treatment": treatment,
    }


class PairedSummaryTests(unittest.TestCase):
    def test_root_variants_receive_one_root_weight(self):
        rows = [
            record("a", "reason", 0, 1),
            record("a", "reason", 0, 0),
            record("b", "reason", 1, 0),
        ]
        result = paired_summary(rows, bootstrap_reps=0)
        self.assertEqual(result["cluster_count"], 2)
        self.assertEqual(result["record_count"], 3)
        self.assertAlmostEqual(result["macro_baseline"], 0.5)
        self.assertAlmostEqual(result["macro_treatment"], 0.25)
        self.assertAlmostEqual(result["macro_delta"], -0.25)

    def test_domains_have_equal_weight_despite_different_root_counts(self):
        rows = [record("a", "small", 0, 1)]
        rows += [record(f"b{i}", "large", 1, 0) for i in range(9)]
        result = paired_summary(rows, bootstrap_reps=0)
        self.assertEqual(result["domain_count"], 2)
        self.assertAlmostEqual(result["macro_delta"], 0)
        self.assertAlmostEqual(result["sum_squared_root_weights"], 0.25 + 1 / 36)
        self.assertAlmostEqual(result["effective_root_count"], 3.6)

    def test_repeating_singleton_root_receipts_does_not_inflate_evidence(self):
        original = [record("a", "d", 0, 1), record("b", "d", 1, 0)]
        duplicated = original + [original[0]] * 97
        first = paired_summary(original, bootstrap_reps=128)
        second = paired_summary(duplicated, bootstrap_reps=128)
        for key in ("macro_delta", "cluster_count", "effective_root_count"):
            self.assertEqual(first[key], second[key])
        self.assertEqual(first["hoeffding"], second["hoeffding"])
        self.assertEqual(first["bootstrap"], second["bootstrap"])
        self.assertFalse(second["meets_root_count_minimum"])

    def test_duplicating_all_variants_preserves_the_root_mean(self):
        rows = [
            record("a", "d", 0, 1),
            record("a", "d", 0, 0),
            record("b", "d", 1, 0),
        ]
        first = paired_summary(rows, bootstrap_reps=64)
        second = paired_summary(rows + rows, bootstrap_reps=64)
        self.assertEqual(first["macro_delta"], second["macro_delta"])
        self.assertEqual(first["cluster_count"], second["cluster_count"])
        self.assertEqual(first["hoeffding"], second["hoeffding"])

    def test_zero_discordance_keeps_nonzero_inferential_interval(self):
        rows = [record(f"k{i}", "knowledge", i % 2, i % 2) for i in range(8)]
        result = paired_summary(rows, bootstrap_reps=128)
        self.assertEqual(result["macro_delta"], 0)
        self.assertEqual(result["bootstrap"]["interval"], [0, 0])
        lower, upper = result["hoeffding"]["two_sided_interval"]
        self.assertLess(lower, -0.02)
        self.assertGreater(upper, 0.02)
        self.assertFalse(result["bootstrap"]["usable_as_equivalence_gate"])

    def test_bootstrap_is_seeded_and_invariant_to_row_order(self):
        rows = [record(f"r{i}", f"d{i % 2}", i % 2, (i // 2) % 2) for i in range(16)]
        first = paired_summary(rows, bootstrap_reps=257, seed=19)
        second = paired_summary(reversed(rows), bootstrap_reps=257, seed=19)
        self.assertEqual(first, second)

    def test_more_independent_roots_narrow_hoeffding_bound(self):
        small = [record(f"r{i}", "d", 0, 0) for i in range(20)]
        large = [record(f"r{i}", "d", 0, 0) for i in range(80)]
        a = paired_summary(small, bootstrap_reps=0)
        b = paired_summary(large, bootstrap_reps=0)
        self.assertAlmostEqual(
            a["hoeffding"]["one_sided_radius"], 2 * b["hoeffding"]["one_sided_radius"]
        )

    def test_multiple_comparisons_widen_both_bounds(self):
        rows = [record(f"r{i}", "d", 0, 0.2) for i in range(40)]
        single = paired_summary(rows, comparisons=1, bootstrap_reps=0)
        multiple = paired_summary(rows, comparisons=4, bootstrap_reps=0)
        self.assertGreater(
            multiple["hoeffding"]["one_sided_radius"], single["hoeffding"]["one_sided_radius"]
        )
        self.assertGreater(
            multiple["hoeffding"]["two_sided_radius"], single["hoeffding"]["two_sided_radius"]
        )

    def test_rejects_cluster_split_across_domains(self):
        with self.assertRaisesRegex(ValueError, "spans more than one domain"):
            paired_summary([record("same", "a", 0, 1), record("same", "b", 0, 1)])

    def test_scores_and_options_fail_closed(self):
        bad_rows = [
            [],
            [record("", "d", 0, 1)],
            [record("a", "", 0, 1)],
            [record("a", "d", -0.1, 1)],
            [record("a", "d", 0, 1.1)],
            [record("a", "d", math.nan, 1)],
            [record("a", "d", 0, math.inf)],
            [record("a", "d", "0", 1)],
            [{"cluster_id": "a", "domain": "d", "baseline": 0}],
        ]
        for rows in bad_rows:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                paired_summary(rows)
        valid = [record("a", "d", 0, 1)]
        for kwargs in (
            {"alpha": 0}, {"alpha": 1}, {"alpha": True}, {"comparisons": 0},
            {"comparisons": 1.5}, {"bootstrap_reps": -1}, {"seed": "1"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                paired_summary(valid, **kwargs)

    def test_boolean_correctness_and_fractional_root_scores(self):
        rows = [record("a", "d", False, True), record("b", "d", 0.2, 0.8)]
        result = paired_summary(rows, bootstrap_reps=0)
        self.assertAlmostEqual(result["macro_delta"], 0.8)
        self.assertIsNone(result["bootstrap"]["interval"])


class PlanningTests(unittest.TestCase):
    def test_required_roots_clear_the_strict_bound_with_minimal_count(self):
        effect, floor, alpha, comparisons = 0.25, 0.05, 0.05, 4
        count = required_clusters_for_hoeffding(effect, floor, alpha, comparisons)
        radius = math.sqrt(2 * math.log(comparisons / alpha) / count)
        previous_radius = math.sqrt(2 * math.log(comparisons / alpha) / (count - 1))
        self.assertGreater(effect - radius, floor)
        self.assertLessEqual(effect - previous_radius, floor)

    def test_planning_enforces_twenty_root_minimum(self):
        self.assertEqual(required_clusters_for_hoeffding(1, -1), 20)

    def test_planning_rejects_unreachable_or_invalid_targets(self):
        for effect, floor in ((0.1, 0.1), (0.1, 0.2), (1.1, 0), (math.nan, 0)):
            with self.subTest(effect=effect, floor=floor), self.assertRaises(ValueError):
                required_clusters_for_hoeffding(effect, floor)

    def test_sham_maximum_needs_fifty_nine_independent_roots(self):
        count = required_sham_roots()
        self.assertEqual(count, 59)
        self.assertGreaterEqual(1 - 0.95**count, 0.95)
        self.assertLess(1 - 0.95 ** (count - 1), 0.95)


if __name__ == "__main__":
    unittest.main()

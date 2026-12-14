import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import stats  # noqa: E402


class McNemarTests(unittest.TestCase):
    def test_known_values(self):
        self.assertEqual(stats.mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(stats.mcnemar_exact(0, 5), 0.0625)
        self.assertAlmostEqual(stats.mcnemar_exact(5, 0), 0.0625)
        self.assertEqual(stats.mcnemar_exact(3, 3), 1.0)
        self.assertAlmostEqual(stats.mcnemar_exact(1, 9), 2 * 11 / 1024)
        self.assertAlmostEqual(stats.mcnemar_exact(2, 8), 2 * 56 / 1024)


class BootstrapTests(unittest.TestCase):
    def test_constant_data_has_degenerate_interval(self):
        p, lo, hi = stats.cluster_bootstrap([(1, 1)] * 20, 500)
        self.assertEqual((p, lo, hi), (1.0, 1.0, 1.0))

    def test_point_estimate_and_coverage(self):
        data = [(1, 1)] * 60 + [(0, 1)] * 40
        p, lo, hi = stats.cluster_bootstrap(data, 4000)
        self.assertAlmostEqual(p, 0.6)
        self.assertLess(lo, 0.6)
        self.assertGreater(hi, 0.6)
        # analytic 95 % interval of a proportion is 0.6 +- 0.096
        self.assertAlmostEqual(lo, 0.504, delta=0.02)
        self.assertAlmostEqual(hi, 0.696, delta=0.02)

    def test_clusters_weight_by_count(self):
        p, _, _ = stats.cluster_bootstrap([(3, 3), (0, 1)], 100)
        self.assertAlmostEqual(p, 0.75)

    def test_deterministic_and_empty(self):
        d = [(i % 2, 1) for i in range(30)]
        self.assertEqual(stats.cluster_bootstrap(d, 300), stats.cluster_bootstrap(d, 300))
        self.assertTrue(all(math.isnan(x) for x in stats.cluster_bootstrap([], 10)))


class SampleSizeTests(unittest.TestCase):
    def test_connor_formula(self):
        # psi = 0.2, delta = 0.05: ((1.95996*sqrt(.2) + 0.84162*sqrt(.1975))^2) / .0025 = 625.5
        self.assertAlmostEqual(stats.pairs_needed(1000, 200, 0.05), 626, delta=1)

    def test_more_noise_needs_more_pairs(self):
        self.assertGreater(stats.pairs_needed(1000, 300, 0.02), stats.pairs_needed(1000, 100, 0.02))

    def test_bigger_effect_needs_fewer(self):
        self.assertLess(stats.pairs_needed(1000, 100, 0.05), stats.pairs_needed(1000, 100, 0.02))

    def test_zero_discordant_is_finite(self):
        self.assertGreater(stats.pairs_needed(200, 0, 0.02), 0)


class VerdictTests(unittest.TestCase):
    def test_b_better_and_worse(self):
        self.assertEqual(stats.verdict(2, 20, 200), "B better")
        self.assertEqual(stats.verdict(20, 2, 200), "B worse")

    def test_no_difference_mentions_pairs_and_effect(self):
        v = stats.verdict(10, 11, 200)
        self.assertTrue(v.startswith("no difference detected (would need about "), v)
        self.assertIn("more pairs to detect a 2-point effect)", v)

    def test_identical_runs(self):
        v = stats.verdict(0, 0, 200)
        self.assertTrue(v.startswith("no difference detected"), v)

    def test_large_sample_already_enough(self):
        v = stats.verdict(500, 505, 100000, 2)
        self.assertIn("already have been detected", v)


if __name__ == "__main__":
    unittest.main()


import unittest
import numpy as np

from estimators.direct_variations import (
    compute_first_order_variations,
    compute_second_order_variations,
    estimate_hurst_direct,
    estimate_hurst_direct2
)

from estimators.discrete_variations import (
    compute_variations,
    compute_quadratic_variations,
    estimate_hurst
)


class TestHurstEstimators(unittest.TestCase):

    def setUp(self):
        self.path = np.array([0, 1, 3, 6], dtype=float)

    def test_first_order_variations(self):
        result = compute_first_order_variations(self.path)
        self.assertAlmostEqual(result, 14 / 3)

    def test_second_order_variations(self):
        path = np.array([0, 1, 4, 9], dtype=float)
        result = compute_second_order_variations(path)
        self.assertAlmostEqual(result, 4)

    def test_filter1(self):
        result = compute_variations(self.path, 1, "filter1")
        np.testing.assert_array_equal(result, [1, 2, 3])

    def test_filter2(self):
        result = compute_variations(
            np.array([0, 1, 4, 9], dtype=float), 1, "filter2"
        )
        np.testing.assert_array_equal(result, [2, 2])

    def test_invalid_filter(self):
        with self.assertRaises(ValueError):
            compute_variations(self.path, 1, "invalid")

    def test_direct_estimators(self):
        rng = np.random.default_rng(42)
        path = np.concatenate(([0], np.cumsum(rng.normal(size=512))))

        self.assertTrue(np.isfinite(estimate_hurst_direct(path)))
        self.assertTrue(np.isfinite(estimate_hurst_direct2(path)))

    def test_multiscale_estimator(self):
        rng = np.random.default_rng(42)
        path = np.concatenate(([0], np.cumsum(rng.normal(size=512))))

        h, c = estimate_hurst(path, 5, "filter1")

        self.assertTrue(np.isfinite(h))
        self.assertTrue(np.isfinite(c))


if __name__ == "__main__":
    unittest.main()

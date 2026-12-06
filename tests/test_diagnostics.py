import unittest
import numpy as np
from analysis.series_diagnostics import analyze_series


class TestSeriesDiagnostics(unittest.TestCase):

    def test_basic_statistics(self):
        result = analyze_series([1, 2, 3, 4, 5])
        self.assertEqual(result["observations"], 5)
        self.assertAlmostEqual(result["mean"], 3.0)

    def test_missing_values(self):
        result = analyze_series([1, np.nan, 3])
        self.assertEqual(result["missing_values"], 1)
        self.assertEqual(result["valid_observations"], 2)

    def test_infinite_values(self):
        result = analyze_series([1, np.inf, 3])
        self.assertEqual(result["infinite_values"], 1)

    def test_empty_series(self):
        with self.assertRaises(ValueError):
            analyze_series([])


if __name__ == "__main__":
    unittest.main()
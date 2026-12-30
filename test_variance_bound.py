"""Regression checks for bounds derived from the repository's saved result."""

import unittest
from fractions import Fraction

from review import load
from variance_bound import audit, bounds


class VarianceTests(unittest.TestCase):
    def setUp(self):
        self.record = load()
        self.ranges = bounds(self.record)

    def test_shape_constraints(self):
        self.assertEqual(list(self.ranges), list(range(6, 16)))
        self.assertEqual(self.ranges[15], (100, 100))

    def test_rounding_envelope(self):
        self.assertEqual(self.ranges[6], (Fraction("94.715"), Fraction("94.725")))

    def test_threshold(self):
        self.assertLess(self.ranges[6][1], 95)
        self.assertGreater(self.ranges[7][0], 95)
        self.assertEqual(audit(self.record)["first_guaranteed_95"], 7)

    def test_remaining_variance(self):
        for m, (lower, upper) in self.ranges.items():
            self.assertEqual(100 - lower, Fraction("5.285") * (15 - m) / 9)
            self.assertLessEqual(lower, upper)
            self.assertLessEqual(upper, 100)

    def test_outward_rounding(self):
        for row in audit(self.record)["intervals"]:
            lo, hi = self.ranges[row["components"]]
            self.assertLessEqual(Fraction(str(row["lower_percent"])), lo)
            self.assertGreaterEqual(Fraction(str(row["upper_percent"])), hi)
        self.assertEqual(audit(self.record)["intervals"][1]["lower_percent"], 95.302)

    def test_inconsistent_grid(self):
        self.record["total_descriptors"] -= 1
        with self.assertRaises(ValueError):
            bounds(self.record)

    def test_inconsistent_rank(self):
        self.record["features"][1] = 16
        with self.assertRaisesRegex(ValueError, "additional"):
            bounds(self.record)

    def test_impossible_sum(self):
        self.record["retained_percent"] = 0
        with self.assertRaisesRegex(ValueError, "ordered"):
            bounds(self.record)

    def test_wrong_precision(self):
        self.record["retained_percent"] += 0.001
        with self.assertRaisesRegex(ValueError, "hundredths"):
            bounds(self.record)


if __name__ == "__main__":
    unittest.main()

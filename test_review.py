import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from features import fit_features, grid, histogram, preprocess, read_images
from review import check, load


class TestReport(unittest.TestCase):
    def test_counts(self):
        d = load()
        self.assertEqual(check(d), 1024)
        self.assertEqual(d["total_descriptors"], 48128)
        self.assertEqual(d["histograms"], [47, 16])
        self.assertEqual(d["features"], [47, 6])

    def test_scope(self):
        d = load()
        self.assertEqual(d["retained_percent"], 94.72)
        self.assertIs(d["split_completed"], False)

    def test_mismatches(self):
        for k, v in [
            ("images", 46),
            ("grid_step", 0),
            ("visual_words", 17),
            ("features", [47, 18]),
            ("retained_percent", 101),
        ]:
            with self.subTest(key=k), self.assertRaises(ValueError):
                check({**load(), k: v})


class TestPipeline(unittest.TestCase):
    def test_grid(self):
        points = grid()
        self.assertEqual(len({p.pt for p in points}), 1024)
        self.assertEqual(points[0].pt, (0, 0))
        self.assertEqual(points[-1].pt, (248, 248))

    def test_bins(self):
        ids = np.arange(16)
        expected, _ = np.histogram(ids, bins=range(17), density=True)
        np.testing.assert_array_equal(histogram(ids), expected)

    def test_invalid_bin(self):
        for ids in ([], [-1], [16]):
            with self.assertRaises(ValueError):
                histogram(ids)

    def test_missing_image(self):
        with self.assertRaises(ValueError):
            preprocess(None)

    def test_empty_input(self):
        with self.assertRaises(ValueError):
            fit_features([])

    def test_empty_folder(self):
        with TemporaryDirectory() as folder, self.assertRaises(ValueError):
            list(read_images(Path(folder)))

import unittest

import numpy as np
from sklearn.datasets import load_iris

from ml_studies import clustering, vision


class ClusterTests(unittest.TestCase):
    def test_species_labels_only_affect_external_comparison(self):
        features, labels = load_iris(return_X_y=True)
        first = clustering.compare(features, labels, repeats=2)
        second = clustering.compare(features, np.roll(labels, 17), repeats=2)
        self.assertEqual([row["k"] for row in first], list(range(2, 7)))
        for left, right in zip(first, second, strict=True):
            for metric in ("silhouette", "subsample_ari"):
                self.assertAlmostEqual(left[metric], right[metric])
        self.assertNotEqual(first[0]["species_ari"], second[0]["species_ari"])


class VisionTests(unittest.TestCase):
    def test_translation_crops_and_never_wraps(self):
        image = np.array([[[1, 2, 3], [4, 5, 6]]])
        np.testing.assert_array_equal(vision.shift(image, 1), [[[0, 1, 2], [0, 4, 5]]])
        np.testing.assert_array_equal(vision.shift(image, -1), [[[2, 3, 0], [5, 6, 0]]])
        np.testing.assert_array_equal(image, [[[1, 2, 3], [4, 5, 6]]])

    def test_invalid_offset(self):
        with self.assertRaises(ValueError):
            vision.shift(np.ones((1, 8, 8)), 2)

    def test_same_test_population_for_six_comparisons(self):
        rows = vision.run()
        self.assertEqual(len({(r["model"], r["view"]) for r in rows}), 6)
        for row in rows:
            self.assertEqual(row["test_rows"], 450)
            self.assertTrue(0 <= row["accuracy"] <= 1)

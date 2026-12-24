import unittest

import numpy as np

from ml_studies.audiobooks import estimate, prepare


class SplitTests(unittest.TestCase):
    def setUp(self):
        ids = np.arange(100)
        self.data = np.column_stack((ids, ids * 2, np.ones(100), ids % 5 == 0))

    def test_holdout_cannot_change_training(self):
        splits, mean, scale = prepare(self.data)
        held = np.random.default_rng(42).permutation(100)[75:]
        self.data[held, 1] = 1e6
        changed, new_mean, new_scale = prepare(self.data)
        np.testing.assert_array_equal(mean, new_mean)
        np.testing.assert_array_equal(scale, new_scale)
        np.testing.assert_array_equal(splits["train"][0], changed["train"][0])

    def test_balance_only_training(self):
        splits, _, _ = prepare(self.data)
        self.assertEqual(splits["train"][1].mean(), 0.5)
        self.assertTrue(np.isfinite(splits["train"][0]).all())
        held = np.random.default_rng(42).permutation(100)[75:]
        actual = np.concatenate([splits[key][1] for key in ("validation", "test")])
        np.testing.assert_array_equal(actual, self.data[held, -1])

    def test_single_class_holdouts(self):
        order = np.random.default_rng(42).permutation(100)
        for name, indices in (("validation", order[75:90]), ("test", order[90:])):
            data = self.data.copy()
            data[indices, -1] = 0
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                prepare(data)

    def test_repeated_customers(self):
        self.data[1, 0] = self.data[0, 0]
        with self.assertRaises(ValueError):
            prepare(self.data)

    def test_predictions_are_independent_of_test_labels(self):
        splits, _, _ = prepare(self.data)
        predictions = estimate(splits)
        features, labels = splits["test"]
        splits["test"] = (features, 1 - labels)
        changed = estimate(splits)
        for name, values in predictions.items():
            np.testing.assert_array_equal(values, changed[name])
            self.assertTrue(np.all((values >= 0) & (values <= 1)))

    def test_invalid_observations(self):
        for column, value in ((1, np.inf), (-1, 2)):
            data = self.data.copy()
            data[0, column] = value
            with self.assertRaises(ValueError):
                prepare(data)

    def test_ids_are_excluded_from_features(self):
        before = prepare(self.data)[0]
        self.data[:, 0] *= -3
        after = prepare(self.data)[0]
        for name in before:
            np.testing.assert_array_equal(before[name][0], after[name][0])

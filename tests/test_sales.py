import unittest

import numpy as np
import pandas as pd

from ml_studies import sales


class SalesTests(unittest.TestCase):
    def setUp(self):
        self.games = pd.DataFrame({name: [0, 1] for name in sales.FEATURES})
        self.games["unit_price"] = [19.99, 39.99]
        self.games["total_earnings"] = [10000, 20000]

    def test_target_is_earnings_regardless_of_column_order(self):
        for table in (self.games, self.games.iloc[:, ::-1]):
            inputs, labels = sales.separate(table)
            self.assertNotIn("total_earnings", inputs)
            np.testing.assert_array_equal(labels, [10000, 20000])
            np.testing.assert_array_equal(inputs.unit_price, [19.99, 39.99])
            self.assertEqual(tuple(inputs), sales.FEATURES)

    def test_invalid_schema_and_nonfinite_inputs(self):
        for invalid in (
            self.games.drop(columns="unit_price"),
            self.games.assign(extra=2),
            self.games.assign(critic_rating=np.nan),
            pd.concat([self.games, self.games[["unit_price"]]], axis=1),
        ):
            with self.assertRaises(ValueError):
                sales.separate(invalid)

    def test_original_tables_and_novel_combinations(self):
        (train, target), (test, truth) = sales.load()
        self.assertEqual(train.shape, (1000, 9))
        self.assertEqual(test.shape, (400, 9))
        self.assertEqual(target.name, "total_earnings")
        self.assertEqual(truth.name, "total_earnings")
        unseen = sales.unseen_mask(train, test)
        self.assertEqual(int(unseen.sum()), 102)
        self.assertEqual(len(set(map(tuple, test[unseen].to_numpy()))), 85)
        full_rows = sales.unseen_mask(train.assign(target=target), test.assign(target=truth))
        self.assertEqual(int((~full_rows).sum()), 112)

    def test_training_target_changes_do_not_change_inputs(self):
        features, _ = sales.separate(self.games)
        other, _ = sales.separate(self.games.assign(total_earnings=0))
        pd.testing.assert_frame_equal(features, other)

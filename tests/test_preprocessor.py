"""tests/test_preprocessor.py – Unit tests for preprocessing (unittest)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.loader import _generate_synthetic
from src.data.preprocessor import (
    split_features_target, make_train_test_split, get_eda_summary,
)


class TestSplitFeaturesTarget(unittest.TestCase):
    def setUp(self):
        self.df = _generate_synthetic(n_samples=2000)

    def test_target_not_in_X(self):
        X, y = split_features_target(self.df)
        self.assertNotIn("Class", X.columns)

    def test_y_name(self):
        _, y = split_features_target(self.df)
        self.assertEqual(y.name, "Class")

    def test_shapes(self):
        X, y = split_features_target(self.df)
        self.assertEqual(len(X), len(self.df))
        self.assertEqual(X.shape[1], self.df.shape[1] - 1)


class TestMakeTrainTestSplit(unittest.TestCase):
    def setUp(self):
        df = _generate_synthetic(n_samples=2000)
        X, y = split_features_target(df)
        self.X_tr, self.X_te, self.y_tr, self.y_te = \
            make_train_test_split(X, y, test_size=0.2)
        self.n = len(df)

    def test_total_size(self):
        self.assertEqual(len(self.X_tr) + len(self.X_te), self.n)

    def test_test_ratio(self):
        ratio = len(self.X_te) / self.n
        self.assertAlmostEqual(ratio, 0.2, delta=0.02)

    def test_stratification(self):
        train_rate = self.y_tr.mean()
        test_rate  = self.y_te.mean()
        self.assertAlmostEqual(train_rate, test_rate, delta=0.005)

    def test_disjoint_indices(self):
        overlap = set(self.X_tr.index) & set(self.X_te.index)
        self.assertEqual(len(overlap), 0)


class TestGetEdaSummary(unittest.TestCase):
    def setUp(self):
        df = _generate_synthetic(n_samples=2000)
        self.summary = get_eda_summary(df)
        self.n = len(df)

    def test_required_keys(self):
        for key in ["n_total","n_fraud","n_legit","fraud_rate_pct",
                    "imbalance_ratio","missing_values","top10_corr_with_target"]:
            self.assertIn(key, self.summary)

    def test_counts_add_up(self):
        self.assertEqual(
            self.summary["n_fraud"] + self.summary["n_legit"],
            self.summary["n_total"]
        )

    def test_fraud_rate_range(self):
        self.assertGreater(self.summary["fraud_rate_pct"], 0)
        self.assertLess(self.summary["fraud_rate_pct"], 100)

    def test_no_missing(self):
        self.assertEqual(self.summary["missing_values"], 0)

    def test_top10_count(self):
        self.assertEqual(len(self.summary["top10_corr_with_target"]), 10)


if __name__ == "__main__":
    unittest.main()

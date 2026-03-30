"""tests/test_loader.py – Unit tests for the data loader (unittest)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
from src.data.loader import load_dataset, _generate_synthetic, _validate


class TestGenerateSynthetic(unittest.TestCase):
    def setUp(self):
        self.df = _generate_synthetic(n_samples=1000)

    def test_shape(self):
        self.assertEqual(len(self.df), 1000)

    def test_columns_present(self):
        self.assertIn("Class",  self.df.columns)
        self.assertIn("Amount", self.df.columns)
        self.assertIn("Time",   self.df.columns)
        for i in range(1, 29):
            self.assertIn(f"V{i}", self.df.columns)

    def test_binary_labels(self):
        self.assertTrue(set(self.df["Class"].unique()).issubset({0, 1}))

    def test_fraud_present(self):
        df = _generate_synthetic(n_samples=5000)
        self.assertGreater(df["Class"].sum(), 0)

    def test_no_missing(self):
        self.assertEqual(self.df.isnull().sum().sum(), 0)

    def test_amount_positive(self):
        self.assertTrue((self.df["Amount"] >= 0).all())

    def test_time_range(self):
        self.assertGreaterEqual(self.df["Time"].min(), 0)
        self.assertLessEqual(self.df["Time"].max(), 172_793)


class TestValidate(unittest.TestCase):
    def test_valid_df_passes(self):
        df = _generate_synthetic(n_samples=500)
        _validate(df)   # must not raise

    def test_missing_target_raises(self):
        df = _generate_synthetic(n_samples=100).drop(columns=["Class"])
        with self.assertRaises(AssertionError):
            _validate(df)


class TestLoadDataset(unittest.TestCase):
    def test_synthetic_fallback(self):
        import tempfile, os
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "creditcard.csv"
            df = load_dataset(path=missing, synthetic_fallback=True,
                              synthetic_n_samples=500)
            self.assertIsInstance(df, pd.DataFrame)
            self.assertEqual(len(df), 500)

    def test_raises_without_fallback(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "creditcard.csv"
            with self.assertRaises(FileNotFoundError):
                load_dataset(path=missing, synthetic_fallback=False)


if __name__ == "__main__":
    unittest.main()

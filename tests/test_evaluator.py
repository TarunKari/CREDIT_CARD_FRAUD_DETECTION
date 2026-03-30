"""tests/test_evaluator.py – Unit tests for evaluation & factory (unittest)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.loader import _generate_synthetic
from src.data.preprocessor import split_features_target, make_train_test_split
from src.models.model_factory import build_pipeline, get_param_grid
from src.evaluation.evaluator import run_cv_baseline, evaluate_on_test


def _make_data(n=2000):
    df = _generate_synthetic(n_samples=n)
    X, y = split_features_target(df)
    return make_train_test_split(X, y, test_size=0.25)


class TestModelFactory(unittest.TestCase):
    def test_lr_builds(self):
        pipe = build_pipeline("logistic_regression")
        self.assertIsNotNone(pipe)

    def test_rf_builds(self):
        pipe = build_pipeline("random_forest")
        self.assertIsNotNone(pipe)

    def test_unknown_raises(self):
        with self.assertRaises(ValueError):
            build_pipeline("unicorn_model")

    def test_lr_param_grid_has_C(self):
        grid = get_param_grid("logistic_regression")
        self.assertTrue(any("C" in k for k in grid))

    def test_rf_param_grid_has_estimators(self):
        grid = get_param_grid("random_forest")
        self.assertTrue(any("n_estimators" in k for k in grid))


class TestRunCvBaseline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = _make_data(2000)

    def test_returns_dict(self):
        X_tr, _, y_tr, _ = self.data
        pipe = build_pipeline("logistic_regression")
        result = run_cv_baseline(pipe, X_tr, y_tr, "lr", n_splits=3)
        self.assertIsInstance(result, dict)

    def test_required_keys(self):
        X_tr, _, y_tr, _ = self.data
        pipe = build_pipeline("logistic_regression")
        result = run_cv_baseline(pipe, X_tr, y_tr, "lr", n_splits=3)
        for key in ["f1_mean","f1_std","precision_mean","recall_mean"]:
            self.assertIn(key, result)

    def test_f1_in_range(self):
        X_tr, _, y_tr, _ = self.data
        pipe = build_pipeline("logistic_regression")
        result = run_cv_baseline(pipe, X_tr, y_tr, "lr", n_splits=3)
        self.assertGreaterEqual(result["f1_mean"], 0.0)
        self.assertLessEqual(result["f1_mean"], 1.0)
        self.assertGreaterEqual(result["f1_std"], 0.0)


class TestEvaluateOnTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        X_tr, X_te, y_tr, y_te = _make_data(2000)
        pipe = build_pipeline("logistic_regression")
        pipe.fit(X_tr, y_tr)
        cls.result = evaluate_on_test(pipe, X_te, y_te, "LR")
        cls.n_test  = len(y_te)

    def test_returns_dict(self):
        self.assertIsInstance(self.result, dict)

    def test_required_keys(self):
        for key in ["precision","recall","f1","accuracy",
                    "roc_auc","avg_precision","TP","TN","FP","FN"]:
            self.assertIn(key, self.result)

    def test_metrics_in_range(self):
        for m in ["precision","recall","f1","accuracy","roc_auc"]:
            self.assertGreaterEqual(self.result[m], 0.0)
            self.assertLessEqual(self.result[m], 1.0)

    def test_confusion_matrix_sums_to_n(self):
        total = sum(self.result[k] for k in ["TP","TN","FP","FN"])
        self.assertEqual(total, self.n_test)

    def test_proba_shape_and_range(self):
        proba = self.result["y_proba"]
        self.assertEqual(len(proba), self.n_test)
        self.assertTrue(((proba >= 0) & (proba <= 1)).all())


if __name__ == "__main__":
    unittest.main()

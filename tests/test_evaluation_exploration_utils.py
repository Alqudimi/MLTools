"""Contract tests for ModelEvaluator, DataExplorer, and utils helpers."""

import os
import pandas as pd
import numpy as np
import pytest

from mltools import Config, DataExplorer
from mltools.evaluation import ModelEvaluator
from mltools.utils import save_model, load_model, optimize_memory, detect_feature_types
from mltools.utils.helpers import handle_missing_values


# ---------------------------------------------------------------------------
# ModelEvaluator
# ---------------------------------------------------------------------------

class TestModelEvaluator:
    def test_classification_metrics_keys(self):
        evaluator = ModelEvaluator()
        y_true = np.array([0, 1, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 0, 1])
        metrics = evaluator.evaluate_classification(y_true, y_pred)
        for key in ("accuracy", "precision", "recall", "f1", "confusion_matrix"):
            assert key in metrics

    def test_perfect_predictions_accuracy_one(self):
        evaluator = ModelEvaluator()
        y = np.array([0, 1, 0, 1, 0, 1])
        metrics = evaluator.evaluate_classification(y, y)
        assert metrics["accuracy"] == 1.0
        assert metrics["f1"] == 1.0

    def test_regression_metrics_keys(self):
        evaluator = ModelEvaluator()
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.array([1.1, 2.2, 2.9, 3.8])
        metrics = evaluator.evaluate_regression(y_true, y_pred)
        for key in ("mse", "rmse", "mae", "r2"):
            assert key in metrics
        assert metrics["mse"] >= 0
        assert 0.0 <= metrics["r2"] <= 1.0

    def test_perfect_regression_predictions(self):
        evaluator = ModelEvaluator()
        y = np.array([1.0, 2.0, 3.0, 4.0])
        metrics = evaluator.evaluate_regression(y, y)
        assert metrics["mse"] == 0.0
        assert metrics["r2"] == 1.0

    def test_mismatched_lengths_raises(self):
        evaluator = ModelEvaluator()
        with pytest.raises(ValueError):
            evaluator.evaluate_classification(np.array([0, 1]), np.array([0, 1, 0]))

    def test_get_results_after_evaluate(self):
        evaluator = ModelEvaluator()
        y = np.array([0, 1, 1, 0])
        evaluator.evaluate_classification(y, y)
        assert evaluator.get_results() is not None


# ---------------------------------------------------------------------------
# DataExplorer
# ---------------------------------------------------------------------------

class TestDataExplorer:
    def test_summary_statistics_columns(self):
        """Summary statistics must include descriptive stats plus the
        library's missing-value profile columns."""
        data = pd.DataFrame(
            {"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0], "c": ["x", "y", "z"]}
        )
        explorer = DataExplorer(data)
        summary = explorer.summary_statistics()
        for key in ("mean", "std", "missing", "missing_pct"):
            assert key in summary.columns
        # the categorical column must still be profiled
        assert "c" in summary.columns or "c" in summary.index

    def test_missing_value_analysis(self):
        """analyze_missing_values must report each column with missing
        values together with its percentage, as a column-oriented table."""
        data = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [np.nan, np.nan, np.nan]})
        explorer = DataExplorer(data)
        missing = explorer.analyze_missing_values()
        assert "column" in missing.columns
        assert "missing_percentage" in missing.columns
        reported = set(missing["column"])
        assert reported == {"a", "b"}, "both columns with NaNs must be reported"
        row_b = missing.loc[missing["column"] == "b"].iloc[0]
        assert row_b["missing_percentage"] == 100.0
        assert row_b["missing_count"] == 3

    def test_correlation_analysis(self):
        rng = np.random.default_rng(42)
        a = rng.standard_normal(50)
        data = pd.DataFrame({"a": a, "b": a + rng.standard_normal(50) * 0.1})
        explorer = DataExplorer(data)
        corr = explorer.correlation_analysis()
        assert corr.loc["a", "b"] > 0.9

    def test_generate_report_keys(self):
        data = pd.DataFrame(
            {"a": [1.0, 2.0, 3.0, 4.0], "b": [4.0, 5.0, 6.0, 7.0], "target": [0, 1, 0, 1]}
        )
        explorer = DataExplorer(data.drop(columns=["target"]))
        report = explorer.generate_report()
        assert isinstance(report, dict)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

class TestConfig:
    def test_save_and_load_roundtrip(self, tmp_path):
        config = Config()
        config.random_state = 7
        config.preprocessing["scale_numerical"] = "standard"
        path = tmp_path / "config.json"
        config.save(str(path))
        loaded = Config.load(str(path))
        assert loaded.random_state == 7
        assert loaded.preprocessing["scale_numerical"] == "standard"

    def test_defaults(self):
        config = Config()
        assert config.random_state == 42
        assert config.preprocessing["handle_missing"] == "smart"
        assert config.splitting["test_size"] == 0.2

    def test_update_scopes_to_dict(self):
        config = Config()
        config.update(preprocessing={"handle_missing": "drop"})
        assert config.preprocessing["handle_missing"] == "drop"
        # unrelated keys are untouched
        assert config.random_state == 42


# ---------------------------------------------------------------------------
# helpers: optimize_memory, detect_feature_types, save/load_model
# ---------------------------------------------------------------------------

class TestUtilsHelpers:
    def test_detect_feature_types_classes_columns(self):
        data = pd.DataFrame(
            {
                "num": [1.0, 2.0, 3.0],
                "cat": ["a", "b", "a"],
            }
        )
        types = detect_feature_types(data)
        assert "num" in types["numerical"]
        assert "cat" in types["categorical"]

    def test_detect_feature_types_datetime_columns(self):
        data = pd.DataFrame(
            {"ts": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])}
        )
        types = detect_feature_types(data)
        assert "ts" in types["datetime"]

    def test_optimize_memory_preserves_values(self):
        data = pd.DataFrame(
            {
                "small_int": [1, 2, 3],
                "big_float": [1.5, 2.5, 3.5],
            }
        )
        out = optimize_memory(data)
        pd.testing.assert_frame_equal(data, out, check_dtype=False)

    def test_save_load_model_roundtrip(self, tmp_path):
        from sklearn.tree import DecisionTreeClassifier

        model = DecisionTreeClassifier(random_state=42)
        model.fit([[0], [1]], [0, 1])
        path = str(tmp_path / "model.joblib")
        save_model(model, path)
        loaded = load_model(path)
        np.testing.assert_array_equal(
            model.predict([[0], [1]]), loaded.predict([[0], [1]])
        )

    def test_save_model_creates_parent_directories(self, tmp_path):
        from sklearn.tree import DecisionTreeClassifier

        model = DecisionTreeClassifier()
        path = str(tmp_path / "nested" / "deep" / "model.joblib")
        save_model(model, path)
        assert os.path.exists(path)

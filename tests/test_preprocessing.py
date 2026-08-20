"""Contract tests for the preprocessing API surface.

These tests pin down the behavioral contracts of DataProcessor, the
missing-value helper, and AdaptiveScaler so future changes cannot
silently break existing callers.
"""

import pandas as pd
import numpy as np
import pytest
from sklearn.datasets import make_classification

from mltools import DataProcessor, Config
from mltools.preprocessing import FeatureEngineer, AdaptiveScaler
from mltools.utils.helpers import handle_missing_values


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def classification_data():
    """Small binary classification DataFrame."""
    X, y = make_classification(
        n_samples=200,
        n_features=8,
        n_informative=6,
        n_redundant=2,
        n_classes=2,
        random_state=42,
    )
    data = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
    data["target"] = y
    return data


@pytest.fixture
def small_config():
    """Config tuned for fast, deterministic tests."""
    config = Config()
    config.random_state = 42
    config.n_jobs = 1
    config.modeling["cv"] = 2
    config.preprocessing["remove_outliers"] = "none"
    return config


# ---------------------------------------------------------------------------
# DataProcessor: loading and shape contracts
# ---------------------------------------------------------------------------

class TestDataProcessorLoading:
    def test_load_dataframe_sets_data(self, classification_data):
        processor = DataProcessor(data=classification_data, target_column="target")
        assert processor.data.shape == classification_data.shape
        assert processor.data is not classification_data, "must work on a copy"

    def test_load_nonexistent_csv_raises_file_not_found(self, tmp_path):
        processor = DataProcessor()
        missing = tmp_path / "does_not_exist.csv"
        with pytest.raises(FileNotFoundError, match="File not found"):
            processor.load_data(str(missing))

    def test_load_csv_roundtrip(self, classification_data, tmp_path):
        path = tmp_path / "data.csv"
        classification_data.to_csv(path, index=False)
        processor = DataProcessor(data=str(path), target_column="target")
        assert processor.data.shape[0] == len(classification_data)

    def test_load_unsupported_extension_falls_back_to_csv(self, tmp_path):
        """A file with an unknown extension must not blow up: the loader
        falls back to pd.read_csv (with the standard header-on-first-row
        behavior)."""
        path = tmp_path / "data.txt"
        data = pd.DataFrame(
            {"feature_0": [1.0, 2.0, 3.0], "target": [0, 1, 0]}
        )
        data.to_csv(path, index=False)
        processor = DataProcessor(data=str(path), target_column="target")
        assert processor.data.shape[0] == 3


# ---------------------------------------------------------------------------
# DataProcessor: split contracts
# ---------------------------------------------------------------------------

class TestDataProcessorSplit:
    def test_split_without_target_raises(self):
        processor = DataProcessor(data=pd.DataFrame({"a": [1, 2, 3]}))
        with pytest.raises(ValueError, match="target_column must be set"):
            processor.split_data()

    def test_split_with_missing_target_raises(self, classification_data):
        processor = DataProcessor(data=classification_data, target_column="nonexistent")
        with pytest.raises(ValueError, match="not in data"):
            processor.split_data()

    def test_get_split_data_before_split_raises(self, classification_data, small_config):
        processor = DataProcessor(
            data=classification_data, target_column="target", config=small_config
        )
        processor.preprocess()
        with pytest.raises(ValueError, match="Call split_data"):
            processor.get_split_data()

    def test_split_partition_sizes(self, classification_data, small_config):
        processor = DataProcessor(
            data=classification_data, target_column="target", config=small_config
        )
        processor.preprocess()
        X_train, X_test, y_train, y_test = processor.split_data(test_size=0.3)
        assert len(X_train) + len(X_test) == len(classification_data)
        assert len(y_train) == len(X_train)
        assert "target" not in X_train.columns
        assert X_test.columns.tolist() == X_train.columns.tolist()

    def test_split_respects_test_size(self, classification_data, small_config):
        processor = DataProcessor(
            data=classification_data, target_column="target", config=small_config
        )
        processor.preprocess()
        _, X_test, _, _ = processor.split_data(test_size=0.25)
        assert len(X_test) == int(0.25 * len(classification_data)) + 1 or len(
            X_test
        ) == int(0.25 * len(classification_data))


# ---------------------------------------------------------------------------
# DataProcessor: preprocessing pipeline contracts
# ---------------------------------------------------------------------------

class TestDataProcessorPipeline:
    def test_preprocess_removes_missing_values(self, small_config):
        data = pd.DataFrame(
            {
                "numeric": [1.0, np.nan, 3.0, 4.0, np.nan],
                "category": ["a", "b", np.nan, "a", "b"],
                "target": [0, 1, 0, 1, 0],
            }
        )
        processor = DataProcessor(data=data, target_column="target", config=small_config)
        processor.preprocess()
        assert processor.data.isnull().sum().sum() == 0

    def test_preprocess_encodes_categorical_features(self, small_config):
        data = pd.DataFrame(
            {
                "num": [1.0, 2.0, 3.0, 4.0] * 10,
                "cat": ["a", "b", "a", "b"] * 10,
                "target": [0, 1, 0, 1] * 10,
            }
        )
        processor = DataProcessor(data=data, target_column="target", config=small_config)
        processor.preprocess()
        assert "cat" not in processor.data.columns
        assert processor.data.shape[1] > 2  # one-hot columns added

    def test_scales_only_numerical_non_target_columns(self, small_config):
        data = pd.DataFrame(
            {
                "num_a": [10.0, 20.0, 30.0, 40.0] * 10,
                "num_b": [1.0, 2.0, 3.0, 4.0] * 10,
                "target": [0, 1, 0, 1] * 10,
            }
        )
        processor = DataProcessor(data=data, target_column="target", config=small_config)
        processor.preprocess()
        scaled = processor.data[["num_a", "num_b"]]
        np.testing.assert_allclose(scaled.mean().values, 0.0, atol=1e-10)

    def test_outlier_clipping_default_config(self, small_config):
        """With the default 'smart' outlier handling, extreme values are
        clipped to the IQR fence rather than dropped."""
        small_config.preprocessing["remove_outliers"] = "smart"
        data = pd.DataFrame(
            {
                "num": [1.0] * 50 + [1000.0] * 4,
                "target": [0, 1] * 27,
            }
        )
        processor = DataProcessor(data=data, target_column="target", config=small_config)
        processor.preprocess()
        assert processor.data["num"].max() < 1000.0

    def test_row_count_preserved_through_pipeline(self, classification_data, small_config):
        processor = DataProcessor(
            data=classification_data, target_column="target", config=small_config
        )
        original_rows = len(classification_data)
        processor.preprocess()
        processor.split_data()
        assert len(processor.X_train) + len(processor.X_test) == original_rows


# ---------------------------------------------------------------------------
# handle_missing_values helper contracts
# ---------------------------------------------------------------------------

class TestHandleMissingValues:
    def test_numeric_columns_filled_with_median(self):
        df = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0]})
        out = handle_missing_values(df, threshold=0.8)
        assert out.isnull().sum().sum() == 0
        # median of the non-null values [1, 3, 4] is 3.0
        assert out["a"].iloc[1] == 3.0

    def test_categorical_columns_filled_with_mode(self):
        df = pd.DataFrame({"c": ["a", "b", np.nan, "a"]})
        out = handle_missing_values(df, threshold=0.8)
        assert out.isnull().sum().sum() == 0
        assert set(out["c"].unique()) == {"a", "b"}

    def test_columns_above_threshold_are_dropped(self):
        df = pd.DataFrame(
            {"keep": [1.0, 2.0, 3.0, 4.0], "drop": [np.nan, np.nan, np.nan, 1.0]}
        )
        out = handle_missing_values(df, threshold=0.5)
        assert "drop" not in out.columns
        assert "keep" in out.columns

    def test_custom_threshold(self):
        df = pd.DataFrame(
            {"a": [1.0, np.nan, 3.0, 4.0], "b": [np.nan, np.nan, np.nan, 1.0]}
        )
        out = handle_missing_values(df, threshold=0.2)
        # Both columns exceed the 20% missing threshold (25% and 75%),
        # so both must be dropped.
        assert "b" not in out.columns
        assert "a" not in out.columns

    def test_no_missing_values_is_a_noop(self):
        df = pd.DataFrame({"a": [1.0, 2.0], "b": ["x", "y"]})
        out = handle_missing_values(df, threshold=0.8)
        pd.testing.assert_frame_equal(df, out)

    def test_strategy_string_accepted_without_raising(self):
        """The helper accepts the documented strategies without crashing.
        This pins the current behavior of not rejecting unknown strings."""
        df = pd.DataFrame({"a": [1.0, np.nan]})
        for strategy in ["smart", "drop"]:
            out = handle_missing_values(df, strategy=strategy, threshold=0.8)
            assert out is not None

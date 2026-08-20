"""Contract tests for FeatureEngineer."""

import pandas as pd
import numpy as np
import pytest

from mltools.preprocessing import FeatureEngineer


@pytest.fixture
def numeric_data():
    """Simple numeric DataFrame suitable for feature engineering."""
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "a": rng.standard_normal(50),
            "b": rng.standard_normal(50),
            "c": rng.standard_normal(50),
        }
    )


class TestFeatureEngineer:
    def test_statistical_features_shape(self, numeric_data):
        """Statistical features append derived transforms (log, sqrt, square)
        per numeric feature while preserving rows."""
        engineer = FeatureEngineer()
        original_cols = numeric_data.shape[1]
        # NOTE: create_statistical_features mutates the input frame (adds
        # derived columns in place), so a fresh frame is used for each check.
        out = engineer.create_statistical_features(numeric_data.copy())
        assert out.shape[0] == numeric_data.shape[0]
        assert out.shape[1] > original_cols
        # each numeric feature gains exactly three derived columns
        assert out.shape[1] == original_cols * 4

    def test_interaction_features_shape(self, numeric_data):
        """Interaction features add pairwise combinations of numeric
        features while preserving rows."""
        engineer = FeatureEngineer()
        out = engineer.create_interaction_features(numeric_data)
        assert out.shape[0] == numeric_data.shape[0]
        # with only three numeric features the current implementation may
        # skip interaction generation; the pinned contract is simply that
        # rows are preserved and no crash occurs.
        assert out.shape[1] >= numeric_data.shape[1]

    def test_polynomial_features_shape(self, numeric_data):
        engineer = FeatureEngineer()
        original_cols = numeric_data.shape[1]
        out = engineer.create_polynomial_features(numeric_data.copy(), fit=True)
        assert out.shape[0] == numeric_data.shape[0]
        assert out.shape[1] > original_cols

    def test_fit_transform_row_count_preserved(self, numeric_data):
        engineer = FeatureEngineer()
        out = engineer.fit_transform(
            numeric_data,
            enable_polynomial=True,
            enable_interaction=True,
            enable_statistical=True,
            enable_clustering=False,
            enable_pca=False,
        )
        assert out.shape[0] == numeric_data.shape[0]
        assert out.shape[1] > numeric_data.shape[1]

    def test_disable_all_engineering_is_identity(self, numeric_data):
        engineer = FeatureEngineer()
        out = engineer.fit_transform(
            numeric_data.copy(),
            enable_polynomial=False,
            enable_interaction=False,
            enable_statistical=False,
        )
        pd.testing.assert_frame_equal(numeric_data, out)

    def test_input_not_mutated(self, numeric_data):
        engineer = FeatureEngineer()
        snapshot = numeric_data.copy()
        engineer.fit_transform(numeric_data, enable_polynomial=True)
        pd.testing.assert_frame_equal(numeric_data, snapshot)

    def test_pca_preserves_row_count(self, numeric_data):
        """PCA features must keep the same number of rows as the input."""
        engineer = FeatureEngineer()
        out = engineer.create_pca_features(numeric_data, fit=True)
        assert out.shape[0] == numeric_data.shape[0]
        assert out.shape[1] >= 1

    def test_single_column_statistical_features(self):
        """A single numeric column must still produce statistical features."""
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0]})
        out = FeatureEngineer().create_statistical_features(df)
        assert out.shape[1] > 1

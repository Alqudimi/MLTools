"""Contract tests for Classifier and ClusteringSystem."""

import pandas as pd
import numpy as np
import pytest
from sklearn.datasets import make_classification, make_blobs

from mltools import Classifier, ClusteringSystem, Config


@pytest.fixture
def classification_data():
    X, y = make_classification(
        n_samples=120,
        n_features=8,
        n_informative=6,
        n_redundant=2,
        n_classes=2,
        random_state=42,
    )
    return pd.DataFrame(X), pd.Series(y)


@pytest.fixture
def fast_config():
    config = Config()
    config.random_state = 42
    config.n_jobs = 1
    config.modeling["cv"] = 2
    return config


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------

class TestClassifier:
    def test_predict_before_fit_raises(self):
        classifier = Classifier()
        with pytest.raises(ValueError, match="Call fit"):
            classifier.predict(pd.DataFrame({"a": [1.0]}))

    def test_predict_proba_before_fit_raises(self):
        classifier = Classifier()
        with pytest.raises(ValueError, match="Call fit"):
            classifier.predict_proba(pd.DataFrame({"a": [1.0]}))

    def test_fit_and_predict_shape(self, classification_data, fast_config):
        X, y = classification_data
        classifier = Classifier(config=fast_config)
        classifier.fit(
            X, y,
            models=["LogisticRegression", "DecisionTree"],
            tune_hyperparameters=False,
        )
        preds = classifier.predict(X)
        assert len(preds) == len(y)
        assert set(preds).issubset(set(y.unique()))

    def test_fit_records_results_for_each_model(self, classification_data, fast_config):
        X, y = classification_data
        classifier = Classifier(config=fast_config)
        classifier.fit(X, y, models=["LogisticRegression"], tune_hyperparameters=False)
        results = classifier.get_results()
        assert "LogisticRegression" in results
        assert "cv_score_mean" in results["LogisticRegression"]
        assert 0.0 <= results["LogisticRegression"]["cv_score_mean"] <= 1.0

    def test_best_model_selected_after_fit(self, classification_data, fast_config):
        X, y = classification_data
        classifier = Classifier(config=fast_config)
        classifier.fit(X, y, models=["LogisticRegression"], tune_hyperparameters=False)
        name, model = classifier.get_best_model()
        assert name == "LogisticRegression"
        assert model is not None

    def test_unknown_model_names_are_skipped(self, classification_data, fast_config):
        X, y = classification_data
        classifier = Classifier(config=fast_config)
        classifier.fit(
            X,
            y,
            models=["NotAModel", "LogisticRegression"],
            tune_hyperparameters=False,
        )
        results = classifier.get_results()
        assert "NotAModel" not in results
        assert "LogisticRegression" in results

    def test_predict_proba_shape(self, classification_data, fast_config):
        X, y = classification_data
        classifier = Classifier(config=fast_config)
        classifier.fit(X, y, models=["LogisticRegression"], tune_hyperparameters=False)
        proba = classifier.predict_proba(X)
        assert proba.shape[0] == len(y)
        assert proba.shape[1] == 2
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-10)


# ---------------------------------------------------------------------------
# ClusteringSystem
# ---------------------------------------------------------------------------

class TestClusteringSystem:
    def test_fit_and_predict_shape(self, fast_config):
        X, _ = make_blobs(n_samples=100, centers=3, random_state=42)
        system = ClusteringSystem(config=fast_config)
        system.fit(X, algorithms=["KMeans"], n_clusters_range=range(2, 4))
        labels = system.predict(pd.DataFrame(X))
        assert len(labels) == 100

    def test_results_record_best_model(self, fast_config):
        X, _ = make_blobs(n_samples=100, centers=3, random_state=42)
        system = ClusteringSystem(config=fast_config)
        system.fit(X, algorithms=["KMeans"], n_clusters_range=range(2, 4))
        results = system.get_results()
        assert isinstance(results, dict)
        assert any("KMeans" in k for k in results), (
            "at least one KMeans model must be recorded"
        )
        name, model = system.get_best_model()
        assert name is not None
        assert model is not None
        # recorded model names carry the tested cluster count
        assert "k3" in name

    def test_predict_before_fit_raises(self, fast_config):
        system = ClusteringSystem(config=fast_config)
        with pytest.raises(Exception):
            system.predict(pd.DataFrame(np.random.randn(10, 2)))

    def test_small_dataset_cluster_range_guard(self):
        """For datasets too small to produce a valid cluster range the
        system must not crash with an opaque error downstream."""
        system = ClusteringSystem(config=fast_config)
        X, _ = make_blobs(n_samples=15, centers=2, random_state=42)
        # The default n_clusters_range derivation (range(2, len(X)//10))
        # produces an empty range for small datasets; the system must
        # fail loudly with a clear ValueError instead of silently
        # producing an unfitted object.
        with pytest.raises(ValueError):
            system.fit(X, algorithms=["KMeans"])

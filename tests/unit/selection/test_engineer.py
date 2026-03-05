import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.pipeline import Pipeline

from ds_feature_engineering.selection.config import SelectionConfig
from ds_feature_engineering.selection.engineer import FeatureSelector


@pytest.fixture()
def df_correlated() -> tuple[pd.DataFrame, pd.Series]:
    """DataFrame with highly correlated features."""
    rng = np.random.default_rng(42)
    n = 200
    a = rng.normal(0, 1, n)
    return (
        pd.DataFrame({
            "a": a,
            "b": a + rng.normal(0, 0.001, n),  # near-perfect correlation with a
            "c": rng.normal(0, 1, n),           # independent
        }),
        pd.Series(a * 2 + rng.normal(0, 0.1, n)),
    )


@pytest.fixture()
def df_with_noise() -> tuple[pd.DataFrame, pd.Series]:
    """DataFrame with signal and noise features."""
    rng = np.random.default_rng(42)
    n = 300
    signal = rng.normal(0, 1, n)
    return (
        pd.DataFrame({
            "signal_1": signal,
            "signal_2": signal * 0.5 + rng.normal(0, 0.3, n),
            "noise_1": rng.normal(0, 1, n),
            "noise_2": rng.normal(0, 1, n),
        }),
        pd.Series(signal * 3 + rng.normal(0, 0.1, n)),
    )


@pytest.fixture()
def df_leaky() -> tuple[pd.DataFrame, pd.Series]:
    """DataFrame with a leaky feature."""
    rng = np.random.default_rng(42)
    n = 100
    target = rng.normal(0, 1, n)
    return (
        pd.DataFrame({
            "normal": rng.normal(0, 1, n),
            "leaky": target + rng.normal(0, 0.001, n),
        }),
        pd.Series(target),
    )


class TestCorrelationFilter:
    """Tests for high correlation removal."""

    def test_correlated_feature_removed(
        self, df_correlated: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = df_correlated
        sel = FeatureSelector(SelectionConfig(
            correlation_threshold=0.95, task_type="regression",
            leakage_threshold=None,
        ))
        result = sel.fit_transform(X, y)
        # a and b are near-perfect correlated; one should be dropped
        assert len(result.columns) < len(X.columns)
        assert "c" in result.columns

    def test_independent_features_kept(
        self, df_correlated: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = df_correlated
        sel = FeatureSelector(SelectionConfig(
            correlation_threshold=0.95, task_type="regression",
            leakage_threshold=None,
        ))
        sel.fit(X, y)
        assert "c" in sel.features_to_keep_

    def test_correlation_disabled(
        self, df_correlated: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = df_correlated
        sel = FeatureSelector(SelectionConfig(
            correlation_threshold=None, task_type="regression",
            leakage_threshold=None,
        ))
        result = sel.fit_transform(X, y)
        assert len(result.columns) == len(X.columns)

    def test_correlated_set_exposed(
        self, df_correlated: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = df_correlated
        sel = FeatureSelector(SelectionConfig(
            correlation_threshold=0.95, task_type="regression",
            leakage_threshold=None,
        ))
        sel.fit(X, y)
        assert len(sel.correlated_features_) > 0


class TestImportanceSelection:
    """Tests for feature importance based selection."""

    def test_low_importance_removed(
        self, df_with_noise: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = df_with_noise
        sel = FeatureSelector(SelectionConfig(
            correlation_threshold=None,
            importance_estimator=RandomForestRegressor(
                n_estimators=50, random_state=42,
            ),
            importance_threshold=0.05,
            task_type="regression",
            leakage_threshold=None,
        ))
        result = sel.fit_transform(X, y)
        assert "signal_1" in result.columns
        # At least one noise feature should be dropped
        assert len(result.columns) < len(X.columns)

    def test_importance_disabled(
        self, df_with_noise: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = df_with_noise
        sel = FeatureSelector(SelectionConfig(
            correlation_threshold=None,
            importance_estimator=None,
            task_type="regression",
            leakage_threshold=None,
        ))
        result = sel.fit_transform(X, y)
        assert len(result.columns) == len(X.columns)


class TestNullImportance:
    """Tests for null importance (target permutation)."""

    def test_noise_features_detected(
        self, df_with_noise: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = df_with_noise
        sel = FeatureSelector(SelectionConfig(
            correlation_threshold=None,
            importance_estimator=RandomForestRegressor(
                n_estimators=30, max_depth=5, random_state=42,
            ),
            null_importance=True,
            null_importance_rounds=10,
            null_importance_percentile=75.0,
            task_type="regression",
            leakage_threshold=None,
        ))
        sel.fit(X, y)
        # Signal features should survive
        assert "signal_1" in sel.features_to_keep_

    def test_null_importance_disabled(
        self, df_with_noise: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = df_with_noise
        sel = FeatureSelector(SelectionConfig(
            correlation_threshold=None,
            null_importance=False,
            task_type="regression",
            leakage_threshold=None,
        ))
        sel.fit(X, y)
        assert len(sel.null_importance_features_) == 0


class TestMutualInformation:
    """Tests for mutual information based selection."""

    def test_low_mi_features_removed(
        self, df_with_noise: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = df_with_noise
        sel = FeatureSelector(SelectionConfig(
            correlation_threshold=None,
            mutual_information=True,
            mi_threshold=0.1,
            task_type="regression",
            leakage_threshold=None,
        ))
        sel.fit(X, y)
        # Signal features should have high MI and survive
        assert "signal_1" in sel.features_to_keep_

    def test_mi_scores_exposed(
        self, df_with_noise: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = df_with_noise
        sel = FeatureSelector(SelectionConfig(
            correlation_threshold=None,
            mutual_information=True,
            mi_threshold=0.01,
            task_type="regression",
            leakage_threshold=None,
        ))
        sel.fit(X, y)
        assert hasattr(sel, "mi_scores_")
        assert "signal_1" in sel.mi_scores_
        # Signal features should have higher MI than noise
        assert sel.mi_scores_["signal_1"] > sel.mi_scores_["noise_1"]

    def test_mi_classification(self) -> None:
        rng = np.random.default_rng(42)
        n = 200
        signal = rng.normal(0, 1, n)
        X = pd.DataFrame({
            "signal": signal,
            "noise": rng.normal(0, 1, n),
        })
        y = pd.Series((signal > 0).astype(float))
        sel = FeatureSelector(SelectionConfig(
            correlation_threshold=None,
            mutual_information=True,
            mi_threshold=0.05,
            task_type="binary_classification",
            leakage_threshold=None,
        ))
        sel.fit(X, y)
        assert "signal" in sel.features_to_keep_

    def test_mi_disabled(
        self, df_with_noise: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = df_with_noise
        sel = FeatureSelector(SelectionConfig(
            correlation_threshold=None,
            mutual_information=False,
            task_type="regression",
            leakage_threshold=None,
        ))
        sel.fit(X, y)
        assert len(sel.low_mi_features_) == 0


class TestAdversarialValidation:
    """Tests for train/test drift detection."""

    def test_drifted_feature_detected(self) -> None:
        rng = np.random.default_rng(42)
        n = 200
        X_train = pd.DataFrame({
            "stable": rng.normal(0, 1, n),
            "drifted": rng.normal(0, 1, n),
        })
        X_test = pd.DataFrame({
            "stable": rng.normal(0, 1, n),
            "drifted": rng.normal(10, 1, n),  # big shift
        })
        y = pd.Series(rng.normal(0, 1, n))

        sel = FeatureSelector(SelectionConfig(
            correlation_threshold=None,
            adversarial_validation=True,
            drift_threshold=0.1,
            task_type="regression",
            leakage_threshold=None,
        ))
        sel.fit(X_train, y, X_test=X_test)
        assert "drifted" in sel.drifted_features_

    def test_no_drift_keeps_all(self) -> None:
        rng = np.random.default_rng(42)
        n = 200
        X_train = pd.DataFrame({
            "a": rng.normal(0, 1, n),
            "b": rng.normal(0, 1, n),
        })
        X_test = pd.DataFrame({
            "a": rng.normal(0, 1, n),
            "b": rng.normal(0, 1, n),
        })
        y = pd.Series(rng.normal(0, 1, n))

        sel = FeatureSelector(SelectionConfig(
            correlation_threshold=None,
            adversarial_validation=True,
            drift_threshold=0.6,  # high threshold; no-drift features ~0.5 each
            task_type="regression",
            leakage_threshold=None,
        ))
        sel.fit(X_train, y, X_test=X_test)
        # With no drift, both features should be kept
        assert len(sel.drifted_features_) == 0

    def test_adversarial_disabled(self) -> None:
        X = pd.DataFrame({"a": [1.0, 2.0]})
        y = pd.Series([1.0, 2.0])
        sel = FeatureSelector(SelectionConfig(
            correlation_threshold=None,
            adversarial_validation=False,
            task_type="regression",
            leakage_threshold=None,
        ))
        sel.fit(X, y)
        assert len(sel.drifted_features_) == 0


class TestLeakageDetection:
    """Tests for target leakage detection."""

    def test_leaky_feature_removed(
        self, df_leaky: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = df_leaky
        sel = FeatureSelector(SelectionConfig(
            correlation_threshold=None,
            leakage_threshold=0.99,
            task_type="regression",
        ))
        result = sel.fit_transform(X, y)
        assert "leaky" not in result.columns
        assert "normal" in result.columns

    def test_leaky_set_exposed(
        self, df_leaky: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = df_leaky
        sel = FeatureSelector(SelectionConfig(
            correlation_threshold=None,
            leakage_threshold=0.99,
            task_type="regression",
        ))
        sel.fit(X, y)
        assert "leaky" in sel.leaky_features_

    def test_leakage_disabled(
        self, df_leaky: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = df_leaky
        sel = FeatureSelector(SelectionConfig(
            correlation_threshold=None,
            leakage_threshold=None,
            task_type="regression",
        ))
        result = sel.fit_transform(X, y)
        assert "leaky" in result.columns


class TestTransformOnNewData:
    """Tests for transform on unseen test data."""

    def test_same_features_selected(
        self, df_correlated: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = df_correlated
        sel = FeatureSelector(SelectionConfig(
            correlation_threshold=0.95, task_type="regression",
            leakage_threshold=None,
        ))
        sel.fit(X, y)
        test = pd.DataFrame({"a": [1.0], "b": [2.0], "c": [3.0]})
        result = sel.transform(test)
        assert list(result.columns) == sel.features_to_keep_

    def test_transform_without_fit_raises(self) -> None:
        sel = FeatureSelector(SelectionConfig(task_type="regression"))
        with pytest.raises(Exception):
            sel.transform(pd.DataFrame({"a": [1.0]}))


class TestSklearnCompatibility:
    """Tests for scikit-learn API compatibility."""

    def test_clone(self) -> None:
        sel = FeatureSelector(SelectionConfig(
            correlation_threshold=0.8, task_type="regression",
        ))
        cloned = clone(sel)
        assert cloned.config.correlation_threshold == 0.8

    def test_invalid_input_type(self) -> None:
        sel = FeatureSelector(SelectionConfig(task_type="regression"))
        with pytest.raises(TypeError, match="Expected pandas DataFrame"):
            sel.fit([[1, 2]])


class TestEdgeCases:
    """Edge case tests."""

    def test_no_numeric_columns(self) -> None:
        df = pd.DataFrame({"cat": ["a", "b", "c"]})
        y = pd.Series([1, 2, 3])
        sel = FeatureSelector(SelectionConfig(
            task_type="regression", leakage_threshold=None,
        ))
        result = sel.fit_transform(df, y)
        assert list(result.columns) == ["cat"]

    def test_all_methods_together(self) -> None:
        rng = np.random.default_rng(42)
        n = 300
        signal = rng.normal(0, 1, n)
        X = pd.DataFrame({
            "signal_1": signal,
            "signal_2": signal * 0.5 + rng.normal(0, 0.5, n),
            "noise_1": rng.normal(0, 1, n),
            "noise_2": rng.normal(0, 1, n),
        })
        # Add enough noise so signal_1 doesn't trigger leakage
        y = pd.Series(signal * 2 + rng.normal(0, 1, n))

        sel = FeatureSelector(SelectionConfig(
            correlation_threshold=0.99,
            importance_estimator=RandomForestRegressor(
                n_estimators=30, random_state=42,
            ),
            importance_threshold=0.001,
            null_importance=True,
            null_importance_rounds=5,
            null_importance_percentile=99.0,
            mutual_information=True,
            mi_threshold=0.001,
            leakage_threshold=0.99,
            task_type="regression",
        ))
        result = sel.fit_transform(X, y)
        # Signal features should survive lenient thresholds
        assert "signal_1" in result.columns

    def test_features_dropped_exposed(
        self, df_correlated: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = df_correlated
        sel = FeatureSelector(SelectionConfig(
            correlation_threshold=0.95, task_type="regression",
            leakage_threshold=None,
        ))
        sel.fit(X, y)
        assert isinstance(sel.features_dropped_, set)
        assert len(sel.features_dropped_) > 0

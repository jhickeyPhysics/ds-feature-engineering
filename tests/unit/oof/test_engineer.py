import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import Pipeline

from ds_feature_engineering.oof.config import OOFConfig
from ds_feature_engineering.oof.engineer import OOFEngineer


@pytest.fixture()
def regression_data() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(42)
    n = 100
    X = pd.DataFrame({"a": rng.normal(0, 1, n), "b": rng.normal(0, 1, n)})
    y = pd.Series(X["a"] * 2 + X["b"] + rng.normal(0, 0.1, n))
    return X, y


@pytest.fixture()
def classification_data() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(42)
    n = 100
    X = pd.DataFrame({"a": rng.normal(0, 1, n), "b": rng.normal(0, 1, n)})
    y = pd.Series((X["a"] + X["b"] > 0).astype(float))
    return X, y


class TestOOFRegression:
    """Tests for OOF features in regression tasks."""

    def test_oof_column_created(
        self, regression_data: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = regression_data
        eng = OOFEngineer(OOFConfig(
            estimators={"ridge": Ridge()}, task_type="regression",
        ))
        result = eng.fit_transform(X, y)
        assert "oof_ridge" in result.columns

    def test_multiple_estimators(
        self, regression_data: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = regression_data
        eng = OOFEngineer(OOFConfig(
            estimators={"ridge": Ridge(), "lr": LinearRegression()},
            task_type="regression",
        ))
        result = eng.fit_transform(X, y)
        assert "oof_ridge" in result.columns
        assert "oof_lr" in result.columns

    def test_oof_no_nan(
        self, regression_data: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = regression_data
        eng = OOFEngineer(OOFConfig(
            estimators={"ridge": Ridge()}, task_type="regression",
        ))
        result = eng.fit_transform(X, y)
        assert not result["oof_ridge"].isnull().any()

    def test_oof_correlates_with_target(
        self, regression_data: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = regression_data
        eng = OOFEngineer(OOFConfig(
            estimators={"ridge": Ridge()}, task_type="regression",
        ))
        result = eng.fit_transform(X, y)
        corr = np.corrcoef(result["oof_ridge"].values, y.values)[0, 1]
        assert corr > 0.9

    def test_originals_preserved(
        self, regression_data: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = regression_data
        eng = OOFEngineer(OOFConfig(
            estimators={"ridge": Ridge()}, task_type="regression",
        ))
        result = eng.fit_transform(X, y)
        for col in X.columns:
            pd.testing.assert_series_equal(result[col], X[col])


class TestOOFClassification:
    """Tests for OOF features in binary classification tasks."""

    def test_oof_column_created(
        self, classification_data: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = classification_data
        eng = OOFEngineer(OOFConfig(
            estimators={"lr": LogisticRegression()},
            task_type="binary_classification",
        ))
        result = eng.fit_transform(X, y)
        assert "oof_lr" in result.columns

    def test_oof_probabilities_range(
        self, classification_data: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = classification_data
        eng = OOFEngineer(OOFConfig(
            estimators={"lr": LogisticRegression()},
            task_type="binary_classification",
        ))
        result = eng.fit_transform(X, y)
        assert result["oof_lr"].min() >= 0.0
        assert result["oof_lr"].max() <= 1.0


class TestTransformOnNewData:
    """Tests for transform on unseen test data."""

    def test_test_uses_averaged_predictions(
        self, regression_data: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = regression_data
        eng = OOFEngineer(OOFConfig(
            estimators={"ridge": Ridge()}, task_type="regression",
        ))
        eng.fit(X, y)

        test = pd.DataFrame({"a": [0.5, -0.5], "b": [0.1, -0.1]})
        result = eng.transform(test)
        assert "oof_ridge" in result.columns
        assert not result["oof_ridge"].isnull().any()

    def test_test_predictions_reasonable(
        self, regression_data: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = regression_data
        eng = OOFEngineer(OOFConfig(
            estimators={"ridge": Ridge()}, task_type="regression",
        ))
        eng.fit(X, y)

        # Predict for a known-ish input: a=1, b=0 -> ~2
        test = pd.DataFrame({"a": [1.0], "b": [0.0]})
        result = eng.transform(test)
        assert result["oof_ridge"].iloc[0] == pytest.approx(2.0, abs=0.5)

    def test_transform_without_fit_raises(self) -> None:
        eng = OOFEngineer(OOFConfig(
            estimators={"r": Ridge()}, task_type="regression",
        ))
        with pytest.raises(Exception):
            eng.transform(pd.DataFrame({"a": [1.0]}))


class TestYRequired:
    """Tests that y is always required."""

    def test_fit_without_y_raises(
        self, regression_data: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, _y = regression_data
        eng = OOFEngineer(OOFConfig(
            estimators={"r": Ridge()}, task_type="regression",
        ))
        with pytest.raises(ValueError, match="y is required"):
            eng.fit(X)


class TestSklearnCompatibility:
    """Tests for scikit-learn API compatibility."""

    def test_clone(self) -> None:
        eng = OOFEngineer(OOFConfig(
            estimators={"r": Ridge()}, task_type="regression", n_folds=3,
        ))
        cloned = clone(eng)
        assert cloned.config.n_folds == 3

    def test_pipeline_integration(
        self, regression_data: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = regression_data
        pipe = Pipeline([
            ("oof", OOFEngineer(OOFConfig(
                estimators={"ridge": Ridge()}, task_type="regression",
            ))),
        ])
        result = pipe.fit_transform(X, y)
        assert isinstance(result, pd.DataFrame)
        assert "oof_ridge" in result.columns

    def test_invalid_input_type(self) -> None:
        eng = OOFEngineer(OOFConfig(
            estimators={"r": Ridge()}, task_type="regression",
        ))
        with pytest.raises(TypeError, match="Expected pandas DataFrame"):
            eng.fit([[1, 2]], pd.Series([1]))

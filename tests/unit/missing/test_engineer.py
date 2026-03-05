import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from ds_feature_engineering.missing.config import MissingConfig
from ds_feature_engineering.missing.engineer import MissingValueEngineer


class TestMissingIndicators:
    """Tests for binary missing indicator features."""

    def test_indicator_columns_created(self, df_with_missing: pd.DataFrame) -> None:
        eng = MissingValueEngineer(MissingConfig(
            add_indicators=True,
            add_row_missing_count=False,
            imputation_strategy=None,
        ))
        result = eng.fit_transform(df_with_missing)

        assert "num_a_missing" in result.columns
        assert "num_b_missing" in result.columns
        assert "cat_a_missing" in result.columns

    def test_indicator_values_correct(self) -> None:
        df = pd.DataFrame({"x": [1.0, np.nan, 3.0, np.nan]})
        eng = MissingValueEngineer(MissingConfig(
            add_indicators=True,
            add_row_missing_count=False,
            imputation_strategy=None,
        ))
        result = eng.fit_transform(df)
        expected = pd.Series([0, 1, 0, 1], dtype=np.int8, name="x_missing")
        pd.testing.assert_series_equal(result["x_missing"], expected)

    def test_threshold_filters_low_missingness(self) -> None:
        df = pd.DataFrame({
            "high_miss": [np.nan] * 20 + [1.0] * 80,
            "low_miss": [np.nan] + [1.0] * 99,
        })
        eng = MissingValueEngineer(MissingConfig(
            add_indicators=True,
            add_row_missing_count=False,
            imputation_strategy=None,
            indicator_threshold=0.05,
        ))
        result = eng.fit_transform(df)

        assert "high_miss_missing" in result.columns
        assert "low_miss_missing" not in result.columns

    def test_no_indicators_when_disabled(self, df_with_missing: pd.DataFrame) -> None:
        eng = MissingValueEngineer(MissingConfig(
            add_indicators=False,
            add_row_missing_count=False,
            imputation_strategy=None,
        ))
        result = eng.fit_transform(df_with_missing)
        missing_cols = [c for c in result.columns if c.endswith("_missing")]
        assert missing_cols == []


class TestRowMissingCount:
    """Tests for row-level missing count feature."""

    def test_count_column_created(self, df_with_missing: pd.DataFrame) -> None:
        eng = MissingValueEngineer(MissingConfig(
            add_indicators=False,
            add_row_missing_count=True,
            imputation_strategy=None,
        ))
        result = eng.fit_transform(df_with_missing)
        assert "missing_count" in result.columns

    def test_count_values_correct(self) -> None:
        df = pd.DataFrame({
            "a": [1.0, np.nan, np.nan],
            "b": [np.nan, np.nan, 3.0],
        })
        eng = MissingValueEngineer(MissingConfig(
            add_indicators=False,
            add_row_missing_count=True,
            imputation_strategy=None,
        ))
        result = eng.fit_transform(df)
        # Row 0: b missing (1), Row 1: a+b missing (2), Row 2: a missing (1)
        expected = pd.Series([1, 2, 1], dtype=np.int16, name="missing_count")
        pd.testing.assert_series_equal(result["missing_count"], expected)

    def test_no_count_when_no_missing(self, df_no_missing: pd.DataFrame) -> None:
        eng = MissingValueEngineer(MissingConfig(
            add_indicators=False,
            add_row_missing_count=True,
            imputation_strategy=None,
        ))
        result = eng.fit_transform(df_no_missing)
        assert "missing_count" not in result.columns

    def test_no_count_when_disabled(self, df_with_missing: pd.DataFrame) -> None:
        eng = MissingValueEngineer(MissingConfig(
            add_indicators=False,
            add_row_missing_count=False,
            imputation_strategy=None,
        ))
        result = eng.fit_transform(df_with_missing)
        assert "missing_count" not in result.columns


class TestPatternFeatures:
    """Tests for correlated missingness pattern features."""

    def test_pattern_detected(self) -> None:
        df = pd.DataFrame({
            "a": [1.0, np.nan, 3.0, np.nan],
            "b": [2.0, np.nan, 4.0, np.nan],
            "c": [np.nan, 1.0, 2.0, 3.0],
        })
        eng = MissingValueEngineer(MissingConfig(
            add_indicators=False,
            add_row_missing_count=False,
            add_pattern_features=True,
            imputation_strategy=None,
        ))
        result = eng.fit_transform(df)
        pattern_cols = [c for c in result.columns if c.startswith("missing_pattern_")]
        assert len(pattern_cols) >= 1

    def test_pattern_values_correct(self) -> None:
        df = pd.DataFrame({
            "a": [1.0, np.nan, 3.0, np.nan],
            "b": [2.0, np.nan, 4.0, np.nan],
        })
        eng = MissingValueEngineer(MissingConfig(
            add_indicators=False,
            add_row_missing_count=False,
            add_pattern_features=True,
            imputation_strategy=None,
        ))
        result = eng.fit_transform(df)
        pattern_col = [c for c in result.columns if c.startswith("missing_pattern_")][0]
        expected = pd.Series([0, 1, 0, 1], dtype=np.int8, name=pattern_col)
        pd.testing.assert_series_equal(result[pattern_col], expected)

    def test_no_patterns_when_disabled(self, df_with_missing: pd.DataFrame) -> None:
        eng = MissingValueEngineer(MissingConfig(
            add_pattern_features=False,
            add_indicators=False,
            add_row_missing_count=False,
            imputation_strategy=None,
        ))
        result = eng.fit_transform(df_with_missing)
        pattern_cols = [c for c in result.columns if c.startswith("missing_pattern_")]
        assert pattern_cols == []

    def test_single_column_not_pattern(self) -> None:
        df = pd.DataFrame({
            "a": [1.0, np.nan, 3.0],
            "b": [1.0, 2.0, 3.0],
        })
        eng = MissingValueEngineer(MissingConfig(
            add_indicators=False,
            add_row_missing_count=False,
            add_pattern_features=True,
            imputation_strategy=None,
        ))
        result = eng.fit_transform(df)
        pattern_cols = [c for c in result.columns if c.startswith("missing_pattern_")]
        assert pattern_cols == []


class TestImputation:
    """Tests for missing value imputation strategies."""

    def test_median_imputation(self) -> None:
        df = pd.DataFrame({"x": [1.0, 2.0, np.nan, 4.0]})
        eng = MissingValueEngineer(MissingConfig(
            add_indicators=False,
            add_row_missing_count=False,
            imputation_strategy="median",
        ))
        result = eng.fit_transform(df)
        assert not result["x"].isnull().any()
        assert result["x"].iloc[2] == 2.0  # median of [1, 2, 4]

    def test_mean_imputation(self) -> None:
        df = pd.DataFrame({"x": [1.0, 2.0, np.nan, 3.0]})
        eng = MissingValueEngineer(MissingConfig(
            add_indicators=False,
            add_row_missing_count=False,
            imputation_strategy="mean",
        ))
        result = eng.fit_transform(df)
        assert not result["x"].isnull().any()
        assert result["x"].iloc[2] == pytest.approx(2.0)

    def test_mode_imputation(self) -> None:
        df = pd.DataFrame({"x": ["a", "b", "b", None]})
        eng = MissingValueEngineer(MissingConfig(
            add_indicators=False,
            add_row_missing_count=False,
            imputation_strategy="mode",
        ))
        result = eng.fit_transform(df)
        assert result["x"].iloc[3] == "b"

    def test_constant_imputation(self) -> None:
        df = pd.DataFrame({"x": [1.0, np.nan, 3.0]})
        eng = MissingValueEngineer(MissingConfig(
            add_indicators=False,
            add_row_missing_count=False,
            imputation_strategy="constant",
            fill_value=-999,
        ))
        result = eng.fit_transform(df)
        assert result["x"].iloc[1] == -999

    def test_no_imputation_when_none(self) -> None:
        df = pd.DataFrame({"x": [1.0, np.nan, 3.0]})
        eng = MissingValueEngineer(MissingConfig(
            add_indicators=False,
            add_row_missing_count=False,
            imputation_strategy=None,
        ))
        result = eng.fit_transform(df)
        assert result["x"].isnull().sum() == 1

    def test_categorical_fallback_to_mode_for_median(self) -> None:
        df = pd.DataFrame({"x": ["a", "a", "b", None]})
        eng = MissingValueEngineer(MissingConfig(
            add_indicators=False,
            add_row_missing_count=False,
            imputation_strategy="median",
        ))
        result = eng.fit_transform(df)
        assert result["x"].iloc[3] == "a"  # mode fallback


class TestTransformOnNewData:
    """Tests verifying correct behaviour on unseen test data."""

    def test_transform_uses_train_statistics(self) -> None:
        train = pd.DataFrame({"x": [1.0, 2.0, np.nan, 4.0]})
        test = pd.DataFrame({"x": [np.nan, 10.0]})

        eng = MissingValueEngineer(MissingConfig(
            add_indicators=True,
            add_row_missing_count=False,
            imputation_strategy="median",
        ))
        eng.fit(train)
        result = eng.transform(test)

        # Should use training median (2.0), not test median (10.0)
        assert result["x"].iloc[0] == 2.0
        assert result["x_missing"].iloc[0] == 1

    def test_transform_without_fit_raises(self) -> None:
        eng = MissingValueEngineer()
        with pytest.raises(Exception):
            eng.transform(pd.DataFrame({"x": [1.0]}))


class TestSklearnCompatibility:
    """Tests for scikit-learn API compatibility."""

    def test_clone(self) -> None:
        eng = MissingValueEngineer(MissingConfig(imputation_strategy="mean"))
        cloned = clone(eng)
        assert cloned.config.imputation_strategy == "mean"

    def test_pipeline_integration(self, df_with_missing: pd.DataFrame) -> None:
        pipe = Pipeline([
            ("missing", MissingValueEngineer()),
        ])
        result = pipe.fit_transform(df_with_missing)
        assert isinstance(result, pd.DataFrame)
        assert not result.isnull().any().any()

    def test_invalid_input_type(self) -> None:
        eng = MissingValueEngineer()
        with pytest.raises(TypeError, match="Expected pandas DataFrame"):
            eng.fit([[1, 2], [3, 4]])


class TestEdgeCases:
    """Edge case tests."""

    def test_no_missing_values(self, df_no_missing: pd.DataFrame) -> None:
        eng = MissingValueEngineer()
        result = eng.fit_transform(df_no_missing)
        # No indicator or count columns should be added
        assert list(result.columns) == ["a", "b"]

    def test_all_missing_column(self) -> None:
        df = pd.DataFrame({"x": [np.nan, np.nan, np.nan], "y": [1.0, 2.0, 3.0]})
        eng = MissingValueEngineer(MissingConfig(
            imputation_strategy="constant",
            fill_value=0,
        ))
        result = eng.fit_transform(df)
        assert (result["x"] == 0).all()
        assert (result["x_missing"] == 1).all()

    def test_empty_dataframe(self) -> None:
        df = pd.DataFrame()
        eng = MissingValueEngineer()
        result = eng.fit_transform(df)
        assert result.empty

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from ds_feature_engineering.transformations.config import (
    BinningConfig,
    PolynomialConfig,
    TransformationConfig,
)
from ds_feature_engineering.transformations.engineer import NumericalTransformer


@pytest.fixture()
def df_numeric() -> pd.DataFrame:
    """DataFrame with numeric columns for transformation tests."""
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "x": rng.exponential(scale=10, size=200),
            "y": rng.normal(50, 10, size=200),
            "z": rng.uniform(1, 100, size=200),
        }
    )


@pytest.fixture()
def df_mixed() -> pd.DataFrame:
    """DataFrame with mixed numeric and categorical columns."""
    return pd.DataFrame(
        {
            "num": [1.0, 2.0, 3.0, 4.0, 5.0],
            "cat": ["a", "b", "c", "d", "e"],
        }
    )


class TestLogTransform:
    """Tests for log1p transformation."""

    def test_log_columns_created(self, df_numeric: pd.DataFrame) -> None:
        t = NumericalTransformer(TransformationConfig(log_transform=True))
        result = t.fit_transform(df_numeric)
        for col in ["x", "y", "z"]:
            assert f"{col}_log" in result.columns

    def test_log_values_correct(self) -> None:
        df = pd.DataFrame({"a": [0.0, 1.0, 9.0]})
        t = NumericalTransformer(TransformationConfig(log_transform=True))
        result = t.fit_transform(df)
        expected = np.log1p([0.0, 1.0, 9.0])
        np.testing.assert_array_almost_equal(result["a_log"].values, expected)

    def test_negative_values_clipped_to_zero(self) -> None:
        df = pd.DataFrame({"a": [-5.0, 0.0, 10.0]})
        t = NumericalTransformer(TransformationConfig(log_transform=True))
        result = t.fit_transform(df)
        # -5 clipped to 0 before log1p -> log1p(0) = 0
        assert result["a_log"].iloc[0] == pytest.approx(0.0)

    def test_log_disabled(self, df_numeric: pd.DataFrame) -> None:
        t = NumericalTransformer(TransformationConfig(log_transform=False))
        result = t.fit_transform(df_numeric)
        log_cols = [c for c in result.columns if c.endswith("_log")]
        assert log_cols == []


class TestPowerTransform:
    """Tests for Yeo-Johnson and Box-Cox transformations."""

    def test_yeo_johnson_columns(self, df_numeric: pd.DataFrame) -> None:
        t = NumericalTransformer(
            TransformationConfig(log_transform=False, power_transform="yeo-johnson")
        )
        result = t.fit_transform(df_numeric)
        for col in ["x", "y", "z"]:
            assert f"{col}_power" in result.columns

    def test_box_cox_positive_data(self) -> None:
        df = pd.DataFrame({"a": np.arange(1.0, 101.0)})
        t = NumericalTransformer(
            TransformationConfig(log_transform=False, power_transform="box-cox")
        )
        result = t.fit_transform(df)
        assert "a_power" in result.columns
        assert not result["a_power"].isnull().any()

    def test_power_disabled(self, df_numeric: pd.DataFrame) -> None:
        t = NumericalTransformer(
            TransformationConfig(log_transform=False, power_transform=None)
        )
        result = t.fit_transform(df_numeric)
        power_cols = [c for c in result.columns if c.endswith("_power")]
        assert power_cols == []


class TestQuantileTransform:
    """Tests for quantile/rank transformation."""

    def test_quantile_columns_created(self, df_numeric: pd.DataFrame) -> None:
        t = NumericalTransformer(
            TransformationConfig(log_transform=False, quantile_transform=True)
        )
        result = t.fit_transform(df_numeric)
        for col in ["x", "y", "z"]:
            assert f"{col}_quantile" in result.columns

    def test_quantile_output_range(self, df_numeric: pd.DataFrame) -> None:
        t = NumericalTransformer(
            TransformationConfig(log_transform=False, quantile_transform=True)
        )
        result = t.fit_transform(df_numeric)
        # Quantile-normal output should be roughly centered around 0
        assert result["x_quantile"].mean() == pytest.approx(0.0, abs=0.2)

    def test_quantile_disabled(self, df_numeric: pd.DataFrame) -> None:
        t = NumericalTransformer(
            TransformationConfig(log_transform=False, quantile_transform=False)
        )
        result = t.fit_transform(df_numeric)
        q_cols = [c for c in result.columns if c.endswith("_quantile")]
        assert q_cols == []


class TestWinsorize:
    """Tests for outlier clipping via winsorization."""

    def test_winsorized_columns_created(self, df_numeric: pd.DataFrame) -> None:
        t = NumericalTransformer(
            TransformationConfig(log_transform=False, winsorize=True)
        )
        result = t.fit_transform(df_numeric)
        for col in ["x", "y", "z"]:
            assert f"{col}_winsorized" in result.columns

    def test_values_clipped(self) -> None:
        df = pd.DataFrame({"a": list(range(100))}, dtype=float)
        t = NumericalTransformer(
            TransformationConfig(
                log_transform=False,
                winsorize=True,
                winsorize_limits=(0.05, 0.95),
            )
        )
        result = t.fit_transform(df)
        lo = df["a"].quantile(0.05)
        hi = df["a"].quantile(0.95)
        assert result["a_winsorized"].min() >= lo
        assert result["a_winsorized"].max() <= hi

    def test_custom_limits(self) -> None:
        df = pd.DataFrame({"a": list(range(1000))}, dtype=float)
        t = NumericalTransformer(
            TransformationConfig(
                log_transform=False,
                winsorize=True,
                winsorize_limits=(0.10, 0.90),
            )
        )
        result = t.fit_transform(df)
        lo = df["a"].quantile(0.10)
        hi = df["a"].quantile(0.90)
        assert result["a_winsorized"].min() >= lo
        assert result["a_winsorized"].max() <= hi

    def test_winsorize_disabled(self, df_numeric: pd.DataFrame) -> None:
        t = NumericalTransformer(
            TransformationConfig(log_transform=False, winsorize=False)
        )
        result = t.fit_transform(df_numeric)
        w_cols = [c for c in result.columns if c.endswith("_winsorized")]
        assert w_cols == []


class TestBinning:
    """Tests for binning / discretization."""

    def test_bin_columns_created(self, df_numeric: pd.DataFrame) -> None:
        t = NumericalTransformer(
            TransformationConfig(
                log_transform=False,
                binning=BinningConfig(n_bins=5, strategy="quantile"),
            )
        )
        result = t.fit_transform(df_numeric)
        for col in ["x", "y", "z"]:
            assert f"{col}_bin" in result.columns

    def test_bin_values_range(self, df_numeric: pd.DataFrame) -> None:
        n_bins = 5
        t = NumericalTransformer(
            TransformationConfig(
                log_transform=False,
                binning=BinningConfig(n_bins=n_bins),
            )
        )
        result = t.fit_transform(df_numeric)
        assert result["x_bin"].min() >= 0
        assert result["x_bin"].max() <= n_bins - 1

    def test_uniform_binning(self) -> None:
        df = pd.DataFrame({"a": list(range(100))}, dtype=float)
        t = NumericalTransformer(
            TransformationConfig(
                log_transform=False,
                binning=BinningConfig(n_bins=4, strategy="uniform"),
            )
        )
        result = t.fit_transform(df)
        assert set(result["a_bin"].unique()).issubset({0, 1, 2, 3})

    def test_binning_disabled(self, df_numeric: pd.DataFrame) -> None:
        t = NumericalTransformer(
            TransformationConfig(log_transform=False, binning=None)
        )
        result = t.fit_transform(df_numeric)
        bin_cols = [c for c in result.columns if c.endswith("_bin")]
        assert bin_cols == []


class TestPolynomial:
    """Tests for polynomial feature generation."""

    def test_polynomial_columns_created(self) -> None:
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
        t = NumericalTransformer(
            TransformationConfig(
                log_transform=False,
                polynomial=PolynomialConfig(degree=2, interaction_only=True),
            )
        )
        result = t.fit_transform(df)
        # interaction_only=True with 2 features -> 1 interaction: a*b
        assert "a b" in result.columns

    def test_polynomial_with_powers(self) -> None:
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
        t = NumericalTransformer(
            TransformationConfig(
                log_transform=False,
                polynomial=PolynomialConfig(degree=2, interaction_only=False),
            )
        )
        result = t.fit_transform(df)
        assert "a^2" in result.columns
        assert "b^2" in result.columns
        assert "a b" in result.columns

    def test_polynomial_values_correct(self) -> None:
        df = pd.DataFrame({"a": [2.0, 3.0], "b": [4.0, 5.0]})
        t = NumericalTransformer(
            TransformationConfig(
                log_transform=False,
                polynomial=PolynomialConfig(degree=2, interaction_only=True),
            )
        )
        result = t.fit_transform(df)
        np.testing.assert_array_almost_equal(
            result["a b"].values, [8.0, 15.0]
        )

    def test_polynomial_disabled(self, df_numeric: pd.DataFrame) -> None:
        t = NumericalTransformer(
            TransformationConfig(log_transform=False, polynomial=None)
        )
        result = t.fit_transform(df_numeric)
        # No extra columns beyond originals
        assert list(result.columns) == list(df_numeric.columns)


class TestColumnSelection:
    """Tests for selecting specific columns to transform."""

    def test_specific_columns(self) -> None:
        df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0], "c": [5.0, 6.0]})
        t = NumericalTransformer(
            TransformationConfig(log_transform=True, columns=["a"])
        )
        result = t.fit_transform(df)
        assert "a_log" in result.columns
        assert "b_log" not in result.columns
        assert "c_log" not in result.columns

    def test_missing_column_raises(self) -> None:
        df = pd.DataFrame({"a": [1.0, 2.0]})
        t = NumericalTransformer(
            TransformationConfig(columns=["a", "nonexistent"])
        )
        with pytest.raises(ValueError, match="Columns not found"):
            t.fit(df)

    def test_non_numeric_column_skipped(self, df_mixed: pd.DataFrame) -> None:
        t = NumericalTransformer(TransformationConfig(log_transform=True))
        result = t.fit_transform(df_mixed)
        assert "num_log" in result.columns
        assert "cat_log" not in result.columns


class TestTransformOnNewData:
    """Tests for correct behaviour on unseen test data."""

    def test_uses_train_statistics(self) -> None:
        train = pd.DataFrame({"a": list(range(100))}, dtype=float)
        test = pd.DataFrame({"a": [50.0, 150.0]})

        t = NumericalTransformer(
            TransformationConfig(
                log_transform=False,
                winsorize=True,
                winsorize_limits=(0.05, 0.95),
            )
        )
        t.fit(train)
        result = t.transform(test)

        hi = train["a"].quantile(0.95)
        assert result["a_winsorized"].iloc[1] <= hi

    def test_transform_without_fit_raises(self) -> None:
        t = NumericalTransformer()
        with pytest.raises(Exception):
            t.transform(pd.DataFrame({"a": [1.0]}))


class TestSklearnCompatibility:
    """Tests for scikit-learn API compatibility."""

    def test_clone(self) -> None:
        t = NumericalTransformer(
            TransformationConfig(power_transform="yeo-johnson")
        )
        cloned = clone(t)
        assert cloned.config.power_transform == "yeo-johnson"

    def test_pipeline_integration(self, df_numeric: pd.DataFrame) -> None:
        pipe = Pipeline([("transform", NumericalTransformer())])
        result = pipe.fit_transform(df_numeric)
        assert isinstance(result, pd.DataFrame)
        assert len(result.columns) > len(df_numeric.columns)

    def test_invalid_input_type(self) -> None:
        t = NumericalTransformer()
        with pytest.raises(TypeError, match="Expected pandas DataFrame"):
            t.fit([[1, 2], [3, 4]])


class TestEdgeCases:
    """Edge case tests."""

    def test_no_numeric_columns(self) -> None:
        df = pd.DataFrame({"cat": ["a", "b", "c"]})
        t = NumericalTransformer()
        result = t.fit_transform(df)
        assert list(result.columns) == ["cat"]

    def test_single_column(self) -> None:
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
        t = NumericalTransformer(TransformationConfig(log_transform=True))
        result = t.fit_transform(df)
        assert "a_log" in result.columns

    def test_originals_preserved(self, df_numeric: pd.DataFrame) -> None:
        t = NumericalTransformer()
        result = t.fit_transform(df_numeric)
        for col in df_numeric.columns:
            pd.testing.assert_series_equal(result[col], df_numeric[col])

    def test_all_transformations_together(self) -> None:
        df = pd.DataFrame(
            {
                "a": np.arange(1.0, 51.0),
                "b": np.arange(51.0, 101.0),
            }
        )
        t = NumericalTransformer(
            TransformationConfig(
                log_transform=True,
                power_transform="yeo-johnson",
                quantile_transform=True,
                winsorize=True,
                winsorize_limits=(0.05, 0.95),
                binning=BinningConfig(n_bins=5),
                polynomial=PolynomialConfig(degree=2, interaction_only=True),
            )
        )
        result = t.fit_transform(df)

        expected_suffixes = ["_log", "_power", "_quantile", "_winsorized", "_bin"]
        for suffix in expected_suffixes:
            cols = [c for c in result.columns if c.endswith(suffix)]
            assert len(cols) >= 2, f"Expected columns with suffix {suffix}"

        # Polynomial interaction
        assert "a b" in result.columns

import math

import pandas as pd
import pytest

from ds_feature_engineering.transformations.config import (
    BinningConfig,
    PolynomialConfig,
    TransformationConfig,
)
from ds_feature_engineering.transformations.spark_engineer import (
    SparkNumericalTransformer,
)

pytestmark = pytest.mark.spark


class TestLogTransform:
    """Tests for log transformation."""

    def test_log_column_created(self, spark):
        sdf = spark.createDataFrame(pd.DataFrame({"x": [1.0, 10.0, 100.0]}))
        eng = SparkNumericalTransformer(
            TransformationConfig(log_transform=True, power_transform=None)
        )
        result = eng.fit_transform(sdf)
        assert "x_log" in result.columns

    def test_log_values_correct(self, spark):
        sdf = spark.createDataFrame(pd.DataFrame({"x": [0.0, 1.0, 9.0]}))
        eng = SparkNumericalTransformer(
            TransformationConfig(log_transform=True, power_transform=None)
        )
        result = eng.fit_transform(sdf).toPandas()
        assert result["x_log"].iloc[0] == pytest.approx(math.log1p(0))
        assert result["x_log"].iloc[1] == pytest.approx(math.log1p(1))
        assert result["x_log"].iloc[2] == pytest.approx(math.log1p(9))

    def test_negative_values_clipped(self, spark):
        sdf = spark.createDataFrame(pd.DataFrame({"x": [-5.0, 1.0]}))
        eng = SparkNumericalTransformer(
            TransformationConfig(log_transform=True, power_transform=None)
        )
        result = eng.fit_transform(sdf).toPandas()
        assert result["x_log"].iloc[0] == pytest.approx(0.0)


class TestPowerTransform:
    """Tests for Yeo-Johnson power transformation."""

    def test_power_column_created(self, spark):
        sdf = spark.createDataFrame(pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0] * 20}))
        eng = SparkNumericalTransformer(
            TransformationConfig(log_transform=False, power_transform="yeo-johnson")
        )
        result = eng.fit_transform(sdf)
        assert "x_power" in result.columns

    def test_power_values_not_nan(self, spark):
        sdf = spark.createDataFrame(pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0] * 20}))
        eng = SparkNumericalTransformer(
            TransformationConfig(log_transform=False, power_transform="yeo-johnson")
        )
        result = eng.fit_transform(sdf).toPandas()
        assert not result["x_power"].isnull().any()


class TestWinsorize:
    """Tests for winsorization."""

    def test_winsorized_column_created(self, spark):
        sdf = spark.createDataFrame(pd.DataFrame({"x": list(range(100))}, dtype=float))
        eng = SparkNumericalTransformer(
            TransformationConfig(
                log_transform=False, power_transform=None, winsorize=True
            )
        )
        result = eng.fit_transform(sdf)
        assert "x_winsorized" in result.columns

    def test_winsorized_values_clipped(self, spark):
        sdf = spark.createDataFrame(pd.DataFrame({"x": list(range(100))}, dtype=float))
        eng = SparkNumericalTransformer(
            TransformationConfig(
                log_transform=False,
                power_transform=None,
                winsorize=True,
                winsorize_limits=(0.1, 0.9),
            )
        )
        result = eng.fit_transform(sdf).toPandas()
        lo = eng.winsorize_bounds_["x"][0]
        hi = eng.winsorize_bounds_["x"][1]
        assert result["x_winsorized"].min() >= lo - 0.01
        assert result["x_winsorized"].max() <= hi + 0.01


class TestBinning:
    """Tests for binning transformation."""

    def test_bin_column_created(self, spark):
        sdf = spark.createDataFrame(pd.DataFrame({"x": list(range(100))}, dtype=float))
        eng = SparkNumericalTransformer(
            TransformationConfig(
                log_transform=False,
                power_transform=None,
                binning=BinningConfig(n_bins=5),
            )
        )
        result = eng.fit_transform(sdf)
        assert "x_bin" in result.columns

    def test_bin_values_range(self, spark):
        sdf = spark.createDataFrame(pd.DataFrame({"x": list(range(100))}, dtype=float))
        eng = SparkNumericalTransformer(
            TransformationConfig(
                log_transform=False,
                power_transform=None,
                binning=BinningConfig(n_bins=5),
            )
        )
        result = eng.fit_transform(sdf).toPandas()
        assert result["x_bin"].min() >= 0
        assert result["x_bin"].max() <= 5


class TestPolynomial:
    """Tests for polynomial feature generation."""

    def test_polynomial_columns_created(self, spark):
        sdf = spark.createDataFrame(pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]}))
        eng = SparkNumericalTransformer(
            TransformationConfig(
                log_transform=False,
                power_transform=None,
                polynomial=PolynomialConfig(degree=2, interaction_only=True),
            )
        )
        result = eng.fit_transform(sdf)
        assert "a b" in result.columns

    def test_polynomial_values_correct(self, spark):
        sdf = spark.createDataFrame(pd.DataFrame({"a": [2.0, 3.0], "b": [4.0, 5.0]}))
        eng = SparkNumericalTransformer(
            TransformationConfig(
                log_transform=False,
                power_transform=None,
                polynomial=PolynomialConfig(degree=2, interaction_only=True),
            )
        )
        result = eng.fit_transform(sdf).toPandas()
        assert result["a b"].tolist() == [8.0, 15.0]

    def test_polynomial_with_squares(self, spark):
        sdf = spark.createDataFrame(pd.DataFrame({"a": [2.0, 3.0], "b": [4.0, 5.0]}))
        eng = SparkNumericalTransformer(
            TransformationConfig(
                log_transform=False,
                power_transform=None,
                polynomial=PolynomialConfig(degree=2, interaction_only=False),
            )
        )
        result = eng.fit_transform(sdf)
        assert "a a" in result.columns
        assert "a b" in result.columns
        assert "b b" in result.columns


class TestFittedGuard:
    """Tests for fitted state validation."""

    def test_transform_without_fit_raises(self):
        eng = SparkNumericalTransformer()
        with pytest.raises(RuntimeError, match="not fitted"):
            eng.transform(None)


class TestInputValidation:
    """Tests for input type validation."""

    def test_rejects_pandas_dataframe(self):
        eng = SparkNumericalTransformer()
        with pytest.raises(TypeError, match="Expected pyspark.sql.DataFrame"):
            eng.fit(pd.DataFrame({"x": [1.0]}))

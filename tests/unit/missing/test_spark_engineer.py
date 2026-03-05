import numpy as np
import pandas as pd
import pytest

from ds_feature_engineering.missing.config import MissingConfig
from ds_feature_engineering.missing.spark_engineer import SparkMissingValueEngineer

pytestmark = pytest.mark.spark


class TestMissingIndicators:
    """Tests for binary missing indicator features."""

    def test_indicator_columns_created(self, spark):
        pdf = pd.DataFrame(
            {
                "num_a": [1.0, np.nan, 3.0, np.nan],
                "num_b": [np.nan, 2.0, 3.0, 4.0],
            }
        )
        sdf = spark.createDataFrame(pdf)
        eng = SparkMissingValueEngineer(
            MissingConfig(
                add_indicators=True,
                add_row_missing_count=False,
                imputation_strategy=None,
            )
        )
        result = eng.fit_transform(sdf)
        assert "num_a_missing" in result.columns
        assert "num_b_missing" in result.columns

    def test_indicator_values_correct(self, spark):
        pdf = pd.DataFrame({"x": [1.0, None, 3.0, None]})
        sdf = spark.createDataFrame(pdf)
        eng = SparkMissingValueEngineer(
            MissingConfig(
                add_indicators=True,
                add_row_missing_count=False,
                imputation_strategy=None,
            )
        )
        result = eng.fit_transform(sdf).toPandas()
        expected = [0, 1, 0, 1]
        assert result["x_missing"].tolist() == expected

    def test_threshold_filters_low_missingness(self, spark):
        pdf = pd.DataFrame(
            {
                "high_miss": [np.nan] * 20 + [1.0] * 80,
                "low_miss": [np.nan] + [1.0] * 99,
            }
        )
        sdf = spark.createDataFrame(pdf)
        eng = SparkMissingValueEngineer(
            MissingConfig(
                add_indicators=True,
                add_row_missing_count=False,
                imputation_strategy=None,
                indicator_threshold=0.05,
            )
        )
        result = eng.fit_transform(sdf)
        assert "high_miss_missing" in result.columns
        assert "low_miss_missing" not in result.columns

    def test_no_indicators_when_disabled(self, spark):
        pdf = pd.DataFrame({"x": [1.0, np.nan, 3.0]})
        sdf = spark.createDataFrame(pdf)
        eng = SparkMissingValueEngineer(
            MissingConfig(
                add_indicators=False,
                add_row_missing_count=False,
                imputation_strategy=None,
            )
        )
        result = eng.fit_transform(sdf)
        missing_cols = [c for c in result.columns if c.endswith("_missing")]
        assert missing_cols == []


class TestRowMissingCount:
    """Tests for row-level missing count feature."""

    def test_count_column_created(self, spark):
        pdf = pd.DataFrame({"a": [1.0, np.nan], "b": [np.nan, 2.0]})
        sdf = spark.createDataFrame(pdf)
        eng = SparkMissingValueEngineer(
            MissingConfig(
                add_indicators=False,
                add_row_missing_count=True,
                imputation_strategy=None,
            )
        )
        result = eng.fit_transform(sdf)
        assert "missing_count" in result.columns

    def test_count_values_correct(self, spark):
        pdf = pd.DataFrame(
            {
                "a": [1.0, None, None],
                "b": [None, None, 3.0],
            }
        )
        sdf = spark.createDataFrame(pdf)
        eng = SparkMissingValueEngineer(
            MissingConfig(
                add_indicators=False,
                add_row_missing_count=True,
                imputation_strategy=None,
            )
        )
        result = eng.fit_transform(sdf).toPandas()
        expected = [1, 2, 1]
        assert result["missing_count"].tolist() == expected

    def test_no_count_when_no_missing(self, spark):
        pdf = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
        sdf = spark.createDataFrame(pdf)
        eng = SparkMissingValueEngineer(
            MissingConfig(
                add_indicators=False,
                add_row_missing_count=True,
                imputation_strategy=None,
            )
        )
        result = eng.fit_transform(sdf)
        assert "missing_count" not in result.columns


class TestPatternFeatures:
    """Tests for correlated missingness pattern features."""

    def test_pattern_detected(self, spark):
        pdf = pd.DataFrame(
            {
                "a": [1.0, None, 3.0, None],
                "b": [2.0, None, 4.0, None],
                "c": [None, 1.0, 2.0, 3.0],
            }
        )
        sdf = spark.createDataFrame(pdf)
        eng = SparkMissingValueEngineer(
            MissingConfig(
                add_indicators=False,
                add_row_missing_count=False,
                add_pattern_features=True,
                imputation_strategy=None,
            )
        )
        result = eng.fit_transform(sdf)
        pattern_cols = [c for c in result.columns if c.startswith("missing_pattern_")]
        assert len(pattern_cols) >= 1

    def test_pattern_values_correct(self, spark):
        pdf = pd.DataFrame(
            {
                "a": [1.0, None, 3.0, None],
                "b": [2.0, None, 4.0, None],
            }
        )
        sdf = spark.createDataFrame(pdf)
        eng = SparkMissingValueEngineer(
            MissingConfig(
                add_indicators=False,
                add_row_missing_count=False,
                add_pattern_features=True,
                imputation_strategy=None,
            )
        )
        result = eng.fit_transform(sdf).toPandas()
        pattern_col = [c for c in result.columns if c.startswith("missing_pattern_")][0]
        expected = [0, 1, 0, 1]
        assert result[pattern_col].tolist() == expected


class TestImputation:
    """Tests for missing value imputation strategies."""

    def test_median_imputation(self, spark):
        pdf = pd.DataFrame({"x": [1.0, 2.0, None, 4.0]})
        sdf = spark.createDataFrame(pdf)
        eng = SparkMissingValueEngineer(
            MissingConfig(
                add_indicators=False,
                add_row_missing_count=False,
                imputation_strategy="median",
            )
        )
        result = eng.fit_transform(sdf).toPandas()
        assert not result["x"].isnull().any()
        assert result["x"].iloc[2] == pytest.approx(2.0, abs=0.5)

    def test_mean_imputation(self, spark):
        pdf = pd.DataFrame({"x": [1.0, 2.0, None, 3.0]})
        sdf = spark.createDataFrame(pdf)
        eng = SparkMissingValueEngineer(
            MissingConfig(
                add_indicators=False,
                add_row_missing_count=False,
                imputation_strategy="mean",
            )
        )
        result = eng.fit_transform(sdf).toPandas()
        assert not result["x"].isnull().any()
        assert result["x"].iloc[2] == pytest.approx(2.0)

    def test_mode_imputation(self, spark):
        from pyspark.sql import Row
        from pyspark.sql.types import StringType, StructField, StructType

        schema = StructType([StructField("x", StringType(), True)])
        sdf = spark.createDataFrame(
            [Row(x="a"), Row(x="b"), Row(x="b"), Row(x=None)], schema=schema
        )
        eng = SparkMissingValueEngineer(
            MissingConfig(
                add_indicators=False,
                add_row_missing_count=False,
                imputation_strategy="mode",
            )
        )
        result = eng.fit_transform(sdf).toPandas()
        assert result["x"].iloc[3] == "b"

    def test_constant_imputation(self, spark):
        pdf = pd.DataFrame({"x": [1.0, None, 3.0]})
        sdf = spark.createDataFrame(pdf)
        eng = SparkMissingValueEngineer(
            MissingConfig(
                add_indicators=False,
                add_row_missing_count=False,
                imputation_strategy="constant",
                fill_value=-999,
            )
        )
        result = eng.fit_transform(sdf).toPandas()
        assert result["x"].iloc[1] == -999

    def test_no_imputation_when_none(self, spark):
        pdf = pd.DataFrame({"x": [1.0, None, 3.0]})
        sdf = spark.createDataFrame(pdf)
        eng = SparkMissingValueEngineer(
            MissingConfig(
                add_indicators=False,
                add_row_missing_count=False,
                imputation_strategy=None,
            )
        )
        result = eng.fit_transform(sdf).toPandas()
        assert result["x"].isnull().sum() == 1


class TestTransformOnNewData:
    """Tests verifying correct behaviour on unseen test data."""

    def test_transform_uses_train_statistics(self, spark):
        train = spark.createDataFrame(pd.DataFrame({"x": [1.0, 2.0, None, 4.0]}))
        test = spark.createDataFrame(pd.DataFrame({"x": [None, 10.0]}))
        eng = SparkMissingValueEngineer(
            MissingConfig(
                add_indicators=True,
                add_row_missing_count=False,
                imputation_strategy="median",
            )
        )
        eng.fit(train)
        result = eng.transform(test).toPandas()
        assert result["x"].iloc[0] == pytest.approx(2.0, abs=0.5)
        assert result["x_missing"].iloc[0] == 1

    def test_transform_without_fit_raises(self):
        eng = SparkMissingValueEngineer()
        with pytest.raises(RuntimeError, match="not fitted"):
            eng.transform(None)


class TestInputValidation:
    """Tests for input type validation."""

    def test_rejects_pandas_dataframe(self):
        eng = SparkMissingValueEngineer()
        with pytest.raises(TypeError, match="Expected pyspark.sql.DataFrame"):
            eng.fit(pd.DataFrame({"x": [1.0]}))


class TestEdgeCases:
    """Edge case tests."""

    def test_no_missing_values(self, spark):
        pdf = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
        sdf = spark.createDataFrame(pdf)
        eng = SparkMissingValueEngineer()
        result = eng.fit_transform(sdf)
        assert sorted(result.columns) == ["a", "b"]

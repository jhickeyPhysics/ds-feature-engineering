import pandas as pd
import pytest
from pyspark.sql import Row
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

from ds_feature_engineering.encoding.config import EncodingConfig
from ds_feature_engineering.encoding.spark_engineer import SparkCategoricalEncoder

pytestmark = pytest.mark.spark


def _make_cat_df(spark):
    """Create a Spark DataFrame with categorical and target columns."""
    schema = StructType(
        [
            StructField("cat", StringType(), True),
            StructField("num", DoubleType(), True),
            StructField("target", IntegerType(), True),
        ]
    )
    data = [
        Row(cat="a", num=1.0, target=0),
        Row(cat="b", num=2.0, target=1),
        Row(cat="a", num=3.0, target=1),
        Row(cat="b", num=4.0, target=0),
        Row(cat="a", num=5.0, target=1),
        Row(cat="b", num=6.0, target=1),
        Row(cat="a", num=7.0, target=0),
        Row(cat="b", num=8.0, target=0),
    ]
    return spark.createDataFrame(data, schema=schema)


class TestTargetEncoding:
    """Tests for target encoding."""

    def test_target_column_created(self, spark):
        sdf = _make_cat_df(spark)
        eng = SparkCategoricalEncoder(
            EncodingConfig(
                target_encode=True,
                frequency_encode=False,
            )
        )
        result = eng.fit_transform(sdf, y_col="target")
        assert "cat_target" in result.columns

    def test_target_values_not_nan(self, spark):
        sdf = _make_cat_df(spark)
        eng = SparkCategoricalEncoder(
            EncodingConfig(
                target_encode=True,
                frequency_encode=False,
            )
        )
        result = eng.fit_transform(sdf, y_col="target").toPandas()
        assert not result["cat_target"].isnull().any()

    def test_target_transform_uses_global_maps(self, spark):
        sdf = _make_cat_df(spark)
        eng = SparkCategoricalEncoder(
            EncodingConfig(
                target_encode=True,
                frequency_encode=False,
            )
        )
        eng.fit(sdf, y_col="target")

        test_schema = StructType(
            [
                StructField("cat", StringType(), True),
                StructField("num", DoubleType(), True),
            ]
        )
        test_df = spark.createDataFrame(
            [Row(cat="a", num=1.0), Row(cat="b", num=2.0)],
            schema=test_schema,
        )
        result = eng.transform(test_df).toPandas()
        assert "cat_target" in result.columns
        assert not result["cat_target"].isnull().any()


class TestFrequencyEncoding:
    """Tests for frequency encoding."""

    def test_freq_column_created(self, spark):
        sdf = _make_cat_df(spark)
        eng = SparkCategoricalEncoder(
            EncodingConfig(
                target_encode=False,
                frequency_encode=True,
            )
        )
        result = eng.fit_transform(sdf, y_col="target")
        assert "cat_freq" in result.columns

    def test_freq_values_correct(self, spark):
        sdf = _make_cat_df(spark)
        eng = SparkCategoricalEncoder(
            EncodingConfig(
                target_encode=False,
                frequency_encode=True,
            )
        )
        result = eng.fit_transform(sdf, y_col="target").toPandas()
        # 4 a's and 4 b's out of 8
        assert result["cat_freq"].iloc[0] == pytest.approx(0.5)


class TestOrdinalEncoding:
    """Tests for ordinal encoding."""

    def test_ordinal_column_created(self, spark):
        sdf = _make_cat_df(spark)
        eng = SparkCategoricalEncoder(
            EncodingConfig(
                target_encode=False,
                frequency_encode=False,
                ordinal_encode=True,
            )
        )
        result = eng.fit_transform(sdf, y_col="target")
        assert "cat_ordinal" in result.columns

    def test_ordinal_values_are_integers(self, spark):
        sdf = _make_cat_df(spark)
        eng = SparkCategoricalEncoder(
            EncodingConfig(
                target_encode=False,
                frequency_encode=False,
                ordinal_encode=True,
            )
        )
        result = eng.fit_transform(sdf, y_col="target").toPandas()
        assert set(result["cat_ordinal"].unique()) == {0.0, 1.0}


class TestLOOEncoding:
    """Tests for leave-one-out encoding."""

    def test_loo_column_created(self, spark):
        sdf = _make_cat_df(spark)
        eng = SparkCategoricalEncoder(
            EncodingConfig(
                target_encode=False,
                frequency_encode=False,
                loo_encode=True,
            )
        )
        result = eng.fit_transform(sdf, y_col="target")
        assert "cat_loo" in result.columns

    def test_loo_values_not_nan(self, spark):
        sdf = _make_cat_df(spark)
        eng = SparkCategoricalEncoder(
            EncodingConfig(
                target_encode=False,
                frequency_encode=False,
                loo_encode=True,
            )
        )
        result = eng.fit_transform(sdf, y_col="target").toPandas()
        assert not result["cat_loo"].isnull().any()


class TestWoEEncoding:
    """Tests for Weight of Evidence encoding."""

    def test_woe_column_created(self, spark):
        sdf = _make_cat_df(spark)
        eng = SparkCategoricalEncoder(
            EncodingConfig(
                target_encode=False,
                frequency_encode=False,
                woe_encode=True,
            )
        )
        result = eng.fit_transform(sdf, y_col="target")
        assert "cat_woe" in result.columns

    def test_woe_values_not_nan(self, spark):
        sdf = _make_cat_df(spark)
        eng = SparkCategoricalEncoder(
            EncodingConfig(
                target_encode=False,
                frequency_encode=False,
                woe_encode=True,
            )
        )
        result = eng.fit_transform(sdf, y_col="target").toPandas()
        assert not result["cat_woe"].isnull().any()


class TestFittedGuard:
    """Tests for fitted state validation."""

    def test_transform_without_fit_raises(self):
        eng = SparkCategoricalEncoder()
        with pytest.raises(RuntimeError, match="not fitted"):
            eng.transform(None)

    def test_fit_requires_y_for_target(self, spark):
        sdf = _make_cat_df(spark)
        eng = SparkCategoricalEncoder(EncodingConfig(target_encode=True))
        with pytest.raises(ValueError, match="y_col is required"):
            eng.fit(sdf)


class TestInputValidation:
    """Tests for input type validation."""

    def test_rejects_pandas_dataframe(self):
        eng = SparkCategoricalEncoder()
        with pytest.raises(TypeError, match="Expected pyspark.sql.DataFrame"):
            eng.fit(pd.DataFrame({"cat": ["a"]}))

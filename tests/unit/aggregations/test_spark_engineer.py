import pandas as pd
import pytest

from ds_feature_engineering.aggregations.config import AggregationConfig
from ds_feature_engineering.aggregations.spark_engineer import SparkAggregationEngineer

pytestmark = pytest.mark.spark


@pytest.fixture()
def agg_sdf(spark):
    """Spark DataFrame for aggregation testing."""
    pdf = pd.DataFrame(
        {
            "cat": ["a", "a", "b", "b"],
            "val": [10.0, 20.0, 30.0, 40.0],
        }
    )
    return spark.createDataFrame(pdf)


class TestBasicAggregations:
    """Tests for basic group-by aggregation features."""

    def test_mean_column_created(self, agg_sdf):
        eng = SparkAggregationEngineer(
            AggregationConfig(
                group_by_columns=["cat"],
                agg_functions=["mean"],
                add_group_deviation=False,
                add_group_ratio=False,
            )
        )
        result = eng.fit_transform(agg_sdf)
        assert "val_mean_by_cat" in result.columns

    def test_mean_values_correct(self, agg_sdf):
        eng = SparkAggregationEngineer(
            AggregationConfig(
                group_by_columns=["cat"],
                agg_functions=["mean"],
                add_group_deviation=False,
                add_group_ratio=False,
            )
        )
        result = eng.fit_transform(agg_sdf).toPandas()
        # Group "a": mean=15, group "b": mean=35
        a_rows = result[result["cat"] == "a"]
        b_rows = result[result["cat"] == "b"]
        assert a_rows["val_mean_by_cat"].iloc[0] == pytest.approx(15.0)
        assert b_rows["val_mean_by_cat"].iloc[0] == pytest.approx(35.0)

    def test_multiple_agg_functions(self, agg_sdf):
        eng = SparkAggregationEngineer(
            AggregationConfig(
                group_by_columns=["cat"],
                agg_functions=["mean", "min", "max"],
                add_group_deviation=False,
                add_group_ratio=False,
            )
        )
        result = eng.fit_transform(agg_sdf)
        assert "val_mean_by_cat" in result.columns
        assert "val_min_by_cat" in result.columns
        assert "val_max_by_cat" in result.columns

    def test_median_aggregation(self, agg_sdf):
        eng = SparkAggregationEngineer(
            AggregationConfig(
                group_by_columns=["cat"],
                agg_functions=["median"],
                add_group_deviation=False,
                add_group_ratio=False,
            )
        )
        result = eng.fit_transform(agg_sdf)
        assert "val_median_by_cat" in result.columns


class TestGroupDeviation:
    """Tests for group deviation features."""

    def test_deviation_column_created(self, agg_sdf):
        eng = SparkAggregationEngineer(
            AggregationConfig(
                group_by_columns=["cat"],
                agg_functions=[],
                add_group_deviation=True,
                add_group_ratio=False,
            )
        )
        result = eng.fit_transform(agg_sdf)
        assert "val_by_cat_dev" in result.columns

    def test_deviation_values_correct(self, agg_sdf):
        eng = SparkAggregationEngineer(
            AggregationConfig(
                group_by_columns=["cat"],
                agg_functions=[],
                add_group_deviation=True,
                add_group_ratio=False,
            )
        )
        result = eng.fit_transform(agg_sdf).toPandas()
        # group a: mean=15, so 10-15=-5, 20-15=5
        a_rows = result[result["cat"] == "a"].sort_values("val")
        assert a_rows["val_by_cat_dev"].iloc[0] == pytest.approx(-5.0)
        assert a_rows["val_by_cat_dev"].iloc[1] == pytest.approx(5.0)


class TestGroupRatio:
    """Tests for group ratio features."""

    def test_ratio_column_created(self, agg_sdf):
        eng = SparkAggregationEngineer(
            AggregationConfig(
                group_by_columns=["cat"],
                agg_functions=[],
                add_group_deviation=False,
                add_group_ratio=True,
            )
        )
        result = eng.fit_transform(agg_sdf)
        assert "val_by_cat_ratio" in result.columns


class TestGroupRank:
    """Tests for group rank features."""

    def test_rank_column_created(self, agg_sdf):
        eng = SparkAggregationEngineer(
            AggregationConfig(
                group_by_columns=["cat"],
                agg_functions=[],
                add_group_deviation=False,
                add_group_ratio=False,
                add_group_rank=True,
            )
        )
        result = eng.fit_transform(agg_sdf)
        assert "val_by_cat_rank" in result.columns


class TestTransformOnNewData:
    """Tests for applying fitted aggregations to new data."""

    def test_transform_uses_train_stats(self, spark):
        train = spark.createDataFrame(
            pd.DataFrame(
                {
                    "cat": ["a", "a", "b", "b"],
                    "val": [10.0, 20.0, 30.0, 40.0],
                }
            )
        )
        test = spark.createDataFrame(
            pd.DataFrame(
                {
                    "cat": ["a", "b"],
                    "val": [100.0, 200.0],
                }
            )
        )
        eng = SparkAggregationEngineer(
            AggregationConfig(
                group_by_columns=["cat"],
                agg_functions=["mean"],
                add_group_deviation=False,
                add_group_ratio=False,
            )
        )
        eng.fit(train)
        result = eng.transform(test).toPandas()
        a_row = result[result["cat"] == "a"]
        assert a_row["val_mean_by_cat"].iloc[0] == pytest.approx(15.0)


class TestFittedGuard:
    """Tests for fitted state validation."""

    def test_transform_without_fit_raises(self):
        eng = SparkAggregationEngineer(AggregationConfig(group_by_columns=["cat"]))
        with pytest.raises(RuntimeError, match="not fitted"):
            eng.transform(None)


class TestInputValidation:
    """Tests for input type validation."""

    def test_rejects_pandas_dataframe(self):
        eng = SparkAggregationEngineer(AggregationConfig(group_by_columns=["cat"]))
        with pytest.raises(TypeError, match="Expected pyspark.sql.DataFrame"):
            eng.fit(pd.DataFrame({"cat": ["a"]}))

    def test_missing_group_column_raises(self, spark):
        sdf = spark.createDataFrame(pd.DataFrame({"val": [1.0]}))
        eng = SparkAggregationEngineer(AggregationConfig(group_by_columns=["cat"]))
        with pytest.raises(ValueError, match="Group-by columns not found"):
            eng.fit(sdf)

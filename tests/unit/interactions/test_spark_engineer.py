import pandas as pd
import pytest

from ds_feature_engineering.interactions.config import InteractionConfig
from ds_feature_engineering.interactions.spark_engineer import SparkInteractionEngineer

pytestmark = pytest.mark.spark


class TestInteractionColumns:
    """Tests for interaction feature creation."""

    def test_multiply_columns_created(self, spark):
        sdf = spark.createDataFrame(pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]}))
        eng = SparkInteractionEngineer(InteractionConfig(operations=["multiply"]))
        result = eng.fit_transform(sdf)
        assert "a_multiply_b" in result.columns

    def test_all_operations_created(self, spark):
        sdf = spark.createDataFrame(pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]}))
        eng = SparkInteractionEngineer(
            InteractionConfig(operations=["multiply", "divide", "add", "subtract"])
        )
        result = eng.fit_transform(sdf)
        assert "a_multiply_b" in result.columns
        assert "a_divide_b" in result.columns
        assert "a_add_b" in result.columns
        assert "a_subtract_b" in result.columns


class TestInteractionValues:
    """Tests for correctness of interaction values."""

    def test_multiply_values(self, spark):
        sdf = spark.createDataFrame(pd.DataFrame({"a": [2.0, 3.0], "b": [4.0, 5.0]}))
        eng = SparkInteractionEngineer(InteractionConfig(operations=["multiply"]))
        result = eng.fit_transform(sdf).toPandas()
        assert result["a_multiply_b"].tolist() == [8.0, 15.0]

    def test_divide_values(self, spark):
        sdf = spark.createDataFrame(pd.DataFrame({"a": [6.0, 10.0], "b": [3.0, 5.0]}))
        eng = SparkInteractionEngineer(InteractionConfig(operations=["divide"]))
        result = eng.fit_transform(sdf).toPandas()
        assert result["a_divide_b"].tolist() == [2.0, 2.0]

    def test_divide_by_zero_returns_null(self, spark):
        sdf = spark.createDataFrame(pd.DataFrame({"a": [6.0, 10.0], "b": [0.0, 5.0]}))
        eng = SparkInteractionEngineer(InteractionConfig(operations=["divide"]))
        result = eng.fit_transform(sdf).toPandas()
        assert pd.isna(result["a_divide_b"].iloc[0])
        assert result["a_divide_b"].iloc[1] == 2.0

    def test_ratio_to_sum(self, spark):
        sdf = spark.createDataFrame(pd.DataFrame({"a": [3.0, 4.0], "b": [1.0, 6.0]}))
        eng = SparkInteractionEngineer(
            InteractionConfig(operations=[], add_ratio_to_sum=True)
        )
        result = eng.fit_transform(sdf).toPandas()
        assert result["a_ratio_sum_b"].iloc[0] == pytest.approx(0.75)
        assert result["a_ratio_sum_b"].iloc[1] == pytest.approx(0.4)

    def test_ratio_to_sum_zero_denom(self, spark):
        sdf = spark.createDataFrame(pd.DataFrame({"a": [0.0], "b": [0.0]}))
        eng = SparkInteractionEngineer(
            InteractionConfig(operations=[], add_ratio_to_sum=True)
        )
        result = eng.fit_transform(sdf).toPandas()
        assert pd.isna(result["a_ratio_sum_b"].iloc[0])


class TestColumnPairs:
    """Tests for column pair configuration."""

    def test_explicit_pairs(self, spark):
        sdf = spark.createDataFrame(pd.DataFrame({"a": [1.0], "b": [2.0], "c": [3.0]}))
        eng = SparkInteractionEngineer(
            InteractionConfig(
                operations=["multiply"],
                column_pairs=[("a", "c")],
            )
        )
        result = eng.fit_transform(sdf)
        assert "a_multiply_c" in result.columns
        assert "a_multiply_b" not in result.columns

    def test_max_pairs_limit(self, spark):
        sdf = spark.createDataFrame(
            pd.DataFrame({"a": [1.0], "b": [2.0], "c": [3.0], "d": [4.0]})
        )
        eng = SparkInteractionEngineer(
            InteractionConfig(operations=["multiply"], max_pairs=2)
        )
        eng.fit(sdf)
        assert len(eng.column_pairs_) == 2


class TestFittedGuard:
    """Tests for fitted state validation."""

    def test_transform_without_fit_raises(self):
        eng = SparkInteractionEngineer()
        with pytest.raises(RuntimeError, match="not fitted"):
            eng.transform(None)


class TestInputValidation:
    """Tests for input type validation."""

    def test_rejects_pandas_dataframe(self):
        eng = SparkInteractionEngineer()
        with pytest.raises(TypeError, match="Expected pyspark.sql.DataFrame"):
            eng.fit(pd.DataFrame({"a": [1.0]}))

import pandas as pd
import pytest

from ds_feature_engineering.spark_base import SparkBaseFeatureEngineer

pytestmark = pytest.mark.spark


class TestValidateDataframe:
    """Tests for _validate_dataframe type checking."""

    def test_accepts_spark_dataframe(self, spark):
        sdf = spark.createDataFrame(pd.DataFrame({"a": [1, 2]}))
        eng = SparkBaseFeatureEngineer()
        result = eng._validate_dataframe(sdf)
        assert result is sdf

    def test_rejects_pandas_dataframe(self):
        eng = SparkBaseFeatureEngineer()
        with pytest.raises(TypeError, match="Expected pyspark.sql.DataFrame"):
            eng._validate_dataframe(pd.DataFrame({"a": [1]}))

    def test_rejects_list(self):
        eng = SparkBaseFeatureEngineer()
        with pytest.raises(TypeError, match="Expected pyspark.sql.DataFrame"):
            eng._validate_dataframe([[1, 2], [3, 4]])


class TestCheckIsFitted:
    """Tests for _check_is_fitted guard."""

    def test_raises_when_not_fitted(self):
        eng = SparkBaseFeatureEngineer()
        with pytest.raises(RuntimeError, match="not fitted yet"):
            eng._check_is_fitted()

    def test_passes_when_fitted(self):
        eng = SparkBaseFeatureEngineer()
        eng.feature_names_in_ = ["a", "b"]
        eng._check_is_fitted()  # should not raise


class TestColumnCollisions:
    """Tests for _warn_column_collisions."""

    def test_warns_on_collision(self):
        with pytest.warns(UserWarning, match="collide with existing"):
            SparkBaseFeatureEngineer._warn_column_collisions(
                ["a", "b", "c"], ["b", "d"]
            )

    def test_no_warning_without_collision(self):
        # Should not warn
        SparkBaseFeatureEngineer._warn_column_collisions(["a", "b"], ["c", "d"])

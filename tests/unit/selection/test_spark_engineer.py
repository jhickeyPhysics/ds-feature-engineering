import numpy as np
import pandas as pd
import pytest

from ds_feature_engineering.selection.config import SelectionConfig
from ds_feature_engineering.selection.spark_engineer import SparkFeatureSelector

pytestmark = pytest.mark.spark


@pytest.fixture()
def sel_sdf(spark):
    """Spark DataFrame for selection testing."""
    rng = np.random.default_rng(0)
    n = 100
    f0 = rng.normal(size=n)
    pdf = pd.DataFrame(
        {
            "f0": f0,
            "f1": rng.normal(size=n),
            "f2": f0 + rng.normal(0, 0.01, n),  # highly correlated with f0
            "f3": rng.normal(size=n),
            "f4": rng.normal(size=n),
            "target": (f0 * 2 + rng.normal(0, 0.1, n)),
        }
    )
    return spark.createDataFrame(pdf)


class TestCorrelationFilter:
    """Tests for high correlation filter."""

    def test_drops_correlated_features(self, sel_sdf):
        sel = SparkFeatureSelector(
            SelectionConfig(
                correlation_threshold=0.95,
                task_type="regression",
            )
        )
        sel.fit(sel_sdf, y_col="target")
        # f0 and f2 are highly correlated — one should be dropped
        assert len(sel.correlated_features_) >= 1

    def test_no_drops_when_disabled(self, sel_sdf):
        sel = SparkFeatureSelector(
            SelectionConfig(
                correlation_threshold=None,
                task_type="regression",
            )
        )
        sel.fit(sel_sdf, y_col="target")
        assert len(sel.correlated_features_) == 0


class TestLeakageDetection:
    """Tests for leakage detection."""

    def test_detects_leaky_features(self, spark):
        rng = np.random.default_rng(0)
        n = 100
        target = rng.normal(size=n)
        pdf = pd.DataFrame(
            {
                "leaky": target + rng.normal(0, 0.001, n),
                "normal": rng.normal(size=n),
                "target": target,
            }
        )
        sdf = spark.createDataFrame(pdf)
        sel = SparkFeatureSelector(
            SelectionConfig(
                correlation_threshold=None,
                leakage_threshold=0.99,
                task_type="regression",
            )
        )
        sel.fit(sdf, y_col="target")
        assert "leaky" in sel.leaky_features_


class TestTransform:
    """Tests for transform output."""

    def test_transform_drops_features(self, sel_sdf):
        sel = SparkFeatureSelector(
            SelectionConfig(
                correlation_threshold=0.95,
                task_type="regression",
            )
        )
        sel.fit(sel_sdf, y_col="target")
        result = sel.transform(sel_sdf)
        assert len(result.columns) <= len(sel_sdf.columns)

    def test_target_not_in_output(self, sel_sdf):
        sel = SparkFeatureSelector(
            SelectionConfig(
                correlation_threshold=None,
                task_type="regression",
            )
        )
        sel.fit(sel_sdf, y_col="target")
        # features_to_keep_ should not include the target column
        assert "target" not in sel.features_to_keep_


class TestFittedGuard:
    """Tests for fitted state validation."""

    def test_transform_without_fit_raises(self):
        sel = SparkFeatureSelector(SelectionConfig(task_type="regression"))
        with pytest.raises(RuntimeError, match="not fitted"):
            sel.transform(None)


class TestInputValidation:
    """Tests for input type validation."""

    def test_rejects_pandas_dataframe(self):
        sel = SparkFeatureSelector(SelectionConfig(task_type="regression"))
        with pytest.raises(TypeError, match="Expected pyspark.sql.DataFrame"):
            sel.fit(pd.DataFrame({"a": [1.0]}))

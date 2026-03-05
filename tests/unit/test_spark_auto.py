import numpy as np
import pandas as pd
import pytest

from ds_feature_engineering.missing.config import MissingConfig
from ds_feature_engineering.interactions.config import InteractionConfig
from ds_feature_engineering.selection.config import SelectionConfig
from ds_feature_engineering.spark_auto import SparkAutoConfig, SparkAutoFeatureEngineer

pytestmark = pytest.mark.spark


@pytest.fixture()
def auto_sdf(spark):
    """Spark DataFrame for auto pipeline testing."""
    rng = np.random.default_rng(0)
    n = 100
    f0 = rng.normal(size=n)
    pdf = pd.DataFrame(
        {
            "f0": f0,
            "f1": rng.normal(size=n),
            "f2": rng.normal(size=n),
            "target": (f0 * 2 + rng.normal(0, 0.1, n)),
        }
    )
    # Inject some NaN values
    pdf.loc[0, "f0"] = np.nan
    pdf.loc[1, "f1"] = np.nan
    return spark.createDataFrame(pdf)


class TestSparkAutoConfig:
    """Tests for SparkAutoConfig."""

    def test_default_config(self):
        cfg = SparkAutoConfig()
        assert cfg.missing is not None
        assert cfg.encoding is None
        assert cfg.transformations is None
        assert cfg.aggregations is None
        assert cfg.interactions is None
        assert cfg.selection is None

    def test_all_none(self):
        cfg = SparkAutoConfig(missing=None)
        assert cfg.missing is None


class TestSparkAutoFitTransform:
    """Tests for fit_transform pipeline."""

    def test_missing_only(self, auto_sdf):
        eng = SparkAutoFeatureEngineer(SparkAutoConfig())
        result = eng.fit_transform(auto_sdf, y_col="target")
        assert result is not None
        # Missing indicators + row missing count should be added
        assert len(result.columns) > len(auto_sdf.columns)

    def test_all_disabled(self, auto_sdf):
        cfg = SparkAutoConfig(missing=None)
        eng = SparkAutoFeatureEngineer(cfg)
        result = eng.fit_transform(auto_sdf, y_col="target")
        # No modules active — output should match input
        assert set(result.columns) == set(auto_sdf.columns)

    def test_missing_and_selection(self, auto_sdf):
        cfg = SparkAutoConfig(
            missing=MissingConfig(),
            selection=SelectionConfig(
                correlation_threshold=0.95,
                task_type="regression",
            ),
        )
        eng = SparkAutoFeatureEngineer(cfg)
        result = eng.fit_transform(auto_sdf, y_col="target")
        assert result is not None
        assert len(result.columns) > 0

    def test_missing_and_interactions(self, auto_sdf):
        cfg = SparkAutoConfig(
            missing=MissingConfig(),
            interactions=InteractionConfig(
                numeric_columns=["f0", "f1"],
                multiply=True,
                add=False,
                subtract=False,
                divide=False,
                ratio_to_sum=False,
            ),
        )
        eng = SparkAutoFeatureEngineer(cfg)
        result = eng.fit_transform(auto_sdf, y_col="target")
        col_names = result.columns
        assert any("multiply" in c for c in col_names)


class TestSparkAutoTransform:
    """Tests for transform on new data."""

    def test_transform_after_fit(self, auto_sdf):
        eng = SparkAutoFeatureEngineer(SparkAutoConfig())
        eng.fit(auto_sdf, y_col="target")
        result = eng.transform(auto_sdf)
        assert result is not None
        assert len(result.columns) == len(eng.feature_names_out_)

    def test_transform_without_fit_raises(self):
        eng = SparkAutoFeatureEngineer(SparkAutoConfig())
        with pytest.raises(RuntimeError, match="not fitted"):
            eng.transform(None)


class TestSparkAutoInputValidation:
    """Tests for input type validation."""

    def test_rejects_pandas_dataframe(self):
        eng = SparkAutoFeatureEngineer(SparkAutoConfig())
        with pytest.raises(TypeError, match="Expected pyspark.sql.DataFrame"):
            eng.fit(pd.DataFrame({"a": [1.0]}))

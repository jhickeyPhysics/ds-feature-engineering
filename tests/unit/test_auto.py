import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge

from ds_feature_engineering.aggregations.config import AggregationConfig
from ds_feature_engineering.auto import AutoConfig, AutoFeatureEngineer
from ds_feature_engineering.encoding.config import EncodingConfig
from ds_feature_engineering.interactions.config import InteractionConfig
from ds_feature_engineering.missing.config import MissingConfig
from ds_feature_engineering.oof.config import OOFConfig
from ds_feature_engineering.selection.config import SelectionConfig
from ds_feature_engineering.transformations.config import TransformationConfig


@pytest.fixture()
def df_mixed() -> tuple[pd.DataFrame, pd.Series]:
    """DataFrame with numeric, categorical, and missing values."""
    rng = np.random.default_rng(42)
    n = 100
    signal = rng.normal(0, 1, n)
    return (
        pd.DataFrame({
            "num_1": signal,
            "num_2": rng.normal(0, 1, n),
            "cat": rng.choice(["a", "b", "c"], n),
            "with_nan": np.where(rng.random(n) > 0.8, np.nan, signal),
        }),
        pd.Series(signal * 2 + rng.normal(0, 0.5, n)),
    )


class TestAutoConfig:
    """Tests for AutoConfig defaults and validation."""

    def test_default_only_missing_enabled(self) -> None:
        cfg = AutoConfig()
        assert cfg.missing is not None
        assert cfg.encoding is None
        assert cfg.transformations is None
        assert cfg.aggregations is None
        assert cfg.interactions is None
        assert cfg.oof is None
        assert cfg.selection is None

    def test_all_none(self) -> None:
        cfg = AutoConfig(missing=None)
        assert cfg.missing is None

    def test_custom_configs(self) -> None:
        cfg = AutoConfig(
            missing=MissingConfig(add_indicators=False),
            encoding=EncodingConfig(target_encode=True),
            transformations=TransformationConfig(log_transform=True),
        )
        assert cfg.missing is not None
        assert not cfg.missing.add_indicators
        assert cfg.encoding is not None
        assert cfg.transformations is not None


class TestMissingOnly:
    """Tests with only missing module enabled."""

    def test_missing_values_handled(
        self, df_mixed: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = df_mixed
        eng = AutoFeatureEngineer(AutoConfig(
            missing=MissingConfig(imputation_strategy="median"),
        ))
        result = eng.fit_transform(X, y)
        # with_nan column should have no NaN after imputation
        assert result["with_nan"].isna().sum() == 0

    def test_indicator_created(
        self, df_mixed: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = df_mixed
        eng = AutoFeatureEngineer(AutoConfig(
            missing=MissingConfig(add_indicators=True),
        ))
        result = eng.fit_transform(X, y)
        assert "with_nan_missing" in result.columns


class TestEncodingStep:
    """Tests with encoding enabled."""

    def test_target_encoding_applied(
        self, df_mixed: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = df_mixed
        eng = AutoFeatureEngineer(AutoConfig(
            missing=MissingConfig(),
            encoding=EncodingConfig(
                target_encode=True,
                frequency_encode=False,
            ),
        ))
        result = eng.fit_transform(X, y)
        assert "cat_target" in result.columns

    def test_frequency_encoding_applied(
        self, df_mixed: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = df_mixed
        eng = AutoFeatureEngineer(AutoConfig(
            missing=MissingConfig(),
            encoding=EncodingConfig(
                target_encode=False,
                frequency_encode=True,
            ),
        ))
        result = eng.fit_transform(X, y)
        assert "cat_freq" in result.columns


class TestTransformationsStep:
    """Tests with transformations enabled."""

    def test_log_columns_created(
        self, df_mixed: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = df_mixed
        eng = AutoFeatureEngineer(AutoConfig(
            missing=MissingConfig(),
            transformations=TransformationConfig(log_transform=True),
        ))
        result = eng.fit_transform(X, y)
        assert "num_1_log" in result.columns

    def test_originals_preserved(
        self, df_mixed: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = df_mixed
        eng = AutoFeatureEngineer(AutoConfig(
            missing=MissingConfig(),
            transformations=TransformationConfig(log_transform=True),
        ))
        result = eng.fit_transform(X, y)
        assert "num_1" in result.columns


class TestAggregationsStep:
    """Tests with aggregations enabled."""

    def test_agg_columns_created(
        self, df_mixed: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = df_mixed
        eng = AutoFeatureEngineer(AutoConfig(
            missing=MissingConfig(),
            aggregations=AggregationConfig(
                group_by_columns=["cat"],
                agg_functions=["mean"],
            ),
        ))
        result = eng.fit_transform(X, y)
        assert "num_1_mean_by_cat" in result.columns


class TestInteractionsStep:
    """Tests with interactions enabled."""

    def test_interaction_columns_created(self) -> None:
        rng = np.random.default_rng(42)
        n = 50
        X = pd.DataFrame({
            "a": rng.normal(0, 1, n),
            "b": rng.normal(0, 1, n),
        })
        y = pd.Series(rng.normal(0, 1, n))
        eng = AutoFeatureEngineer(AutoConfig(
            missing=None,
            interactions=InteractionConfig(
                operations=["multiply"],
                max_pairs=10,
            ),
        ))
        result = eng.fit_transform(X, y)
        assert "a_multiply_b" in result.columns


class TestOOFStep:
    """Tests with OOF enabled."""

    def test_oof_column_created(self) -> None:
        rng = np.random.default_rng(42)
        n = 50
        X = pd.DataFrame({
            "a": rng.normal(0, 1, n),
            "b": rng.normal(0, 1, n),
        })
        y = pd.Series(rng.normal(0, 1, n))
        eng = AutoFeatureEngineer(AutoConfig(
            missing=None,
            oof=OOFConfig(
                estimators={"ridge": Ridge()},
                task_type="regression",
                n_folds=3,
            ),
        ))
        result = eng.fit_transform(X, y)
        assert "oof_ridge" in result.columns

    def test_oof_no_nan_in_train(self) -> None:
        rng = np.random.default_rng(42)
        n = 50
        X = pd.DataFrame({
            "a": rng.normal(0, 1, n),
            "b": rng.normal(0, 1, n),
        })
        y = pd.Series(rng.normal(0, 1, n))
        eng = AutoFeatureEngineer(AutoConfig(
            missing=None,
            oof=OOFConfig(
                estimators={"ridge": Ridge()},
                task_type="regression",
                n_folds=3,
            ),
        ))
        result = eng.fit_transform(X, y)
        assert result["oof_ridge"].isna().sum() == 0


class TestSelectionStep:
    """Tests with selection enabled."""

    def test_correlated_features_removed(self) -> None:
        rng = np.random.default_rng(42)
        n = 200
        a = rng.normal(0, 1, n)
        X = pd.DataFrame({
            "a": a,
            "b": a + rng.normal(0, 0.001, n),  # near-perfect copy
            "c": rng.normal(0, 1, n),
        })
        y = pd.Series(a * 2 + rng.normal(0, 0.5, n))
        eng = AutoFeatureEngineer(AutoConfig(
            missing=None,
            selection=SelectionConfig(
                correlation_threshold=0.95,
                task_type="regression",
                leakage_threshold=None,
            ),
        ))
        result = eng.fit_transform(X, y)
        assert len(result.columns) < 3
        assert "c" in result.columns


class TestTransformOnNewData:
    """Tests for transform on unseen test data."""

    def test_same_columns_on_test(
        self, df_mixed: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = df_mixed
        eng = AutoFeatureEngineer(AutoConfig(
            missing=MissingConfig(),
            encoding=EncodingConfig(target_encode=True, frequency_encode=True),
            transformations=TransformationConfig(log_transform=True),
        ))
        eng.fit(X, y)

        X_test = pd.DataFrame({
            "num_1": [1.0, 2.0],
            "num_2": [3.0, 4.0],
            "cat": ["a", "b"],
            "with_nan": [np.nan, 5.0],
        })
        result = eng.transform(X_test)
        assert set(eng.feature_names_out_) == set(result.columns)

    def test_transform_without_fit_raises(self) -> None:
        eng = AutoFeatureEngineer()
        with pytest.raises(Exception):
            eng.transform(pd.DataFrame({"a": [1.0]}))

    def test_test_no_nan_after_missing(self) -> None:
        X_train = pd.DataFrame({
            "a": [1.0, np.nan, 3.0, 4.0],
            "b": [10.0, 20.0, np.nan, 40.0],
        })
        y = pd.Series([1.0, 2.0, 3.0, 4.0])

        eng = AutoFeatureEngineer(AutoConfig(
            missing=MissingConfig(imputation_strategy="median"),
        ))
        eng.fit(X_train, y)

        X_test = pd.DataFrame({
            "a": [np.nan, 5.0],
            "b": [np.nan, 60.0],
        })
        result = eng.transform(X_test)
        assert result.isna().sum().sum() == 0


class TestSklearnCompatibility:
    """Tests for scikit-learn API compatibility."""

    def test_clone(self) -> None:
        eng = AutoFeatureEngineer(AutoConfig(
            missing=MissingConfig(),
            transformations=TransformationConfig(log_transform=True),
        ))
        cloned = clone(eng)
        assert cloned.config.missing is not None
        assert cloned.config.transformations is not None

    def test_invalid_input_type(self) -> None:
        eng = AutoFeatureEngineer()
        with pytest.raises(TypeError, match="Expected pandas DataFrame"):
            eng.fit([[1, 2]])


class TestDisabledModules:
    """Tests for skipping modules."""

    def test_all_disabled(self) -> None:
        X = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
        y = pd.Series([1.0, 2.0, 3.0])
        eng = AutoFeatureEngineer(AutoConfig(missing=None))
        result = eng.fit_transform(X, y)
        assert list(result.columns) == ["a"]
        assert len(result) == 3

    def test_no_y_skips_y_dependent_steps(self) -> None:
        X = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
        eng = AutoFeatureEngineer(AutoConfig(
            missing=None,
            transformations=TransformationConfig(log_transform=True),
        ))
        result = eng.fit_transform(X)
        assert "a_log" in result.columns


class TestEndToEnd:
    """Integration-style tests combining multiple modules."""

    def test_missing_encoding_transformations(
        self, df_mixed: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = df_mixed
        eng = AutoFeatureEngineer(AutoConfig(
            missing=MissingConfig(imputation_strategy="median"),
            encoding=EncodingConfig(
                target_encode=True, frequency_encode=True,
            ),
            transformations=TransformationConfig(log_transform=True),
        ))
        result = eng.fit_transform(X, y)
        # No NaN
        assert result.isna().sum().sum() == 0
        # Encoding columns present
        assert "cat_target" in result.columns
        assert "cat_freq" in result.columns
        # Log columns present
        assert "num_1_log" in result.columns

    def test_full_pipeline_no_oof(self) -> None:
        rng = np.random.default_rng(42)
        n = 200
        signal = rng.normal(0, 1, n)
        X = pd.DataFrame({
            "signal": signal,
            "noise": rng.normal(0, 1, n),
            "cat": rng.choice(["x", "y"], n),
            "with_nan": np.where(rng.random(n) > 0.9, np.nan, signal),
        })
        y = pd.Series(signal * 2 + rng.normal(0, 1, n))

        eng = AutoFeatureEngineer(AutoConfig(
            missing=MissingConfig(imputation_strategy="median"),
            encoding=EncodingConfig(
                target_encode=True, frequency_encode=True,
            ),
            transformations=TransformationConfig(
                log_transform=True, winsorize=True,
            ),
            interactions=InteractionConfig(
                operations=["multiply"],
                max_pairs=10,
            ),
            selection=SelectionConfig(
                correlation_threshold=0.99,
                leakage_threshold=None,
                task_type="regression",
            ),
        ))
        result = eng.fit_transform(X, y)
        assert result.isna().sum().sum() == 0
        assert len(result.columns) > 0

    def test_exposed_sub_engineers(
        self, df_mixed: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = df_mixed
        eng = AutoFeatureEngineer(AutoConfig(
            missing=MissingConfig(),
            encoding=EncodingConfig(target_encode=True),
        ))
        eng.fit(X, y)
        assert eng.missing_engineer_ is not None
        assert eng.encoding_engineer_ is not None
        assert eng.transformations_engineer_ is None
        assert eng.selection_engineer_ is None

    def test_feature_names_out(
        self, df_mixed: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        X, y = df_mixed
        eng = AutoFeatureEngineer(AutoConfig(
            missing=MissingConfig(),
        ))
        eng.fit(X, y)
        assert isinstance(eng.feature_names_out_, list)
        assert len(eng.feature_names_out_) > 0

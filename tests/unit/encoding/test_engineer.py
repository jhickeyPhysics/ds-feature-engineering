import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from ds_feature_engineering.encoding.config import EncodingConfig
from ds_feature_engineering.encoding.engineer import CategoricalEncoder


@pytest.fixture()
def df_categorical() -> pd.DataFrame:
    """DataFrame with categorical columns for encoding tests."""
    return pd.DataFrame(
        {
            "color": ["red", "blue", "red", "green", "blue", "red",
                       "green", "blue", "red", "green"],
            "size": ["S", "M", "L", "S", "M", "L", "S", "M", "L", "S"],
            "value": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0,
                      70.0, 80.0, 90.0, 100.0],
        }
    )


@pytest.fixture()
def y_regression() -> pd.Series:
    return pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])


@pytest.fixture()
def y_binary() -> pd.Series:
    return pd.Series([0, 1, 0, 1, 1, 0, 1, 0, 1, 0])


class TestTargetEncoding:
    """Tests for smoothed target encoding with cross-fold leakage prevention."""

    def test_target_columns_created(
        self, df_categorical: pd.DataFrame, y_regression: pd.Series
    ) -> None:
        enc = CategoricalEncoder(EncodingConfig(
            target_encode=True, frequency_encode=False,
        ))
        result = enc.fit_transform(df_categorical, y_regression)
        assert "color_target" in result.columns
        assert "size_target" in result.columns

    def test_target_encoding_values_numeric(
        self, df_categorical: pd.DataFrame, y_regression: pd.Series
    ) -> None:
        enc = CategoricalEncoder(EncodingConfig(
            target_encode=True, frequency_encode=False,
        ))
        result = enc.fit_transform(df_categorical, y_regression)
        assert result["color_target"].dtype == float

    def test_smoothing_pulls_toward_global_mean(self) -> None:
        # Single-sample category should be heavily smoothed
        df = pd.DataFrame({"cat": ["a"] * 100 + ["b"]})
        y = pd.Series([1.0] * 100 + [100.0])
        global_mean = y.mean()

        enc = CategoricalEncoder(EncodingConfig(
            target_encode=True, frequency_encode=False,
            target_encode_smoothing=50.0,
        ))
        enc.fit(df, y)

        # For test data, "b" should be pulled toward global mean
        test = pd.DataFrame({"cat": ["b"]})
        result = enc.transform(test)
        b_encoded = result["cat_target"].iloc[0]
        # Should be between 100 (raw mean) and global_mean
        assert b_encoded < 100.0
        assert b_encoded > global_mean

    def test_cross_fold_produces_valid_output(
        self, df_categorical: pd.DataFrame, y_regression: pd.Series
    ) -> None:
        enc = CategoricalEncoder(EncodingConfig(
            target_encode=True, frequency_encode=False,
        ))
        # fit_transform uses cross-fold encoding (no leakage)
        train_result = enc.fit_transform(df_categorical, y_regression)
        assert "color_target" in train_result.columns
        assert not train_result["color_target"].isnull().any()
        # transform on new data uses global mappings
        test_result = enc.transform(df_categorical)
        assert not test_result["color_target"].isnull().any()

    def test_unseen_category_gets_global_mean(
        self, df_categorical: pd.DataFrame, y_regression: pd.Series
    ) -> None:
        enc = CategoricalEncoder(EncodingConfig(
            target_encode=True, frequency_encode=False,
        ))
        enc.fit(df_categorical, y_regression)
        test = pd.DataFrame({"color": ["purple"], "size": ["XL"], "value": [0.0]})
        result = enc.transform(test)
        assert result["color_target"].iloc[0] == pytest.approx(enc.global_mean_)

    def test_target_disabled(
        self, df_categorical: pd.DataFrame, y_regression: pd.Series
    ) -> None:
        enc = CategoricalEncoder(EncodingConfig(
            target_encode=False, frequency_encode=False,
        ))
        result = enc.fit_transform(df_categorical, y_regression)
        target_cols = [c for c in result.columns if c.endswith("_target")]
        assert target_cols == []


class TestFrequencyEncoding:
    """Tests for frequency (proportion) encoding."""

    def test_freq_columns_created(
        self, df_categorical: pd.DataFrame, y_regression: pd.Series
    ) -> None:
        enc = CategoricalEncoder(EncodingConfig(
            target_encode=False, frequency_encode=True,
        ))
        result = enc.fit_transform(df_categorical, y_regression)
        assert "color_freq" in result.columns
        assert "size_freq" in result.columns

    def test_freq_values_correct(self) -> None:
        df = pd.DataFrame({"cat": ["a", "a", "a", "b", "b", "c"]})
        y = pd.Series([1, 2, 3, 4, 5, 6])
        enc = CategoricalEncoder(EncodingConfig(
            target_encode=False, frequency_encode=True,
        ))
        result = enc.fit_transform(df, y)
        assert result["cat_freq"].iloc[0] == pytest.approx(3.0 / 6.0)
        assert result["cat_freq"].iloc[3] == pytest.approx(2.0 / 6.0)
        assert result["cat_freq"].iloc[5] == pytest.approx(1.0 / 6.0)

    def test_freq_sums_to_one(
        self, df_categorical: pd.DataFrame, y_regression: pd.Series
    ) -> None:
        enc = CategoricalEncoder(EncodingConfig(
            target_encode=False, frequency_encode=True,
        ))
        result = enc.fit_transform(df_categorical, y_regression)
        # Each row maps to its category frequency; unique freqs should sum ~1
        unique_freqs = result.drop_duplicates(subset=["color"])["color_freq"]
        assert unique_freqs.sum() == pytest.approx(1.0)

    def test_unseen_category_gets_zero(self) -> None:
        df = pd.DataFrame({"cat": ["a", "b"]})
        y = pd.Series([1, 2])
        enc = CategoricalEncoder(EncodingConfig(
            target_encode=False, frequency_encode=True,
        ))
        enc.fit(df, y)
        test = pd.DataFrame({"cat": ["c"]})
        result = enc.transform(test)
        assert result["cat_freq"].iloc[0] == 0.0

    def test_freq_disabled(
        self, df_categorical: pd.DataFrame, y_regression: pd.Series
    ) -> None:
        enc = CategoricalEncoder(EncodingConfig(
            target_encode=False, frequency_encode=False,
        ))
        result = enc.fit_transform(df_categorical, y_regression)
        freq_cols = [c for c in result.columns if c.endswith("_freq")]
        assert freq_cols == []


class TestOrdinalEncoding:
    """Tests for target-mean ordered ordinal encoding."""

    def test_ordinal_columns_created(
        self, df_categorical: pd.DataFrame, y_regression: pd.Series
    ) -> None:
        enc = CategoricalEncoder(EncodingConfig(
            target_encode=False, frequency_encode=False, ordinal_encode=True,
        ))
        result = enc.fit_transform(df_categorical, y_regression)
        assert "color_ordinal" in result.columns

    def test_ordinal_order_matches_target_mean(self) -> None:
        df = pd.DataFrame({"cat": ["a", "b", "c", "a", "b", "c"]})
        y = pd.Series([1.0, 5.0, 10.0, 2.0, 6.0, 9.0])
        # means: a=1.5, b=5.5, c=9.5
        enc = CategoricalEncoder(EncodingConfig(
            target_encode=False, frequency_encode=False, ordinal_encode=True,
        ))
        result = enc.fit_transform(df, y)
        a_val = result.loc[result["cat"] == "a", "cat_ordinal"].iloc[0]
        b_val = result.loc[result["cat"] == "b", "cat_ordinal"].iloc[0]
        c_val = result.loc[result["cat"] == "c", "cat_ordinal"].iloc[0]
        assert a_val < b_val < c_val

    def test_unseen_category_gets_minus_one(self) -> None:
        df = pd.DataFrame({"cat": ["a", "b"]})
        y = pd.Series([1, 2])
        enc = CategoricalEncoder(EncodingConfig(
            target_encode=False, frequency_encode=False, ordinal_encode=True,
        ))
        enc.fit(df, y)
        test = pd.DataFrame({"cat": ["c"]})
        result = enc.transform(test)
        assert result["cat_ordinal"].iloc[0] == -1


class TestLOOEncoding:
    """Tests for leave-one-out target encoding."""

    def test_loo_columns_created(
        self, df_categorical: pd.DataFrame, y_regression: pd.Series
    ) -> None:
        enc = CategoricalEncoder(EncodingConfig(
            target_encode=False, frequency_encode=False, loo_encode=True,
        ))
        result = enc.fit_transform(df_categorical, y_regression)
        assert "color_loo" in result.columns

    def test_loo_values_are_category_means(self) -> None:
        # On test data LOO uses full category stats (sum/count)
        df = pd.DataFrame({"cat": ["a", "a", "b", "b"]})
        y = pd.Series([2.0, 4.0, 10.0, 20.0])
        enc = CategoricalEncoder(EncodingConfig(
            target_encode=False, frequency_encode=False, loo_encode=True,
        ))
        enc.fit(df, y)
        test = pd.DataFrame({"cat": ["a", "b"]})
        result = enc.transform(test)
        assert result["cat_loo"].iloc[0] == pytest.approx(3.0)  # (2+4)/2
        assert result["cat_loo"].iloc[1] == pytest.approx(15.0)  # (10+20)/2


class TestWoEEncoding:
    """Tests for Weight of Evidence encoding."""

    def test_woe_columns_created(
        self, df_categorical: pd.DataFrame, y_binary: pd.Series
    ) -> None:
        enc = CategoricalEncoder(EncodingConfig(
            target_encode=False, frequency_encode=False, woe_encode=True,
        ))
        result = enc.fit_transform(df_categorical, y_binary)
        assert "color_woe" in result.columns

    def test_woe_values_are_float(
        self, df_categorical: pd.DataFrame, y_binary: pd.Series
    ) -> None:
        enc = CategoricalEncoder(EncodingConfig(
            target_encode=False, frequency_encode=False, woe_encode=True,
        ))
        result = enc.fit_transform(df_categorical, y_binary)
        assert result["color_woe"].dtype == float

    def test_woe_rejects_multiclass(self, df_categorical: pd.DataFrame) -> None:
        y_multi = pd.Series([0, 1, 2, 0, 1, 2, 0, 1, 2, 0])
        enc = CategoricalEncoder(EncodingConfig(
            target_encode=False, frequency_encode=False, woe_encode=True,
        ))
        with pytest.raises(ValueError, match="binary target"):
            enc.fit(df_categorical, y_multi)

    def test_woe_disabled(
        self, df_categorical: pd.DataFrame, y_binary: pd.Series
    ) -> None:
        enc = CategoricalEncoder(EncodingConfig(
            target_encode=False, frequency_encode=False, woe_encode=False,
        ))
        result = enc.fit_transform(df_categorical, y_binary)
        woe_cols = [c for c in result.columns if c.endswith("_woe")]
        assert woe_cols == []


class TestColumnSelection:
    """Tests for column selection."""

    def test_specific_columns(
        self, df_categorical: pd.DataFrame, y_regression: pd.Series
    ) -> None:
        enc = CategoricalEncoder(EncodingConfig(
            target_encode=False, frequency_encode=True,
            columns=["color"],
        ))
        result = enc.fit_transform(df_categorical, y_regression)
        assert "color_freq" in result.columns
        assert "size_freq" not in result.columns

    def test_missing_column_raises(self) -> None:
        df = pd.DataFrame({"cat": ["a"]})
        enc = CategoricalEncoder(EncodingConfig(columns=["nonexistent"]))
        with pytest.raises(ValueError, match="Columns not found"):
            enc.fit(df, pd.Series([1]))

    def test_numeric_columns_auto_excluded(self) -> None:
        df = pd.DataFrame({"num": [1.0, 2.0], "cat": ["a", "b"]})
        y = pd.Series([1, 2])
        enc = CategoricalEncoder(EncodingConfig(
            target_encode=False, frequency_encode=True,
        ))
        result = enc.fit_transform(df, y)
        assert "cat_freq" in result.columns
        assert "num_freq" not in result.columns


class TestTargetRequired:
    """Tests that y is required for target-dependent encodings."""

    def test_target_encode_requires_y(self, df_categorical: pd.DataFrame) -> None:
        enc = CategoricalEncoder(EncodingConfig(target_encode=True))
        with pytest.raises(ValueError, match="y is required"):
            enc.fit(df_categorical)

    def test_frequency_only_no_y_needed(self, df_categorical: pd.DataFrame) -> None:
        enc = CategoricalEncoder(EncodingConfig(
            target_encode=False, frequency_encode=True,
        ))
        # Should not raise
        result = enc.fit_transform(df_categorical)
        assert "color_freq" in result.columns


class TestTransformOnNewData:
    """Tests for correct behaviour on unseen test data."""

    def test_test_data_uses_global_mappings(
        self, df_categorical: pd.DataFrame, y_regression: pd.Series
    ) -> None:
        enc = CategoricalEncoder(EncodingConfig(
            target_encode=True, frequency_encode=False,
        ))
        enc.fit(df_categorical, y_regression)
        result = enc.transform(df_categorical)
        assert "color_target" in result.columns
        assert not result["color_target"].isnull().any()

    def test_transform_without_fit_raises(self) -> None:
        enc = CategoricalEncoder()
        with pytest.raises(Exception):
            enc.transform(pd.DataFrame({"cat": ["a"]}))


class TestSklearnCompatibility:
    """Tests for scikit-learn API compatibility."""

    def test_clone(self) -> None:
        enc = CategoricalEncoder(EncodingConfig(
            target_encode_smoothing=20.0,
        ))
        cloned = clone(enc)
        assert cloned.config.target_encode_smoothing == 20.0

    def test_pipeline_integration(
        self, df_categorical: pd.DataFrame, y_regression: pd.Series
    ) -> None:
        pipe = Pipeline([("encode", CategoricalEncoder())])
        result = pipe.fit_transform(df_categorical, y_regression)
        assert isinstance(result, pd.DataFrame)

    def test_invalid_input_type(self) -> None:
        enc = CategoricalEncoder()
        with pytest.raises(TypeError, match="Expected pandas DataFrame"):
            enc.fit([["a", "b"]], pd.Series([1]))


class TestEdgeCases:
    """Edge case tests."""

    def test_no_categorical_columns(self) -> None:
        df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
        y = pd.Series([1, 2])
        enc = CategoricalEncoder()
        result = enc.fit_transform(df, y)
        assert list(result.columns) == ["a", "b"]

    def test_single_category(self) -> None:
        df = pd.DataFrame({"cat": ["a", "a", "a"]})
        y = pd.Series([1.0, 2.0, 3.0])
        enc = CategoricalEncoder(EncodingConfig(
            target_encode=True, frequency_encode=True,
        ))
        result = enc.fit_transform(df, y)
        assert "cat_target" in result.columns
        assert (result["cat_freq"] == 1.0).all()

    def test_all_encodings_together(
        self, df_categorical: pd.DataFrame, y_binary: pd.Series
    ) -> None:
        enc = CategoricalEncoder(EncodingConfig(
            target_encode=True,
            frequency_encode=True,
            ordinal_encode=True,
            loo_encode=True,
            woe_encode=True,
        ))
        result = enc.fit_transform(df_categorical, y_binary)
        for suffix in ["_target", "_freq", "_ordinal", "_loo", "_woe"]:
            cols = [c for c in result.columns if c.endswith(suffix)]
            assert len(cols) >= 2, f"Expected columns with suffix {suffix}"

    def test_originals_preserved(
        self, df_categorical: pd.DataFrame, y_regression: pd.Series
    ) -> None:
        enc = CategoricalEncoder()
        result = enc.fit_transform(df_categorical, y_regression)
        for col in df_categorical.columns:
            pd.testing.assert_series_equal(result[col], df_categorical[col])

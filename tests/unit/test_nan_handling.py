"""Tests for NaN handling in categorical and group-by columns."""
from __future__ import annotations

import pandas as pd
import pytest

from ds_feature_engineering.aggregations.config import AggregationConfig
from ds_feature_engineering.aggregations.engineer import AggregationEngineer
from ds_feature_engineering.encoding.config import EncodingConfig
from ds_feature_engineering.encoding.engineer import CategoricalEncoder


class TestEncodingNaNCategories:
    """NaN values in categorical columns should be treated as a category, not dropped."""

    def test_nan_category_gets_target_encoding(self) -> None:
        df = pd.DataFrame({"cat": ["a", "a", None, None], "num": [1, 2, 3, 4]})
        y = pd.Series([1.0, 1.0, 0.0, 0.0])

        enc = CategoricalEncoder(EncodingConfig(target_encode=True, frequency_encode=False))
        out = enc.fit_transform(df, y)

        # NaN rows should get an encoding (not NaN)
        assert not out["cat_target"].isna().any()

    def test_nan_category_gets_frequency_encoding(self) -> None:
        df = pd.DataFrame({"cat": ["a", "a", None, None]})
        y = pd.Series([1, 0, 1, 0])

        enc = CategoricalEncoder(EncodingConfig(target_encode=False, frequency_encode=True))
        out = enc.fit_transform(df, y)

        # NaN rows should have frequency 0.5 (2 out of 4)
        assert out["cat_freq"].iloc[2] == pytest.approx(0.5)
        assert out["cat_freq"].iloc[3] == pytest.approx(0.5)

    def test_nan_in_test_data_matches_sentinel(self) -> None:
        train = pd.DataFrame({"cat": ["a", "a", None, None]})
        y = pd.Series([1.0, 1.0, 0.0, 0.0])

        test = pd.DataFrame({"cat": ["a", None]})

        enc = CategoricalEncoder(EncodingConfig(target_encode=True, frequency_encode=False))
        enc.fit(train, y)
        out = enc.transform(test)

        # NaN in test data should map to the same encoding as NaN in train
        assert not out["cat_target"].isna().any()


class TestAggregationNaNGroupBy:
    """NaN values in group-by columns should not cause rows to be dropped."""

    def test_nan_group_by_gets_aggregation_features(self) -> None:
        df = pd.DataFrame({
            "grp": ["a", "a", None, None],
            "val": [10.0, 20.0, 30.0, 40.0],
        })

        eng = AggregationEngineer(AggregationConfig(
            group_by_columns=["grp"],
            agg_functions=["mean"],
            add_group_deviation=False,
            add_group_ratio=False,
        ))
        out = eng.fit_transform(df)

        # NaN group rows should get a group mean of 35.0, not NaN
        assert out["val_mean_by_grp"].iloc[2] == pytest.approx(35.0)
        assert out["val_mean_by_grp"].iloc[3] == pytest.approx(35.0)

    def test_nan_group_by_in_test_data(self) -> None:
        train = pd.DataFrame({
            "grp": ["a", "a", None, None],
            "val": [10.0, 20.0, 30.0, 40.0],
        })
        test = pd.DataFrame({
            "grp": [None, "a"],
            "val": [50.0, 60.0],
        })

        eng = AggregationEngineer(AggregationConfig(
            group_by_columns=["grp"],
            agg_functions=["mean"],
            add_group_deviation=False,
            add_group_ratio=False,
        ))
        eng.fit(train)
        out = eng.transform(test)

        # NaN group in test should map to train's NaN group mean (35.0)
        assert out["val_mean_by_grp"].iloc[0] == pytest.approx(35.0)

"""Regression tests for categorical encoding feature engineering."""
from __future__ import annotations

import pandas as pd
import pytest

from ds_feature_engineering.encoding.config import EncodingConfig
from ds_feature_engineering.encoding.engineer import CategoricalEncoder


class TestEncodingRegressionOutputShape:
    """Lock in output column counts for a fixed input."""

    def test_target_and_frequency_columns(self) -> None:
        df = pd.DataFrame({"cat": ["a", "b", "a", "b"], "num": [1, 2, 3, 4]})
        y = pd.Series([0, 1, 1, 0])
        enc = CategoricalEncoder(EncodingConfig(target_encode=True, frequency_encode=True))
        out = enc.fit_transform(df, y)

        assert "cat_target" in out.columns
        assert "cat_freq" in out.columns
        # num is numeric, should not be encoded
        assert "num_target" not in out.columns


class TestEncodingRegressionValues:
    """Lock in specific output values."""

    def test_frequency_encoding_values(self) -> None:
        df = pd.DataFrame({"cat": ["a", "a", "a", "b"]})
        y = pd.Series([1, 0, 1, 0])
        enc = CategoricalEncoder(
            EncodingConfig(target_encode=False, frequency_encode=True)
        )
        out = enc.fit_transform(df, y)

        assert out["cat_freq"].iloc[0] == pytest.approx(0.75)
        assert out["cat_freq"].iloc[3] == pytest.approx(0.25)

    def test_unseen_category_gets_global_mean(self) -> None:
        train = pd.DataFrame({"cat": ["a", "b", "a", "b"]})
        y = pd.Series([1.0, 0.0, 1.0, 0.0])
        test = pd.DataFrame({"cat": ["z"]})

        enc = CategoricalEncoder(
            EncodingConfig(target_encode=True, frequency_encode=False)
        )
        enc.fit(train, y)
        out = enc.transform(test)

        assert out["cat_target"].iloc[0] == pytest.approx(0.5)

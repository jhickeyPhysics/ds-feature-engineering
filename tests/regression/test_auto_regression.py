"""Regression tests for the auto feature engineering pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ds_feature_engineering.auto import AutoConfig, AutoFeatureEngineer
from ds_feature_engineering.missing.config import MissingConfig
from ds_feature_engineering.transformations.config import TransformationConfig


class TestAutoRegressionOutputShape:
    """Lock in output shapes for known pipeline configurations."""

    def test_missing_only_output_shape(self) -> None:
        df = pd.DataFrame({
            "a": [1.0, np.nan, 3.0, 4.0],
            "b": [np.nan, 2.0, 3.0, 4.0],
        })
        y = pd.Series([1.0, 2.0, 3.0, 4.0])

        eng = AutoFeatureEngineer(AutoConfig(missing=MissingConfig()))
        out = eng.fit_transform(df, y)

        assert out.shape[0] == 4
        assert "a_missing" in out.columns
        assert "b_missing" in out.columns
        assert out.isna().sum().sum() == 0

    def test_missing_plus_transforms_output_shape(self) -> None:
        df = pd.DataFrame({
            "a": [1.0, np.nan, 3.0, 4.0],
            "b": [5.0, 6.0, 7.0, 8.0],
        })
        y = pd.Series([1.0, 2.0, 3.0, 4.0])

        eng = AutoFeatureEngineer(AutoConfig(
            missing=MissingConfig(),
            transformations=TransformationConfig(log_transform=True),
        ))
        out = eng.fit_transform(df, y)

        assert out.shape[0] == 4
        assert "a_log" in out.columns
        assert "b_log" in out.columns


class TestAutoRegressionConsistency:
    """Verify fit+transform produces same result as fit_transform for non-OOF."""

    def test_transform_matches_fit_transform(self) -> None:
        df = pd.DataFrame({
            "a": [1.0, np.nan, 3.0, 4.0],
            "b": [5.0, 6.0, np.nan, 8.0],
        })
        y = pd.Series([1.0, 2.0, 3.0, 4.0])

        cfg = AutoConfig(
            missing=MissingConfig(),
            transformations=TransformationConfig(log_transform=True),
        )

        eng1 = AutoFeatureEngineer(cfg)
        out_ft = eng1.fit_transform(df, y)

        eng2 = AutoFeatureEngineer(cfg)
        eng2.fit(df, y)
        out_t = eng2.transform(df)

        pd.testing.assert_frame_equal(out_ft, out_t)

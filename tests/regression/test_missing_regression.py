"""Regression tests for missing value feature engineering.

Lock in expected output shapes and values for known inputs to catch
silent behavioural changes during refactoring.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ds_feature_engineering.missing.config import MissingConfig
from ds_feature_engineering.missing.engineer import MissingValueEngineer


class TestMissingRegressionOutputShape:
    """Lock in output column counts for a fixed input."""

    def test_default_config_output_columns(self) -> None:
        df = pd.DataFrame({
            "a": [1.0, np.nan, 3.0, 4.0, np.nan],
            "b": [np.nan, 2.0, 3.0, 4.0, 5.0],
            "c": [1.0, 2.0, 3.0, 4.0, 5.0],
        })
        eng = MissingValueEngineer(MissingConfig())
        out = eng.fit_transform(df)

        # Original 3 + 2 indicators (a, b) + 1 missing_count = 6
        assert list(out.columns) == ["a", "b", "c", "a_missing", "b_missing", "missing_count"]

    def test_no_missing_produces_no_extra_columns(self) -> None:
        df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
        eng = MissingValueEngineer(MissingConfig())
        out = eng.fit_transform(df)

        assert list(out.columns) == ["a", "b"]


class TestMissingRegressionValues:
    """Lock in specific output values for a fixed input."""

    def test_median_imputation_values(self) -> None:
        df = pd.DataFrame({"x": [1.0, np.nan, 3.0, 5.0, 7.0]})
        eng = MissingValueEngineer(MissingConfig(imputation_strategy="median"))
        out = eng.fit_transform(df)

        # Median of [1, 3, 5, 7] = 4.0
        assert out["x"].iloc[1] == 4.0
        assert out["x_missing"].iloc[1] == 1
        assert out["x_missing"].iloc[0] == 0

    def test_constant_imputation_values(self) -> None:
        df = pd.DataFrame({"x": [1.0, np.nan]})
        eng = MissingValueEngineer(
            MissingConfig(imputation_strategy="constant", fill_value=-999)
        )
        out = eng.fit_transform(df)
        assert out["x"].iloc[1] == -999

    def test_transform_uses_train_statistics(self) -> None:
        train = pd.DataFrame({"x": [2.0, np.nan, 6.0]})
        test = pd.DataFrame({"x": [np.nan]})

        eng = MissingValueEngineer(MissingConfig(imputation_strategy="median"))
        eng.fit(train)
        out = eng.transform(test)

        # Median of [2, 6] = 4.0
        assert out["x"].iloc[0] == 4.0

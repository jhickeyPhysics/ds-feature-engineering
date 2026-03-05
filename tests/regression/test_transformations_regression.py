"""Regression tests for numerical transformations."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ds_feature_engineering.transformations.config import TransformationConfig
from ds_feature_engineering.transformations.engineer import NumericalTransformer


class TestTransformationRegressionValues:
    """Lock in specific output values for known inputs."""

    def test_log_transform_values(self) -> None:
        df = pd.DataFrame({"x": [0.0, 1.0, 99.0]})
        t = NumericalTransformer(TransformationConfig(log_transform=True))
        out = t.fit_transform(df)

        assert out["x_log"].iloc[0] == pytest.approx(np.log1p(0.0))
        assert out["x_log"].iloc[1] == pytest.approx(np.log1p(1.0))
        assert out["x_log"].iloc[2] == pytest.approx(np.log1p(99.0))

    def test_originals_preserved(self) -> None:
        df = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
        t = NumericalTransformer(TransformationConfig(log_transform=True))
        out = t.fit_transform(df)

        pd.testing.assert_series_equal(out["x"], df["x"])

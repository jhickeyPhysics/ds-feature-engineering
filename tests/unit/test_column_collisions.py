"""Tests for column name collision warnings."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ds_feature_engineering.missing.config import MissingConfig
from ds_feature_engineering.missing.engineer import MissingValueEngineer
from ds_feature_engineering.transformations.config import TransformationConfig
from ds_feature_engineering.transformations.engineer import NumericalTransformer


class TestColumnCollisionWarnings:
    """Engineers should warn when generated column names collide with existing ones."""

    def test_missing_indicator_collision_warns(self) -> None:
        df = pd.DataFrame({
            "a": [1.0, np.nan, 3.0],
            "a_missing": [0.0, 0.0, 0.0],  # Pre-existing column
        })
        eng = MissingValueEngineer(MissingConfig())
        eng.fit(df)

        with pytest.warns(UserWarning, match="collide with existing columns"):
            eng.transform(df)

    def test_transformation_collision_warns(self) -> None:
        df = pd.DataFrame({
            "x": [1.0, 2.0, 3.0],
            "x_log": [0.0, 0.0, 0.0],  # Pre-existing column
        })
        eng = NumericalTransformer(TransformationConfig(log_transform=True))
        eng.fit(df)

        with pytest.warns(UserWarning, match="collide with existing columns"):
            eng.transform(df)

    def test_no_collision_no_warning(self, recwarn: pytest.WarningsChecker) -> None:
        df = pd.DataFrame({
            "a": [1.0, np.nan, 3.0],
            "b": [4.0, 5.0, 6.0],
        })
        eng = MissingValueEngineer(MissingConfig())
        eng.fit(df)
        eng.transform(df)

        collision_warnings = [
            w for w in recwarn if "collide with existing columns" in str(w.message)
        ]
        assert len(collision_warnings) == 0

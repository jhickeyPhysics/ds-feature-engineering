"""Tests that all engineers raise NotFittedError when transform is called before fit."""
from __future__ import annotations

import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import Ridge

from ds_feature_engineering.aggregations.config import AggregationConfig
from ds_feature_engineering.aggregations.engineer import AggregationEngineer
from ds_feature_engineering.auto import AutoConfig, AutoFeatureEngineer
from ds_feature_engineering.encoding.engineer import CategoricalEncoder
from ds_feature_engineering.interactions.engineer import InteractionEngineer
from ds_feature_engineering.missing.engineer import MissingValueEngineer
from ds_feature_engineering.oof.config import OOFConfig
from ds_feature_engineering.oof.engineer import OOFEngineer
from ds_feature_engineering.selection.config import SelectionConfig
from ds_feature_engineering.selection.engineer import FeatureSelector
from ds_feature_engineering.transformations.engineer import NumericalTransformer


@pytest.fixture()
def sample_df() -> pd.DataFrame:
    return pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})


class TestNotFittedError:
    """Every engineer must raise NotFittedError before fit."""

    def test_missing_value_engineer(self, sample_df: pd.DataFrame) -> None:
        with pytest.raises(NotFittedError):
            MissingValueEngineer().transform(sample_df)

    def test_categorical_encoder(self, sample_df: pd.DataFrame) -> None:
        with pytest.raises(NotFittedError):
            CategoricalEncoder().transform(sample_df)

    def test_numerical_transformer(self, sample_df: pd.DataFrame) -> None:
        with pytest.raises(NotFittedError):
            NumericalTransformer().transform(sample_df)

    def test_aggregation_engineer(self, sample_df: pd.DataFrame) -> None:
        with pytest.raises(NotFittedError):
            AggregationEngineer(AggregationConfig(group_by_columns=["a"])).transform(sample_df)

    def test_interaction_engineer(self, sample_df: pd.DataFrame) -> None:
        with pytest.raises(NotFittedError):
            InteractionEngineer().transform(sample_df)

    def test_oof_engineer(self, sample_df: pd.DataFrame) -> None:
        with pytest.raises(NotFittedError):
            OOFEngineer(OOFConfig(
                estimators={"ridge": Ridge()}, task_type="regression",
            )).transform(sample_df)

    def test_feature_selector(self, sample_df: pd.DataFrame) -> None:
        with pytest.raises(NotFittedError):
            FeatureSelector(SelectionConfig(task_type="regression")).transform(sample_df)

    def test_auto_feature_engineer(self, sample_df: pd.DataFrame) -> None:
        with pytest.raises(NotFittedError):
            AutoFeatureEngineer(AutoConfig()).transform(sample_df)

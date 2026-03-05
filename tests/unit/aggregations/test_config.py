import pytest
from pydantic import ValidationError

from ds_feature_engineering.aggregations.config import AggregationConfig


class TestAggregationConfig:
    """Unit tests for AggregationConfig validation and defaults."""

    def test_default_values(self) -> None:
        cfg = AggregationConfig(group_by_columns=["a"])
        assert cfg.group_by_columns == ["a"]
        assert cfg.numeric_columns is None
        assert cfg.agg_functions == ["mean", "std", "min", "max", "median"]
        assert cfg.add_group_deviation is True
        assert cfg.add_group_zscore is False
        assert cfg.add_group_ratio is True
        assert cfg.add_group_rank is False
        assert cfg.add_group_nunique is False

    def test_custom_values(self) -> None:
        cfg = AggregationConfig(
            group_by_columns=["x", "y"],
            numeric_columns=["val"],
            agg_functions=["mean", "sum"],
            add_group_deviation=False,
            add_group_rank=True,
        )
        assert cfg.group_by_columns == ["x", "y"]
        assert cfg.numeric_columns == ["val"]
        assert cfg.agg_functions == ["mean", "sum"]
        assert cfg.add_group_deviation is False
        assert cfg.add_group_rank is True

    def test_invalid_agg_function(self) -> None:
        with pytest.raises(ValidationError):
            AggregationConfig(
                group_by_columns=["a"],
                agg_functions=["mean", "invalid"],
            )

    def test_group_by_required(self) -> None:
        with pytest.raises(ValidationError):
            AggregationConfig()

import pytest
from pydantic import ValidationError

from ds_feature_engineering.interactions.config import InteractionConfig


class TestInteractionConfig:
    """Unit tests for InteractionConfig validation and defaults."""

    def test_default_values(self) -> None:
        cfg = InteractionConfig()
        assert cfg.operations == ["multiply", "divide", "subtract"]
        assert cfg.add_ratio_to_sum is False
        assert cfg.columns is None
        assert cfg.column_pairs is None
        assert cfg.max_pairs == 50

    def test_custom_values(self) -> None:
        cfg = InteractionConfig(
            operations=["add", "multiply"],
            add_ratio_to_sum=True,
            columns=["a", "b"],
            max_pairs=10,
        )
        assert cfg.operations == ["add", "multiply"]
        assert cfg.add_ratio_to_sum is True
        assert cfg.columns == ["a", "b"]
        assert cfg.max_pairs == 10

    def test_invalid_operation(self) -> None:
        with pytest.raises(ValidationError):
            InteractionConfig(operations=["invalid"])

    def test_max_pairs_minimum(self) -> None:
        with pytest.raises(ValidationError):
            InteractionConfig(max_pairs=0)

    def test_explicit_column_pairs(self) -> None:
        cfg = InteractionConfig(column_pairs=[("a", "b"), ("c", "d")])
        assert cfg.column_pairs == [("a", "b"), ("c", "d")]

    def test_max_pairs_none_allowed(self) -> None:
        cfg = InteractionConfig(max_pairs=None)
        assert cfg.max_pairs is None

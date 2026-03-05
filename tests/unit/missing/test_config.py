import pytest
from pydantic import ValidationError

from ds_feature_engineering.missing.config import MissingConfig


class TestMissingConfig:
    """Unit tests for MissingConfig validation and defaults."""

    def test_default_values(self) -> None:
        config = MissingConfig()
        assert config.add_indicators is True
        assert config.add_row_missing_count is True
        assert config.add_pattern_features is False
        assert config.imputation_strategy == "median"
        assert config.fill_value == -999
        assert config.indicator_threshold == 0.01

    def test_custom_values(self) -> None:
        config = MissingConfig(
            add_indicators=False,
            imputation_strategy="constant",
            fill_value=-1,
            indicator_threshold=0.05,
        )
        assert config.add_indicators is False
        assert config.imputation_strategy == "constant"
        assert config.fill_value == -1
        assert config.indicator_threshold == 0.05

    def test_invalid_strategy_rejected(self) -> None:
        with pytest.raises(ValidationError):
            MissingConfig(imputation_strategy="invalid")

    def test_threshold_out_of_range(self) -> None:
        with pytest.raises(ValidationError):
            MissingConfig(indicator_threshold=1.5)

        with pytest.raises(ValidationError):
            MissingConfig(indicator_threshold=-0.1)

    def test_none_imputation_strategy(self) -> None:
        config = MissingConfig(imputation_strategy=None)
        assert config.imputation_strategy is None

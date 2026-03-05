import pytest
from pydantic import ValidationError

from ds_feature_engineering.encoding.config import EncodingConfig


class TestEncodingConfig:
    """Unit tests for EncodingConfig validation and defaults."""

    def test_default_values(self) -> None:
        cfg = EncodingConfig()
        assert cfg.target_encode is True
        assert cfg.target_encode_smoothing == 10.0
        assert cfg.frequency_encode is True
        assert cfg.ordinal_encode is False
        assert cfg.loo_encode is False
        assert cfg.woe_encode is False
        assert cfg.n_folds == 5
        assert cfg.min_samples_leaf == 1
        assert cfg.columns is None

    def test_custom_values(self) -> None:
        cfg = EncodingConfig(
            target_encode=False,
            frequency_encode=False,
            ordinal_encode=True,
            n_folds=10,
            columns=["a", "b"],
        )
        assert cfg.target_encode is False
        assert cfg.ordinal_encode is True
        assert cfg.n_folds == 10
        assert cfg.columns == ["a", "b"]

    def test_smoothing_must_be_non_negative(self) -> None:
        with pytest.raises(ValidationError):
            EncodingConfig(target_encode_smoothing=-1.0)

    def test_n_folds_range(self) -> None:
        with pytest.raises(ValidationError):
            EncodingConfig(n_folds=1)
        with pytest.raises(ValidationError):
            EncodingConfig(n_folds=21)

    def test_min_samples_leaf_minimum(self) -> None:
        with pytest.raises(ValidationError):
            EncodingConfig(min_samples_leaf=0)

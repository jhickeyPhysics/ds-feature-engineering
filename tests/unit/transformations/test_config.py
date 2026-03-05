import pytest
from pydantic import ValidationError

from ds_feature_engineering.transformations.config import (
    BinningConfig,
    PolynomialConfig,
    TransformationConfig,
)


class TestTransformationConfig:
    """Unit tests for TransformationConfig validation and defaults."""

    def test_default_values(self) -> None:
        cfg = TransformationConfig()
        assert cfg.log_transform is True
        assert cfg.power_transform is None
        assert cfg.quantile_transform is False
        assert cfg.winsorize is False
        assert cfg.winsorize_limits == (0.01, 0.99)
        assert cfg.binning is None
        assert cfg.polynomial is None
        assert cfg.columns is None

    def test_custom_values(self) -> None:
        cfg = TransformationConfig(
            log_transform=False,
            power_transform="box-cox",
            quantile_transform=True,
            winsorize=True,
            winsorize_limits=(0.05, 0.95),
            columns=["a", "b"],
        )
        assert cfg.power_transform == "box-cox"
        assert cfg.winsorize_limits == (0.05, 0.95)
        assert cfg.columns == ["a", "b"]

    def test_invalid_power_transform(self) -> None:
        with pytest.raises(ValidationError):
            TransformationConfig(power_transform="invalid")


class TestBinningConfig:
    def test_defaults(self) -> None:
        cfg = BinningConfig()
        assert cfg.n_bins == 10
        assert cfg.strategy == "quantile"

    def test_min_bins(self) -> None:
        with pytest.raises(ValidationError):
            BinningConfig(n_bins=1)

    def test_invalid_strategy(self) -> None:
        with pytest.raises(ValidationError):
            BinningConfig(strategy="invalid")


class TestPolynomialConfig:
    def test_defaults(self) -> None:
        cfg = PolynomialConfig()
        assert cfg.degree == 2
        assert cfg.interaction_only is True

    def test_max_degree(self) -> None:
        with pytest.raises(ValidationError):
            PolynomialConfig(degree=5)

    def test_min_degree(self) -> None:
        with pytest.raises(ValidationError):
            PolynomialConfig(degree=1)

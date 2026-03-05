import pytest
from pydantic import ValidationError
from sklearn.linear_model import LogisticRegression, Ridge

from ds_feature_engineering.oof.config import OOFConfig, PseudoLabelConfig


class TestOOFConfig:
    """Unit tests for OOFConfig validation and defaults."""

    def test_default_values(self) -> None:
        cfg = OOFConfig(estimators={"r": Ridge()}, task_type="regression")
        assert cfg.n_folds == 5
        assert cfg.random_state == 42
        assert "r" in cfg.estimators

    def test_custom_values(self) -> None:
        cfg = OOFConfig(
            estimators={"a": Ridge(), "b": Ridge()},
            task_type="binary_classification",
            n_folds=10,
            random_state=0,
        )
        assert cfg.n_folds == 10
        assert len(cfg.estimators) == 2

    def test_n_folds_range(self) -> None:
        with pytest.raises(ValidationError):
            OOFConfig(estimators={"r": Ridge()}, task_type="regression", n_folds=1)
        with pytest.raises(ValidationError):
            OOFConfig(estimators={"r": Ridge()}, task_type="regression", n_folds=21)

    def test_invalid_task_type(self) -> None:
        with pytest.raises(ValidationError):
            OOFConfig(estimators={"r": Ridge()}, task_type="multiclass")


class TestPseudoLabelConfig:
    """Unit tests for PseudoLabelConfig."""

    def test_default_values(self) -> None:
        cfg = PseudoLabelConfig(
            estimator=LogisticRegression(), task_type="binary_classification",
        )
        assert cfg.confidence_threshold == 0.95
        assert cfg.n_folds == 5

    def test_threshold_range(self) -> None:
        with pytest.raises(ValidationError):
            PseudoLabelConfig(
                estimator=Ridge(), task_type="regression",
                confidence_threshold=1.5,
            )
        with pytest.raises(ValidationError):
            PseudoLabelConfig(
                estimator=Ridge(), task_type="regression",
                confidence_threshold=-0.1,
            )

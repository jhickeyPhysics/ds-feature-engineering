import pytest
from pydantic import ValidationError
from sklearn.ensemble import RandomForestRegressor

from ds_feature_engineering.selection.config import SelectionConfig


class TestSelectionConfig:
    """Unit tests for SelectionConfig validation and defaults."""

    def test_default_values(self) -> None:
        cfg = SelectionConfig(task_type="regression")
        assert cfg.correlation_threshold == 0.95
        assert cfg.importance_estimator is None
        assert cfg.importance_threshold == 0.01
        assert cfg.null_importance is False
        assert cfg.null_importance_rounds == 80
        assert cfg.null_importance_percentile == 75.0
        assert cfg.mutual_information is False
        assert cfg.mi_threshold == 0.01
        assert cfg.adversarial_validation is False
        assert cfg.drift_threshold == 0.1
        assert cfg.leakage_threshold == 0.99
        assert cfg.random_state == 42

    def test_custom_values(self) -> None:
        cfg = SelectionConfig(
            correlation_threshold=0.8,
            importance_estimator=RandomForestRegressor(),
            null_importance=True,
            null_importance_rounds=50,
            mutual_information=True,
            mi_threshold=0.05,
            adversarial_validation=True,
            task_type="binary_classification",
        )
        assert cfg.correlation_threshold == 0.8
        assert cfg.null_importance is True
        assert cfg.mutual_information is True
        assert cfg.mi_threshold == 0.05

    def test_invalid_task_type(self) -> None:
        with pytest.raises(ValidationError):
            SelectionConfig(task_type="multiclass")

    def test_importance_threshold_range(self) -> None:
        with pytest.raises(ValidationError):
            SelectionConfig(task_type="regression", importance_threshold=1.5)

    def test_null_importance_min_rounds(self) -> None:
        with pytest.raises(ValidationError):
            SelectionConfig(task_type="regression", null_importance_rounds=2)

    def test_none_correlation_threshold(self) -> None:
        cfg = SelectionConfig(task_type="regression", correlation_threshold=None)
        assert cfg.correlation_threshold is None

    def test_none_leakage_threshold(self) -> None:
        cfg = SelectionConfig(task_type="regression", leakage_threshold=None)
        assert cfg.leakage_threshold is None

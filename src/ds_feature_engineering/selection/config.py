from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from ds_feature_engineering.types import TaskType


class SelectionConfig(BaseModel):
    """Configuration for feature selection.

    Parameters
    ----------
    correlation_threshold : float or None
        Remove one of each pair of features with absolute Pearson
        correlation above this value. ``None`` disables.
    importance_estimator : Any or None
        Sklearn-compatible estimator with ``feature_importances_``
        attribute. ``None`` disables importance-based selection.
    importance_threshold : float
        Minimum normalised importance to keep a feature (0–1 scale).
    null_importance : bool
        Use target permutation to identify noise features.
    null_importance_rounds : int
        Number of permutation rounds for null importance.
    null_importance_percentile : float
        Percentile of null importance distribution. Features whose
        real importance is below this percentile of their null
        distribution are removed.
    mutual_information : bool
        Use mutual information to score features and remove those
        below ``mi_threshold``.
    mi_threshold : float
        Minimum mutual information score to keep a feature. Features
        scoring below this are removed.
    adversarial_validation : bool
        Detect train/test drift via adversarial validation.
    drift_threshold : float
        Maximum allowed feature importance in the adversarial model.
        Features above this are removed.
    leakage_threshold : float or None
        Maximum absolute correlation with target. Features above
        this are flagged as leaky and removed. ``None`` disables.
    task_type : TaskType
        Task type for mutual information and null importance
        computation.
    random_state : int
        Random seed for reproducibility.

    Examples
    --------
    >>> cfg = SelectionConfig(task_type="regression")
    >>> cfg.correlation_threshold
    0.95
    """

    model_config = {"arbitrary_types_allowed": True}

    correlation_threshold: float | None = Field(
        default=0.95,
        description="Max absolute correlation between feature pairs.",
    )
    importance_estimator: Any | None = Field(
        default=None,
        description="Estimator with feature_importances_ for selection.",
    )
    importance_threshold: float = Field(
        default=0.01,
        ge=0.0,
        le=1.0,
        description="Min normalised importance to keep a feature.",
    )
    null_importance: bool = Field(
        default=False,
        description="Use target permutation for noise detection.",
    )
    null_importance_rounds: int = Field(
        default=80,
        ge=5,
        description="Permutation rounds for null importance.",
    )
    null_importance_percentile: float = Field(
        default=75.0,
        ge=0.0,
        le=100.0,
        description="Percentile threshold for null importance.",
    )
    mutual_information: bool = Field(
        default=False,
        description="Use mutual information scoring.",
    )
    mi_threshold: float = Field(
        default=0.01,
        ge=0.0,
        description="Min MI score to keep a feature.",
    )
    adversarial_validation: bool = Field(
        default=False,
        description="Detect train/test drift.",
    )
    drift_threshold: float = Field(
        default=0.1,
        ge=0.0,
        le=1.0,
        description="Max adversarial importance before removal.",
    )
    leakage_threshold: float | None = Field(
        default=0.99,
        description="Max absolute target correlation before removal.",
    )
    task_type: TaskType = Field(
        description="Task type for MI and null importance.",
    )
    random_state: int = Field(
        default=42,
        description="Random seed.",
    )

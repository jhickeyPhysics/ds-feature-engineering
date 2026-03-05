from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from ds_feature_engineering.types import TaskType


class OOFConfig(BaseModel):
    """Configuration for out-of-fold prediction feature engineering.

    Parameters
    ----------
    estimators : dict[str, Any]
        Named sklearn-compatible estimators. Each key becomes the
        suffix of the generated OOF feature column.
    n_folds : int
        Number of cross-validation folds.
    task_type : TaskType
        Task type controls whether ``predict`` (regression) or
        ``predict_proba`` (binary classification) is used.
    random_state : int
        Random seed for fold splitting reproducibility.

    Examples
    --------
    >>> from sklearn.linear_model import Ridge
    >>> cfg = OOFConfig(estimators={"ridge": Ridge()}, task_type="regression")
    >>> cfg.n_folds
    5
    """

    model_config = {"arbitrary_types_allowed": True}

    estimators: dict[str, Any] = Field(
        description="Named sklearn-compatible estimators.",
    )
    n_folds: int = Field(
        default=5,
        ge=2,
        le=20,
        description="Number of cross-validation folds.",
    )
    task_type: TaskType = Field(
        description="Task type: regression or binary_classification.",
    )
    random_state: int = Field(
        default=42,
        description="Random seed for fold splitting.",
    )


class PseudoLabelConfig(BaseModel):
    """Configuration for pseudo labelling.

    Parameters
    ----------
    estimator : Any
        An sklearn-compatible estimator used to generate pseudo labels.
    task_type : TaskType
        Task type controlling prediction method and threshold logic.
    confidence_threshold : float
        Minimum predicted probability (classification) or maximum
        prediction std across folds (regression) required to include
        a pseudo-labelled sample. For classification, rows with
        ``max(predict_proba) >= threshold`` are included. For
        regression, all rows are included when threshold is 0.
    n_folds : int
        Number of folds used to train the estimator.
    random_state : int
        Random seed for reproducibility.

    Examples
    --------
    >>> from sklearn.linear_model import LogisticRegression
    >>> cfg = PseudoLabelConfig(
    ...     estimator=LogisticRegression(),
    ...     task_type="binary_classification",
    ...     confidence_threshold=0.95,
    ... )
    >>> cfg.confidence_threshold
    0.95
    """

    model_config = {"arbitrary_types_allowed": True}

    estimator: Any = Field(
        description="Sklearn-compatible estimator for pseudo labelling.",
    )
    task_type: TaskType = Field(
        description="Task type: regression or binary_classification.",
    )
    confidence_threshold: float = Field(
        default=0.95,
        ge=0.0,
        le=1.0,
        description="Confidence threshold for including pseudo labels.",
    )
    n_folds: int = Field(
        default=5,
        ge=2,
        le=20,
        description="Number of folds for training.",
    )
    random_state: int = Field(
        default=42,
        description="Random seed for reproducibility.",
    )

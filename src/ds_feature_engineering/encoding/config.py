from __future__ import annotations

from pydantic import BaseModel, Field


class EncodingConfig(BaseModel):
    """Configuration for categorical encoding feature engineering.

    Parameters
    ----------
    target_encode : bool
        Apply smoothed target encoding using cross-fold computation
        to prevent leakage.
    target_encode_smoothing : float
        Smoothing parameter (alpha) that blends category mean with
        global mean. Higher values regularise rare categories more.
    frequency_encode : bool
        Replace categories with their training-set frequency.
    ordinal_encode : bool
        Replace categories with integers ordered by target mean.
    loo_encode : bool
        Apply leave-one-out target encoding.
    woe_encode : bool
        Apply Weight of Evidence encoding (binary classification only).
    n_folds : int
        Number of folds for cross-fold target encoding.
    min_samples_leaf : int
        Minimum number of samples a category must have to receive
        its own encoding. Categories below this threshold are mapped
        to the global mean / prior.
    columns : list[str] or None
        Specific columns to encode. ``None`` encodes all
        categorical (object / category dtype) columns.

    Examples
    --------
    >>> cfg = EncodingConfig(target_encode=True, frequency_encode=True)
    >>> cfg.target_encode_smoothing
    10.0
    """

    target_encode: bool = Field(
        default=True,
        description="Apply smoothed target encoding.",
    )
    target_encode_smoothing: float = Field(
        default=10.0,
        ge=0.0,
        description="Smoothing parameter for target encoding.",
    )
    frequency_encode: bool = Field(
        default=True,
        description="Replace categories with frequency.",
    )
    ordinal_encode: bool = Field(
        default=False,
        description="Replace categories with target-mean-ordered integers.",
    )
    loo_encode: bool = Field(
        default=False,
        description="Apply leave-one-out target encoding.",
    )
    woe_encode: bool = Field(
        default=False,
        description="Apply Weight of Evidence encoding (binary only).",
    )
    n_folds: int = Field(
        default=5,
        ge=2,
        le=20,
        description="Number of folds for cross-fold target encoding.",
    )
    min_samples_leaf: int = Field(
        default=1,
        ge=1,
        description="Min samples for a category to get its own encoding.",
    )
    columns: list[str] | None = Field(
        default=None,
        description="Columns to encode. None = all categorical columns.",
    )

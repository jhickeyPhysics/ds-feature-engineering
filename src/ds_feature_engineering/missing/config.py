from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class MissingConfig(BaseModel):
    """Configuration for missing value feature engineering.

    Parameters
    ----------
    add_indicators : bool
        Create binary indicator columns for each feature that has missing
        values above ``indicator_threshold``.
    add_row_missing_count : bool
        Add a column counting how many values are missing per row.
    add_pattern_features : bool
        Add features encoding which groups of columns share the same
        missingness pattern (columns always missing together).
    imputation_strategy : {"median", "mean", "mode", "constant"} or None
        Strategy used to fill remaining missing values after indicator
        creation. ``None`` skips imputation entirely.
    fill_value : float or str
        Sentinel value used when ``imputation_strategy`` is ``"constant"``.
    indicator_threshold : float
        Minimum fraction of missing values a column must have to receive
        an indicator feature. Columns below this threshold are ignored
        for indicator creation.

    Examples
    --------
    >>> config = MissingConfig(add_indicators=True, imputation_strategy="median")
    >>> config.add_indicators
    True
    """

    add_indicators: bool = Field(
        default=True,
        description="Create binary indicator columns for missingness.",
    )
    add_row_missing_count: bool = Field(
        default=True,
        description="Add a column counting missing values per row.",
    )
    add_pattern_features: bool = Field(
        default=False,
        description="Add features for correlated missingness patterns.",
    )
    imputation_strategy: Literal["median", "mean", "mode", "constant"] | None = Field(
        default="median",
        description="Imputation strategy for remaining missing values.",
    )
    fill_value: float | str = Field(
        default=-999,
        description="Fill value when imputation_strategy is 'constant'.",
    )
    indicator_threshold: float = Field(
        default=0.01,
        ge=0.0,
        le=1.0,
        description="Min missing fraction to create an indicator column.",
    )

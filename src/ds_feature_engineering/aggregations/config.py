from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


AggFunction = Literal["mean", "std", "min", "max", "median", "sum", "count"]


class AggregationConfig(BaseModel):
    """Configuration for group-by aggregation feature engineering.

    Parameters
    ----------
    group_by_columns : list[str]
        Categorical columns to group by. Each column is used
        independently as a grouping key.
    numeric_columns : list[str] or None
        Numeric columns to aggregate. ``None`` uses all numeric columns
        that are not in ``group_by_columns``.
    agg_functions : list[AggFunction]
        Aggregation functions to compute per group.
    add_group_deviation : bool
        Add ``value - group_mean`` features.
    add_group_zscore : bool
        Add ``(value - group_mean) / group_std`` features.
    add_group_ratio : bool
        Add ``value / group_mean`` features.
    add_group_rank : bool
        Rank each value within its group (ascending).
    add_group_nunique : bool
        Count of unique values per group for categorical columns
        not in ``group_by_columns``.

    Examples
    --------
    >>> cfg = AggregationConfig(group_by_columns=["customer_id"])
    >>> cfg.agg_functions
    ['mean', 'std', 'min', 'max', 'median']
    """

    group_by_columns: list[str] = Field(
        description="Categorical columns to group by.",
    )
    numeric_columns: list[str] | None = Field(
        default=None,
        description="Numeric columns to aggregate. None = all numeric.",
    )
    agg_functions: list[AggFunction] = Field(
        default=["mean", "std", "min", "max", "median"],
        description="Aggregation functions to compute.",
    )
    add_group_deviation: bool = Field(
        default=True,
        description="Add value - group_mean features.",
    )
    add_group_zscore: bool = Field(
        default=False,
        description="Add (value - group_mean) / group_std features.",
    )
    add_group_ratio: bool = Field(
        default=True,
        description="Add value / group_mean features.",
    )
    add_group_rank: bool = Field(
        default=False,
        description="Rank values within each group.",
    )
    add_group_nunique: bool = Field(
        default=False,
        description="Count unique values per group for categorical columns.",
    )

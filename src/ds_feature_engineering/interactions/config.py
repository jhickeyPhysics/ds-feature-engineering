from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


Operation = Literal["multiply", "divide", "add", "subtract"]


class InteractionConfig(BaseModel):
    """Configuration for feature interaction engineering.

    Parameters
    ----------
    operations : list[Operation]
        Arithmetic operations to apply to column pairs.
    add_ratio_to_sum : bool
        Add ``a / (a + b)`` proportion features for each pair.
    columns : list[str] or None
        Numeric columns to generate interactions from. ``None`` uses
        all numeric columns.
    column_pairs : list[tuple[str, str]] or None
        Explicit column pairs to interact. When provided, only these
        pairs are used and ``columns`` is ignored for pair generation.
    max_pairs : int or None
        Maximum number of column pairs to generate. ``None`` means
        no limit. Pairs are selected in column order.

    Examples
    --------
    >>> cfg = InteractionConfig(operations=["multiply", "divide"])
    >>> cfg.add_ratio_to_sum
    False
    """

    operations: list[Operation] = Field(
        default=["multiply", "divide", "subtract"],
        description="Arithmetic operations for pairwise features.",
    )
    add_ratio_to_sum: bool = Field(
        default=False,
        description="Add a / (a + b) proportion features.",
    )
    columns: list[str] | None = Field(
        default=None,
        description="Numeric columns to use. None = all numeric.",
    )
    column_pairs: list[tuple[str, str]] | None = Field(
        default=None,
        description="Explicit column pairs. Overrides auto pair generation.",
    )
    max_pairs: int | None = Field(
        default=50,
        ge=1,
        description="Max column pairs to generate. None = no limit.",
    )

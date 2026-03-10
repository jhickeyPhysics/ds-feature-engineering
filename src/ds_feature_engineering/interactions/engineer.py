from __future__ import annotations

import logging
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from ds_feature_engineering.base import BaseFeatureEngineer
from ds_feature_engineering.interactions.config import InteractionConfig

logger = logging.getLogger(__name__)


class InteractionEngineer(BaseFeatureEngineer):
    """Generate pairwise interaction features between numeric columns.

    Creates new columns from arithmetic operations on pairs of numeric
    features.

    Supported techniques:

    1. **Multiply** — ``a * b``, captures joint effects.
    2. **Divide** — ``a / b``, captures relative magnitudes / ratios.
    3. **Add** — ``a + b``, captures combined quantities.
    4. **Subtract** — ``a - b``, captures spreads / gaps.
    5. **Ratio-to-sum** — ``a / (a + b)``, captures proportions.

    Parameters
    ----------
    config : InteractionConfig, optional
        Controls which operations and column pairs to use.

    Examples
    --------
    >>> import pandas as pd
    >>> df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    >>> eng = InteractionEngineer()
    >>> out = eng.fit_transform(df)
    >>> "a_multiply_b" in out.columns
    True
    """

    def __init__(self, config: InteractionConfig | None = None) -> None:
        self.config = config or InteractionConfig()

    def fit(self, X: pd.DataFrame, y: Any = None) -> InteractionEngineer:
        """Determine column pairs from training data.

        Parameters
        ----------
        X : pd.DataFrame
            Training feature matrix.
        y : ignored
            Present for sklearn pipeline compatibility.

        Returns
        -------
        self

        Examples
        --------
        >>> import pandas as pd
        >>> eng = InteractionEngineer()
        >>> eng.fit(pd.DataFrame({"a": [1.0], "b": [2.0]}))
        InteractionEngineer(...)
        """
        X = self._validate_dataframe(X)
        self.feature_names_in_: list[str] = X.columns.tolist()
        self.numeric_columns_: list[str] = self._resolve_columns(X)
        self.column_pairs_: list[tuple[str, str]] = self._resolve_pairs()

        logger.info(
            "InteractionEngineer fitted: %d numeric columns, %d pairs, ops=%s",
            len(self.numeric_columns_),
            len(self.column_pairs_),
            self.config.operations,
        )

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply interaction features to *X*.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix (train or test).

        Returns
        -------
        pd.DataFrame
            Original columns plus new interaction feature columns.

        Examples
        --------
        >>> import pandas as pd
        >>> eng = InteractionEngineer()
        >>> df = pd.DataFrame({"a": [2.0, 3.0], "b": [4.0, 5.0]})
        >>> out = eng.fit_transform(df)
        >>> "a_multiply_b" in out.columns
        True
        """
        self._check_is_fitted()
        X = self._validate_dataframe(X)
        result = X.copy()
        cfg = self.config

        # Check for column collisions
        new_cols: list[str] = []
        for col_a, col_b in self.column_pairs_:
            for op in cfg.operations:
                new_cols.append(f"{col_a}_{op}_{col_b}")
            if cfg.add_ratio_to_sum:
                new_cols.append(f"{col_a}_ratio_sum_{col_b}")
        self._warn_column_collisions(result.columns, new_cols)

        for col_a, col_b in self.column_pairs_:
            if col_a not in result.columns or col_b not in result.columns:
                continue

            a = result[col_a]
            b = result[col_b]

            for op in cfg.operations:
                if op == "multiply":
                    result[f"{col_a}_multiply_{col_b}"] = a * b
                elif op == "divide":
                    b_safe = b.replace(0, np.nan)
                    result[f"{col_a}_divide_{col_b}"] = a / b_safe
                elif op == "add":
                    result[f"{col_a}_add_{col_b}"] = a + b
                elif op == "subtract":
                    result[f"{col_a}_subtract_{col_b}"] = a - b

            if cfg.add_ratio_to_sum:
                denom = a + b
                denom_safe = denom.where(denom.abs() > 1e-12, np.nan)
                result[f"{col_a}_ratio_sum_{col_b}"] = a / denom_safe

        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _resolve_columns(self, X: pd.DataFrame) -> list[str]:
        """Determine which numeric columns to use."""
        if self.config.columns is not None:
            missing = set(self.config.columns) - set(X.columns)
            if missing:
                raise ValueError(
                    f"Columns not found in DataFrame: {sorted(missing)}"
                )
            return [
                c for c in self.config.columns
                if pd.api.types.is_numeric_dtype(X[c])
            ]
        return [
            c for c in X.columns
            if pd.api.types.is_numeric_dtype(X[c])
        ]

    def _resolve_pairs(self) -> list[tuple[str, str]]:
        """Determine column pairs to interact."""
        if self.config.column_pairs is not None:
            pairs = list(self.config.column_pairs)
        else:
            pairs = list(combinations(self.numeric_columns_, 2))

        if self.config.max_pairs is not None:
            pairs = pairs[: self.config.max_pairs]

        return pairs

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from ds_feature_engineering.base import BaseFeatureEngineer
from ds_feature_engineering.missing.config import MissingConfig

logger = logging.getLogger(__name__)


class MissingValueEngineer(BaseFeatureEngineer):
    """Generate features derived from missing-value patterns.

    Implements four Kaggle-proven techniques:

    1. **Missing indicators** — binary flags per column.
    2. **Row missing count** — total nulls per row.
    3. **Missingness pattern features** — groups of columns that are
       always missing together are encoded as a single pattern id.
    4. **Imputation** — fills remaining nulls using a configurable
       strategy (median / mean / mode / constant).

    All indicator and pattern features are created *before* imputation
    so that the model receives both the estimated value and the
    knowledge that the value was originally absent.

    Parameters
    ----------
    config : MissingConfig, optional
        Configuration controlling which features are generated and
        how imputation is performed. Uses sensible defaults when
        omitted.

    Examples
    --------
    >>> import pandas as pd
    >>> import numpy as np
    >>> df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [np.nan, 2.0, 3.0]})
    >>> eng = MissingValueEngineer()
    >>> out = eng.fit_transform(df)
    >>> "a_missing" in out.columns
    True
    """

    def __init__(self, config: MissingConfig | None = None) -> None:
        self.config = config or MissingConfig()

    def fit(self, X: pd.DataFrame, y: Any = None) -> MissingValueEngineer:
        """Learn missingness statistics from the training data.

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
        >>> import pandas as pd, numpy as np
        >>> eng = MissingValueEngineer()
        >>> eng.fit(pd.DataFrame({"a": [1.0, np.nan]}))
        MissingValueEngineer(...)
        """
        X = self._validate_dataframe(X)

        missing_fractions = X.isnull().mean()

        # Indicator columns: columns exceeding the threshold
        self.indicator_columns_: list[str] = missing_fractions[
            missing_fractions >= self.config.indicator_threshold
        ].index.tolist()

        # Columns considered for row-level count (any missing at all)
        self.missing_any_columns_: list[str] = missing_fractions[
            missing_fractions > 0
        ].index.tolist()

        # Pattern features: identify groups of columns always missing together
        self.pattern_map_: dict[tuple[str, ...], str] | None = None
        if self.config.add_pattern_features and self.missing_any_columns_:
            self.pattern_map_ = self._learn_patterns(X)

        # Imputation fill values learned from training data
        self.fill_values_: dict[str, Any] = {}
        if self.config.imputation_strategy is not None:
            self.fill_values_ = self._learn_fill_values(X)

        # Store fitted column order for transform-time validation
        self.feature_names_in_: list[str] = X.columns.tolist()

        logger.info(
            "MissingValueEngineer fitted: %d indicator columns, imputation=%s",
            len(self.indicator_columns_),
            self.config.imputation_strategy,
        )

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply missing-value feature engineering to *X*.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix (train or test).

        Returns
        -------
        pd.DataFrame
            Augmented DataFrame with indicator, count, and pattern
            features appended, and missing values imputed (if configured).

        Examples
        --------
        >>> import pandas as pd, numpy as np
        >>> eng = MissingValueEngineer()
        >>> df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [4.0, 5.0, np.nan]})
        >>> out = eng.fit_transform(df)
        >>> list(out.columns)
        ['a', 'b', 'a_missing', 'b_missing', 'missing_count']
        """
        self._check_is_fitted()
        X = self._validate_dataframe(X)
        result = X.copy()

        # Check for column collisions
        new_cols: list[str] = []
        if self.config.add_indicators:
            new_cols.extend(
                f"{col}_missing" for col in self.indicator_columns_ if col in result.columns
            )
        if self.config.add_row_missing_count:
            new_cols.append("missing_count")
        self._warn_column_collisions(result.columns, new_cols)

        # 1. Missing indicators
        if self.config.add_indicators:
            for col in self.indicator_columns_:
                if col in result.columns:
                    result[f"{col}_missing"] = result[col].isnull().astype(np.int8)

        # 2. Row-level missing count
        if self.config.add_row_missing_count:
            cols_for_count = [
                c for c in self.missing_any_columns_ if c in result.columns
            ]
            if cols_for_count:
                result["missing_count"] = (
                    result[cols_for_count].isnull().sum(axis=1).astype(np.int16)
                )

        # 3. Pattern features
        if self.config.add_pattern_features and self.pattern_map_:
            result = self._apply_patterns(result)

        # 4. Imputation (always last so indicators capture true missingness)
        if self.config.imputation_strategy is not None:
            for col, value in self.fill_values_.items():
                if col in result.columns:
                    result[col] = result[col].fillna(value)

        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _learn_patterns(self, X: pd.DataFrame) -> dict[tuple[str, ...], str]:
        """Group columns that are always missing together."""
        missing_mask = X[self.missing_any_columns_].isnull()

        # Transpose and group columns by their missingness vector
        groups: dict[tuple[bool, ...], list[str]] = {}
        for col in missing_mask.columns:
            key = tuple(missing_mask[col].values)
            groups.setdefault(key, []).append(col)

        # Only keep groups with 2+ columns (single-column patterns are
        # already captured by the indicator features)
        pattern_map: dict[tuple[str, ...], str] = {}
        idx = 0
        for cols in groups.values():
            if len(cols) >= 2:
                pattern_name = f"missing_pattern_{idx}"
                pattern_map[tuple(sorted(cols))] = pattern_name
                idx += 1

        return pattern_map

    def _apply_patterns(self, X: pd.DataFrame) -> pd.DataFrame:
        """Create binary pattern columns from learned groups."""
        if self.pattern_map_ is None:
            return X

        for cols, pattern_name in self.pattern_map_.items():
            present_cols = [c for c in cols if c in X.columns]
            if present_cols:
                X[pattern_name] = (
                    X[present_cols].isnull().all(axis=1).astype(np.int8)
                )
        return X

    def _learn_fill_values(self, X: pd.DataFrame) -> dict[str, Any]:
        """Compute per-column fill values from the training set."""
        strategy = self.config.imputation_strategy
        fill: dict[str, Any] = {}

        for col in X.columns:
            if X[col].isnull().any():
                if strategy == "median":
                    if pd.api.types.is_numeric_dtype(X[col]):
                        fill[col] = X[col].median()
                    else:
                        # Fall back to mode for non-numeric columns
                        mode_vals = X[col].mode()
                        fill[col] = (
                            mode_vals.iloc[0]
                            if not mode_vals.empty
                            else self.config.fill_value
                        )
                elif strategy == "mean":
                    if pd.api.types.is_numeric_dtype(X[col]):
                        fill[col] = X[col].mean()
                    else:
                        mode_vals = X[col].mode()
                        fill[col] = (
                            mode_vals.iloc[0]
                            if not mode_vals.empty
                            else self.config.fill_value
                        )
                elif strategy == "mode":
                    mode_vals = X[col].mode()
                    fill[col] = (
                        mode_vals.iloc[0] if not mode_vals.empty else self.config.fill_value
                    )
                elif strategy == "constant":
                    fill[col] = self.config.fill_value

        return fill

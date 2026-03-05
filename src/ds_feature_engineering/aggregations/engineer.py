from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from ds_feature_engineering.aggregations.config import AggregationConfig
from ds_feature_engineering.base import BaseFeatureEngineer
from ds_feature_engineering.constants import NAN_SENTINEL

logger = logging.getLogger(__name__)


class AggregationEngineer(BaseFeatureEngineer):
    """Generate features via group-by aggregations.

    Creates new columns capturing group-level statistics and
    row-to-group relationships.

    Supported techniques:

    1. **Basic aggregations** — mean, std, min, max, median, sum, count
       of numeric columns grouped by categorical columns.
    2. **Group deviation** — ``value - group_mean``.
    3. **Group z-score** — ``(value - group_mean) / group_std``.
    4. **Group ratio** — ``value / group_mean``.
    5. **Group rank** — rank of value within its group.
    6. **Group nunique** — unique value counts per group.

    Parameters
    ----------
    config : AggregationConfig
        Configuration specifying group-by columns, numeric columns,
        and which aggregation features to generate.

    Examples
    --------
    >>> import pandas as pd
    >>> df = pd.DataFrame({
    ...     "cat": ["a", "a", "b", "b"],
    ...     "val": [10.0, 20.0, 30.0, 40.0],
    ... })
    >>> eng = AggregationEngineer(AggregationConfig(group_by_columns=["cat"]))
    >>> out = eng.fit_transform(df)
    >>> "val_by_cat_mean" in out.columns
    True
    """

    def __init__(self, config: AggregationConfig) -> None:
        self.config = config

    def fit(self, X: pd.DataFrame, y: Any = None) -> AggregationEngineer:
        """Learn group-level statistics from training data.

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
        >>> cfg = AggregationConfig(group_by_columns=["cat"])
        >>> eng = AggregationEngineer(cfg)
        >>> eng.fit(pd.DataFrame({"cat": ["a", "b"], "val": [1.0, 2.0]}))
        AggregationEngineer(...)
        """
        X = self._validate_dataframe(X)
        cfg = self.config

        self._validate_group_columns(X)
        self.numeric_columns_: list[str] = self._resolve_numeric_columns(X)
        self.feature_names_in_: list[str] = X.columns.tolist()

        # Fill NaN in group-by columns with a sentinel so groupby
        # operations include missing-group rows instead of dropping them.
        X = X.copy()
        for col in cfg.group_by_columns:
            if X[col].isna().any():
                logger.info(
                    "Filling NaN in group-by column '%s' with sentinel '%s'",
                    col,
                    NAN_SENTINEL,
                )
                X[col] = X[col].fillna(NAN_SENTINEL)

        # Learn aggregation stats per group-by column
        self.agg_stats_: dict[str, pd.DataFrame] = {}
        for grp_col in cfg.group_by_columns:
            if not self.numeric_columns_:
                continue
            stats = (
                X.groupby(grp_col)[self.numeric_columns_]
                .agg(cfg.agg_functions)
            )
            # Flatten multi-level columns: (val, mean) -> val_mean
            stats.columns = [
                f"{num}_{agg}" for num, agg in stats.columns
            ]
            self.agg_stats_[grp_col] = stats

        # Learn group mean/std for deviation, zscore, ratio features
        self.group_means_: dict[str, pd.DataFrame] = {}
        self.group_stds_: dict[str, pd.DataFrame] = {}
        needs_mean = cfg.add_group_deviation or cfg.add_group_ratio or cfg.add_group_zscore
        if needs_mean and self.numeric_columns_:
            for grp_col in cfg.group_by_columns:
                self.group_means_[grp_col] = (
                    X.groupby(grp_col)[self.numeric_columns_].mean()
                )
        if cfg.add_group_zscore and self.numeric_columns_:
            for grp_col in cfg.group_by_columns:
                self.group_stds_[grp_col] = (
                    X.groupby(grp_col)[self.numeric_columns_].std()
                )

        # Learn nunique stats
        self.nunique_columns_: list[str] = []
        self.nunique_stats_: dict[str, pd.DataFrame] = {}
        if cfg.add_group_nunique:
            self.nunique_columns_ = [
                c for c in X.columns
                if not pd.api.types.is_numeric_dtype(X[c])
                and c not in cfg.group_by_columns
            ]
            if self.nunique_columns_:
                for grp_col in cfg.group_by_columns:
                    self.nunique_stats_[grp_col] = (
                        X.groupby(grp_col)[self.nunique_columns_].nunique()
                    )

        logger.info(
            "AggregationEngineer fitted: group_by=%s, %d numeric columns",
            cfg.group_by_columns,
            len(self.numeric_columns_),
        )

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply aggregation features to *X*.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix (train or test).

        Returns
        -------
        pd.DataFrame
            Original columns plus new aggregation feature columns.

        Examples
        --------
        >>> import pandas as pd
        >>> cfg = AggregationConfig(group_by_columns=["cat"])
        >>> eng = AggregationEngineer(cfg)
        >>> df = pd.DataFrame({"cat": ["a", "a", "b"], "val": [1.0, 2.0, 3.0]})
        >>> out = eng.fit_transform(df)
        >>> "val_by_cat_mean" in out.columns
        True
        """
        self._check_is_fitted()
        X = self._validate_dataframe(X)
        result = X.copy()
        cfg = self.config

        # Fill NaN in group-by columns with the same sentinel used in fit
        for col in cfg.group_by_columns:
            if col in result.columns and result[col].isna().any():
                result[col] = result[col].fillna(NAN_SENTINEL)

        # 1. Basic aggregations
        for grp_col, stats_df in self.agg_stats_.items():
            merged = result[[grp_col]].merge(
                stats_df, left_on=grp_col, right_index=True, how="left"
            )
            for stat_col in stats_df.columns:
                result[f"{stat_col}_by_{grp_col}"] = merged[stat_col].values

        # 2. Group deviation
        if cfg.add_group_deviation:
            for grp_col, means_df in self.group_means_.items():
                group_mean = result[[grp_col]].merge(
                    means_df, left_on=grp_col, right_index=True, how="left"
                )
                for num_col in self.numeric_columns_:
                    if num_col in result.columns:
                        result[f"{num_col}_by_{grp_col}_dev"] = (
                            result[num_col].values - group_mean[num_col].values
                        )

        # 3. Group z-score
        if cfg.add_group_zscore:
            for grp_col in cfg.group_by_columns:
                means_df = self.group_means_.get(grp_col)
                stds_df = self.group_stds_.get(grp_col)
                if means_df is None or stds_df is None:
                    continue
                group_mean = result[[grp_col]].merge(
                    means_df, left_on=grp_col, right_index=True, how="left"
                )
                group_std = result[[grp_col]].merge(
                    stds_df, left_on=grp_col, right_index=True, how="left"
                )
                for num_col in self.numeric_columns_:
                    if num_col in result.columns:
                        std_vals = group_std[num_col].values
                        # Replace 0 std with nan to avoid division by zero
                        std_safe = np.where(std_vals == 0, np.nan, std_vals)
                        result[f"{num_col}_by_{grp_col}_zscore"] = (
                            (result[num_col].values - group_mean[num_col].values)
                            / std_safe
                        )

        # 4. Group ratio
        if cfg.add_group_ratio:
            for grp_col, means_df in self.group_means_.items():
                group_mean = result[[grp_col]].merge(
                    means_df, left_on=grp_col, right_index=True, how="left"
                )
                for num_col in self.numeric_columns_:
                    if num_col in result.columns:
                        mean_vals = group_mean[num_col].values
                        mean_safe = np.where(mean_vals == 0, np.nan, mean_vals)
                        result[f"{num_col}_by_{grp_col}_ratio"] = (
                            result[num_col].values / mean_safe
                        )

        # 5. Group rank
        if cfg.add_group_rank:
            for grp_col in cfg.group_by_columns:
                for num_col in self.numeric_columns_:
                    if num_col in result.columns:
                        result[f"{num_col}_by_{grp_col}_rank"] = (
                            result.groupby(grp_col)[num_col]
                            .rank(method="min", ascending=True)
                        )

        # 6. Group nunique
        if cfg.add_group_nunique:
            for grp_col, nunique_df in self.nunique_stats_.items():
                merged = result[[grp_col]].merge(
                    nunique_df, left_on=grp_col, right_index=True, how="left"
                )
                for cat_col in self.nunique_columns_:
                    if cat_col in nunique_df.columns:
                        result[f"{cat_col}_by_{grp_col}_nunique"] = (
                            merged[cat_col].values
                        )

        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _validate_group_columns(self, X: pd.DataFrame) -> None:
        """Ensure group-by columns exist in the DataFrame."""
        missing = set(self.config.group_by_columns) - set(X.columns)
        if missing:
            raise ValueError(
                f"Group-by columns not found in DataFrame: {sorted(missing)}"
            )

    def _resolve_numeric_columns(self, X: pd.DataFrame) -> list[str]:
        """Determine which numeric columns to aggregate."""
        if self.config.numeric_columns is not None:
            missing = set(self.config.numeric_columns) - set(X.columns)
            if missing:
                raise ValueError(
                    f"Numeric columns not found in DataFrame: {sorted(missing)}"
                )
            return list(self.config.numeric_columns)
        return [
            c
            for c in X.columns
            if pd.api.types.is_numeric_dtype(X[c])
            and c not in self.config.group_by_columns
        ]

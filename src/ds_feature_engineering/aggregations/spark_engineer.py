from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pyspark.sql import DataFrame as SparkDataFrame

from ds_feature_engineering.aggregations.config import AggregationConfig
from ds_feature_engineering.constants import NAN_SENTINEL
from ds_feature_engineering.spark_base import SparkBaseFeatureEngineer

logger = logging.getLogger(__name__)

_AGG_FUNC_MAP = {
    "mean": "mean",
    "std": "stddev",
    "min": "min",
    "max": "max",
    "sum": "sum",
    "count": "count",
}


class SparkAggregationEngineer(SparkBaseFeatureEngineer):
    """Generate features via group-by aggregations on Spark DataFrames.

    Spark equivalent of :class:`~ds_feature_engineering.aggregations.engineer.AggregationEngineer`.

    Supported techniques:

    1. **Basic aggregations** — mean, std, min, max, sum, count, median.
    2. **Group deviation** — ``value - group_mean``.
    3. **Group z-score** — ``(value - group_mean) / group_std``.
    4. **Group ratio** — ``value / group_mean``.
    5. **Group rank** — rank within group.
    6. **Group nunique** — unique value counts per group.

    Parameters
    ----------
    config : AggregationConfig
        Configuration specifying group-by columns, numeric columns,
        and which aggregation features to generate.

    Examples
    --------
    >>> from ds_feature_engineering.aggregations.spark_engineer import SparkAggregationEngineer
    >>> from ds_feature_engineering.aggregations.config import AggregationConfig
    >>> eng = SparkAggregationEngineer(AggregationConfig(group_by_columns=["cat"]))
    >>> eng.config.group_by_columns
    ['cat']
    """

    def __init__(self, config: AggregationConfig) -> None:
        self.config = config

    def fit(
        self, df: SparkDataFrame, y_col: str | None = None, **kwargs: Any
    ) -> SparkAggregationEngineer:
        """Learn group-level statistics from training data.

        Parameters
        ----------
        df : pyspark.sql.DataFrame
            Training feature DataFrame.
        y_col : ignored
            Present for API consistency.

        Returns
        -------
        self

        Examples
        --------
        >>> from ds_feature_engineering.aggregations.spark_engineer import SparkAggregationEngineer
        >>> from ds_feature_engineering.aggregations.config import AggregationConfig
        >>> eng = SparkAggregationEngineer(AggregationConfig(group_by_columns=["cat"]))
        >>> # eng.fit(spark_df)
        """
        from pyspark.sql import functions as F
        from pyspark.sql import types as T

        df = self._validate_dataframe(df)
        cfg = self.config

        self._validate_group_columns(df)
        self.numeric_columns_: list[str] = self._resolve_numeric_columns(df)
        self.feature_names_in_: list[str] = df.columns

        # Fill NaN sentinel in group-by columns
        work_df = df
        for col in cfg.group_by_columns:
            work_df = work_df.withColumn(
                col,
                F.when(F.col(col).isNull(), F.lit(NAN_SENTINEL)).otherwise(F.col(col)),
            )

        # Learn aggregation stats per group-by column (stored as Python dicts)
        self.agg_stats_: dict[str, dict[str, dict[Any, float]]] = {}
        for grp_col in cfg.group_by_columns:
            if not self.numeric_columns_:
                continue
            agg_exprs = []
            agg_names = []
            for num_col in self.numeric_columns_:
                for agg_fn in cfg.agg_functions:
                    if agg_fn == "median":
                        agg_exprs.append(
                            F.percentile_approx(F.col(num_col), 0.5).alias(
                                f"{num_col}_{agg_fn}"
                            )
                        )
                    else:
                        spark_fn = _AGG_FUNC_MAP[agg_fn]
                        agg_exprs.append(
                            getattr(F, spark_fn)(F.col(num_col)).alias(
                                f"{num_col}_{agg_fn}"
                            )
                        )
                    agg_names.append(f"{num_col}_{agg_fn}")

            if agg_exprs:
                stats_df = work_df.groupBy(grp_col).agg(*agg_exprs)
                stats_rows = stats_df.collect()

                col_stats: dict[str, dict[Any, float]] = {}
                for name in agg_names:
                    col_stats[name] = {}
                    for row in stats_rows:
                        col_stats[name][row[grp_col]] = row[name]
                self.agg_stats_[grp_col] = col_stats

        # Learn group mean/std for deviation, zscore, ratio
        self.group_means_: dict[str, dict[str, dict[Any, float]]] = {}
        self.group_stds_: dict[str, dict[str, dict[Any, float]]] = {}
        needs_mean = (
            cfg.add_group_deviation or cfg.add_group_ratio or cfg.add_group_zscore
        )
        if needs_mean and self.numeric_columns_:
            for grp_col in cfg.group_by_columns:
                mean_exprs = [F.mean(F.col(c)).alias(c) for c in self.numeric_columns_]
                rows = work_df.groupBy(grp_col).agg(*mean_exprs).collect()
                means: dict[str, dict[Any, float]] = {}
                for c in self.numeric_columns_:
                    means[c] = {row[grp_col]: row[c] for row in rows}
                self.group_means_[grp_col] = means

        if cfg.add_group_zscore and self.numeric_columns_:
            for grp_col in cfg.group_by_columns:
                std_exprs = [F.stddev(F.col(c)).alias(c) for c in self.numeric_columns_]
                rows = work_df.groupBy(grp_col).agg(*std_exprs).collect()
                stds: dict[str, dict[Any, float]] = {}
                for c in self.numeric_columns_:
                    stds[c] = {row[grp_col]: row[c] for row in rows}
                self.group_stds_[grp_col] = stds

        # Learn nunique
        self.nunique_columns_: list[str] = []
        self.nunique_stats_: dict[str, dict[str, dict[Any, int]]] = {}
        if cfg.add_group_nunique:
            _numeric_types = (
                T.IntegerType,
                T.LongType,
                T.FloatType,
                T.DoubleType,
                T.ShortType,
            )
            self.nunique_columns_ = [
                c
                for c in df.columns
                if not isinstance(df.schema[c].dataType, _numeric_types)
                and c not in cfg.group_by_columns
            ]
            if self.nunique_columns_:
                for grp_col in cfg.group_by_columns:
                    nunique_exprs = [
                        F.countDistinct(F.col(c)).alias(c)
                        for c in self.nunique_columns_
                    ]
                    rows = work_df.groupBy(grp_col).agg(*nunique_exprs).collect()
                    nu: dict[str, dict[Any, int]] = {}
                    for c in self.nunique_columns_:
                        nu[c] = {row[grp_col]: row[c] for row in rows}
                    self.nunique_stats_[grp_col] = nu

        logger.info(
            "SparkAggregationEngineer fitted: group_by=%s, %d numeric columns",
            cfg.group_by_columns,
            len(self.numeric_columns_),
        )

        return self

    def transform(self, df: SparkDataFrame) -> SparkDataFrame:
        """Apply aggregation features to *df*.

        Parameters
        ----------
        df : pyspark.sql.DataFrame
            Feature DataFrame (train or test).

        Returns
        -------
        pyspark.sql.DataFrame
            Original columns plus new aggregation feature columns.

        Examples
        --------
        >>> from ds_feature_engineering.aggregations.spark_engineer import SparkAggregationEngineer
        >>> from ds_feature_engineering.aggregations.config import AggregationConfig
        >>> eng = SparkAggregationEngineer(AggregationConfig(group_by_columns=["cat"]))
        >>> # out = eng.fit_transform(spark_df)
        """
        from pyspark.sql import Window
        from pyspark.sql import functions as F

        self._check_is_fitted()
        df = self._validate_dataframe(df)
        result = df
        cfg = self.config

        # Fill NaN sentinel in group-by columns
        for col in cfg.group_by_columns:
            if col in result.columns:
                result = result.withColumn(
                    col,
                    F.when(F.col(col).isNull(), F.lit(NAN_SENTINEL)).otherwise(
                        F.col(col)
                    ),
                )

        # 1. Basic aggregations — map from stored dicts
        for grp_col, col_stats in self.agg_stats_.items():
            for stat_name, mapping in col_stats.items():
                out_col = f"{stat_name}_by_{grp_col}"
                map_expr = F.create_map(
                    *[
                        item
                        for k, v in mapping.items()
                        for item in (
                            F.lit(str(k)),
                            F.lit(float(v) if v is not None else None),
                        )
                    ]
                )
                result = result.withColumn(
                    out_col, map_expr[F.col(grp_col).cast("string")]
                )

        # 2. Group deviation
        if cfg.add_group_deviation:
            for grp_col, means in self.group_means_.items():
                for num_col, mapping in means.items():
                    if num_col in result.columns:
                        map_expr = F.create_map(
                            *[
                                item
                                for k, v in mapping.items()
                                for item in (
                                    F.lit(str(k)),
                                    F.lit(float(v) if v is not None else None),
                                )
                            ]
                        )
                        grp_mean = map_expr[F.col(grp_col).cast("string")]
                        result = result.withColumn(
                            f"{num_col}_by_{grp_col}_dev",
                            F.col(num_col) - grp_mean,
                        )

        # 3. Group z-score
        if cfg.add_group_zscore:
            for grp_col in cfg.group_by_columns:
                means = self.group_means_.get(grp_col, {})
                stds = self.group_stds_.get(grp_col, {})
                if not means or not stds:
                    continue
                for num_col in self.numeric_columns_:
                    if num_col in result.columns:
                        mean_map = F.create_map(
                            *[
                                item
                                for k, v in means[num_col].items()
                                for item in (
                                    F.lit(str(k)),
                                    F.lit(float(v) if v is not None else None),
                                )
                            ]
                        )
                        std_map = F.create_map(
                            *[
                                item
                                for k, v in stds[num_col].items()
                                for item in (
                                    F.lit(str(k)),
                                    F.lit(float(v) if v is not None else None),
                                )
                            ]
                        )
                        grp_mean = mean_map[F.col(grp_col).cast("string")]
                        grp_std = std_map[F.col(grp_col).cast("string")]
                        result = result.withColumn(
                            f"{num_col}_by_{grp_col}_zscore",
                            F.when(
                                (grp_std == 0) | grp_std.isNull(), F.lit(None)
                            ).otherwise((F.col(num_col) - grp_mean) / grp_std),
                        )

        # 4. Group ratio
        if cfg.add_group_ratio:
            for grp_col, means in self.group_means_.items():
                for num_col, mapping in means.items():
                    if num_col in result.columns:
                        map_expr = F.create_map(
                            *[
                                item
                                for k, v in mapping.items()
                                for item in (
                                    F.lit(str(k)),
                                    F.lit(float(v) if v is not None else None),
                                )
                            ]
                        )
                        grp_mean = map_expr[F.col(grp_col).cast("string")]
                        result = result.withColumn(
                            f"{num_col}_by_{grp_col}_ratio",
                            F.when(
                                (grp_mean == 0) | grp_mean.isNull(), F.lit(None)
                            ).otherwise(F.col(num_col) / grp_mean),
                        )

        # 5. Group rank
        if cfg.add_group_rank:
            for grp_col in cfg.group_by_columns:
                for num_col in self.numeric_columns_:
                    if num_col in result.columns:
                        w = Window.partitionBy(grp_col).orderBy(F.col(num_col))
                        result = result.withColumn(
                            f"{num_col}_by_{grp_col}_rank", F.rank().over(w)
                        )

        # 6. Group nunique
        if cfg.add_group_nunique:
            for grp_col, nu_stats in self.nunique_stats_.items():
                for cat_col, mapping in nu_stats.items():
                    map_expr = F.create_map(
                        *[
                            item
                            for k, v in mapping.items()
                            for item in (
                                F.lit(str(k)),
                                F.lit(int(v) if v is not None else None),
                            )
                        ]
                    )
                    result = result.withColumn(
                        f"{cat_col}_by_{grp_col}_nunique",
                        map_expr[F.col(grp_col).cast("string")],
                    )

        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _validate_group_columns(self, df: SparkDataFrame) -> None:
        """Ensure group-by columns exist in the DataFrame."""
        missing = set(self.config.group_by_columns) - set(df.columns)
        if missing:
            raise ValueError(
                f"Group-by columns not found in DataFrame: {sorted(missing)}"
            )

    def _resolve_numeric_columns(self, df: SparkDataFrame) -> list[str]:
        """Determine which numeric columns to aggregate."""
        from pyspark.sql import types as T

        _numeric_types = (
            T.IntegerType,
            T.LongType,
            T.FloatType,
            T.DoubleType,
            T.ShortType,
        )
        if self.config.numeric_columns is not None:
            missing = set(self.config.numeric_columns) - set(df.columns)
            if missing:
                raise ValueError(
                    f"Numeric columns not found in DataFrame: {sorted(missing)}"
                )
            return list(self.config.numeric_columns)
        return [
            c
            for c in df.columns
            if isinstance(df.schema[c].dataType, _numeric_types)
            and c not in self.config.group_by_columns
        ]

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pyspark.sql import DataFrame as SparkDataFrame

import numpy as np

from ds_feature_engineering.constants import NAN_SENTINEL
from ds_feature_engineering.encoding.config import EncodingConfig
from ds_feature_engineering.spark_base import SparkBaseFeatureEngineer

logger = logging.getLogger(__name__)


class SparkCategoricalEncoder(SparkBaseFeatureEngineer):
    """Encode categorical features on Spark DataFrames.

    Spark equivalent of :class:`~ds_feature_engineering.encoding.engineer.CategoricalEncoder`.

    Supported encodings:

    1. **Target encoding** — smoothed category-target mean with cross-fold
       computation to prevent leakage during ``fit_transform``.
    2. **Frequency encoding** — category proportion.
    3. **Ordinal encoding** — integers ordered by target mean.
    4. **Leave-one-out encoding** — cross-fold LOO to prevent leakage.
    5. **Weight of Evidence** — binary classification only.

    Parameters
    ----------
    config : EncodingConfig, optional
        Controls which encodings are applied.

    Examples
    --------
    >>> from ds_feature_engineering.encoding.spark_engineer import SparkCategoricalEncoder
    >>> eng = SparkCategoricalEncoder()
    >>> eng.config.target_encode
    True
    """

    def __init__(self, config: EncodingConfig | None = None) -> None:
        self.config = config or EncodingConfig()

    def fit(
        self, df: SparkDataFrame, y_col: str | None = None, **kwargs: Any
    ) -> SparkCategoricalEncoder:
        """Learn encoding mappings from training data.

        Parameters
        ----------
        df : pyspark.sql.DataFrame
            Training feature DataFrame.
        y_col : str, optional
            Name of the target column in *df*.

        Returns
        -------
        self

        Examples
        --------
        >>> from ds_feature_engineering.encoding.spark_engineer import SparkCategoricalEncoder
        >>> eng = SparkCategoricalEncoder()
        >>> # eng.fit(spark_df, y_col="target")
        """
        from pyspark.sql import functions as F

        df = self._validate_dataframe(df)
        cfg = self.config

        needs_target = (
            cfg.target_encode or cfg.ordinal_encode or cfg.loo_encode or cfg.woe_encode
        )
        if needs_target and y_col is None:
            raise ValueError(
                "y_col is required for target, ordinal, LOO, or WoE encoding."
            )

        self.categorical_columns_: list[str] = self._resolve_columns(df, y_col)
        self.feature_names_in_: list[str] = df.columns
        self.y_col_ = y_col

        # Global mean
        if y_col is not None:
            row = df.select(F.mean(F.col(y_col))).first()
            self.global_mean_: float = (
                float(row[0]) if row and row[0] is not None else 0.0
            )
        else:
            self.global_mean_ = 0.0

        # Fill NaN sentinel in categorical columns
        work_df = df
        for col in self.categorical_columns_:
            work_df = work_df.withColumn(
                col,
                F.when(F.col(col).isNull(), F.lit(NAN_SENTINEL)).otherwise(F.col(col)),
            )

        # Target encoding mappings
        self.target_maps_: dict[str, dict[Any, float]] = {}
        if cfg.target_encode and y_col is not None:
            self.target_maps_ = self._fit_target_encoding(work_df, y_col)

        # Cross-fold training values (used only during fit_transform)
        self._train_target_encoded_: dict[str, dict[int, float]] | None = None

        # Frequency maps
        self.freq_maps_: dict[str, dict[Any, float]] = {}
        if cfg.frequency_encode:
            self.freq_maps_ = self._fit_frequency_encoding(work_df)

        # Ordinal maps
        self.ordinal_maps_: dict[str, dict[Any, int]] = {}
        if cfg.ordinal_encode and y_col is not None:
            self.ordinal_maps_ = self._fit_ordinal_encoding(work_df, y_col)

        # LOO statistics
        self.loo_maps_: dict[str, dict[Any, tuple[float, int]]] = {}
        self._train_loo_encoded_: dict[str, dict[int, float]] | None = None
        if cfg.loo_encode and y_col is not None:
            self.loo_maps_ = self._fit_loo_encoding(work_df, y_col)

        # WoE maps
        self.woe_maps_: dict[str, dict[Any, float]] = {}
        if cfg.woe_encode and y_col is not None:
            self.woe_maps_ = self._fit_woe_encoding(work_df, y_col)

        self._is_fit_transform_ = False

        logger.info(
            "SparkCategoricalEncoder fitted: %d categorical columns, encodings=%s",
            len(self.categorical_columns_),
            [
                e
                for e, on in [
                    ("target", cfg.target_encode),
                    ("frequency", cfg.frequency_encode),
                    ("ordinal", cfg.ordinal_encode),
                    ("loo", cfg.loo_encode),
                    ("woe", cfg.woe_encode),
                ]
                if on
            ],
        )

        return self

    def fit_transform(
        self, df: SparkDataFrame, y_col: str | None = None, **kwargs: Any
    ) -> SparkDataFrame:
        """Fit and transform, using cross-fold encoding for training data.

        Parameters
        ----------
        df : pyspark.sql.DataFrame
            Training feature DataFrame.
        y_col : str, optional
            Name of the target column.

        Returns
        -------
        pyspark.sql.DataFrame

        Examples
        --------
        >>> from ds_feature_engineering.encoding.spark_engineer import SparkCategoricalEncoder
        >>> eng = SparkCategoricalEncoder()
        >>> # out = eng.fit_transform(spark_df, y_col="target")
        """
        from pyspark.sql import functions as F

        self._is_fit_transform_ = True
        self.fit(df, y_col=y_col)

        # Compute cross-fold encodings before transform
        work_df = df
        for col in self.categorical_columns_:
            work_df = work_df.withColumn(
                col,
                F.when(F.col(col).isNull(), F.lit(NAN_SENTINEL)).otherwise(F.col(col)),
            )

        # Add monotonic id for row tracking
        work_df = work_df.withColumn("__row_id__", F.monotonically_increasing_id())

        if self.config.target_encode and y_col is not None:
            self._train_target_encoded_ = self._cross_fold_target_encode(work_df, y_col)

        if self.config.loo_encode and y_col is not None:
            self._train_loo_encoded_ = self._cross_fold_loo_encode(work_df, y_col)

        result = self.transform(df)
        self._is_fit_transform_ = False
        self._train_target_encoded_ = None
        self._train_loo_encoded_ = None
        return result

    def transform(self, df: SparkDataFrame) -> SparkDataFrame:
        """Apply learned encodings to *df*.

        Parameters
        ----------
        df : pyspark.sql.DataFrame
            Feature DataFrame (train or test).

        Returns
        -------
        pyspark.sql.DataFrame

        Examples
        --------
        >>> from ds_feature_engineering.encoding.spark_engineer import SparkCategoricalEncoder
        >>> eng = SparkCategoricalEncoder()
        >>> # out = eng.fit_transform(spark_df, y_col="target")
        >>> # test_out = eng.transform(test_df)
        """
        from pyspark.sql import functions as F

        self._check_is_fitted()
        df = self._validate_dataframe(df)
        result = df
        cfg = self.config
        cols = [c for c in self.categorical_columns_ if c in result.columns]

        # Fill NaN sentinel
        for col in cols:
            result = result.withColumn(
                col,
                F.when(F.col(col).isNull(), F.lit(NAN_SENTINEL)).otherwise(F.col(col)),
            )

        # Add row id for cross-fold lookup during fit_transform
        if self._is_fit_transform_:
            result = result.withColumn("__row_id__", F.monotonically_increasing_id())

        # 1. Target encoding
        if cfg.target_encode and self.target_maps_:
            if self._is_fit_transform_ and self._train_target_encoded_ is not None:
                for col in cols:
                    row_map = self._train_target_encoded_.get(col, {})
                    if row_map:
                        map_expr = F.create_map(
                            *[
                                item
                                for k, v in row_map.items()
                                for item in (F.lit(k), F.lit(v))
                            ]
                        )
                        result = result.withColumn(
                            f"{col}_target",
                            F.coalesce(
                                map_expr[F.col("__row_id__")],
                                F.lit(self.global_mean_),
                            ),
                        )
                    else:
                        result = result.withColumn(
                            f"{col}_target", F.lit(self.global_mean_)
                        )
            else:
                for col in cols:
                    mapping = self.target_maps_.get(col, {})
                    result = self._apply_map(
                        result, col, mapping, f"{col}_target", self.global_mean_
                    )

        # 2. Frequency encoding
        if cfg.frequency_encode and self.freq_maps_:
            for col in cols:
                mapping = self.freq_maps_.get(col, {})
                result = self._apply_map(result, col, mapping, f"{col}_freq", 0.0)

        # 3. Ordinal encoding
        if cfg.ordinal_encode and self.ordinal_maps_:
            for col in cols:
                mapping = self.ordinal_maps_.get(col, {})
                result = self._apply_map(result, col, mapping, f"{col}_ordinal", -1)

        # 4. LOO encoding
        if cfg.loo_encode and self.loo_maps_:
            if self._is_fit_transform_ and self._train_loo_encoded_ is not None:
                for col in cols:
                    row_map = self._train_loo_encoded_.get(col, {})
                    if row_map:
                        map_expr = F.create_map(
                            *[
                                item
                                for k, v in row_map.items()
                                for item in (F.lit(k), F.lit(v))
                            ]
                        )
                        result = result.withColumn(
                            f"{col}_loo",
                            F.coalesce(
                                map_expr[F.col("__row_id__")],
                                F.lit(self.global_mean_),
                            ),
                        )
                    else:
                        result = result.withColumn(
                            f"{col}_loo", F.lit(self.global_mean_)
                        )
            else:
                for col in cols:
                    mapping = self.loo_maps_.get(col, {})
                    cat_means = {
                        k: v[0] / v[1] if v[1] > 0 else self.global_mean_
                        for k, v in mapping.items()
                    }
                    result = self._apply_map(
                        result, col, cat_means, f"{col}_loo", self.global_mean_
                    )

        # 5. WoE encoding
        if cfg.woe_encode and self.woe_maps_:
            for col in cols:
                mapping = self.woe_maps_.get(col, {})
                result = self._apply_map(result, col, mapping, f"{col}_woe", 0.0)

        # Drop row id column if added
        if "__row_id__" in result.columns:
            result = result.drop("__row_id__")

        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _apply_map(
        df: SparkDataFrame, col: str, mapping: dict, out_col: str, default: Any
    ) -> SparkDataFrame:
        """Apply a dict mapping to a column via create_map."""
        from pyspark.sql import functions as F

        if not mapping:
            return df.withColumn(out_col, F.lit(default))

        map_expr = F.create_map(
            *[
                item
                for k, v in mapping.items()
                for item in (
                    F.lit(str(k)),
                    F.lit(float(v) if v is not None else default),
                )
            ]
        )
        return df.withColumn(
            out_col,
            F.coalesce(map_expr[F.col(col).cast("string")], F.lit(float(default))),
        )

    def _resolve_columns(self, df: SparkDataFrame, y_col: str | None) -> list[str]:
        """Determine which columns to encode."""
        from pyspark.sql import types as T

        _numeric_types = (
            T.IntegerType,
            T.LongType,
            T.FloatType,
            T.DoubleType,
            T.ShortType,
        )
        exclude = {y_col} if y_col else set()

        if self.config.columns is not None:
            missing = set(self.config.columns) - set(df.columns)
            if missing:
                raise ValueError(f"Columns not found in DataFrame: {sorted(missing)}")
            return [c for c in self.config.columns if c not in exclude]
        return [
            c
            for c in df.columns
            if not isinstance(df.schema[c].dataType, _numeric_types)
            and c not in exclude
        ]

    def _fit_target_encoding(self, df: SparkDataFrame, y_col: str) -> dict[str, dict[Any, float]]:
        """Compute smoothed target encoding mappings."""
        from pyspark.sql import functions as F

        alpha = self.config.target_encode_smoothing
        global_mean = self.global_mean_
        maps: dict[str, dict[Any, float]] = {}

        for col in self.categorical_columns_:
            rows = (
                df.groupBy(col)
                .agg(F.mean(y_col).alias("cat_mean"), F.count(y_col).alias("cat_count"))
                .collect()
            )
            col_map = {}
            for row in rows:
                cat = row[col]
                cat_mean = row["cat_mean"]
                cat_count = row["cat_count"]
                smoothed = (cat_count * cat_mean + alpha * global_mean) / (
                    cat_count + alpha
                )
                col_map[cat] = smoothed
            maps[col] = col_map

        return maps

    def _cross_fold_target_encode(
        self, df: SparkDataFrame, y_col: str
    ) -> dict[str, dict[int, float]]:
        """Compute cross-fold target encodings."""
        from pyspark.sql import Window
        from pyspark.sql import functions as F

        alpha = self.config.target_encode_smoothing
        global_mean = self.global_mean_
        n_folds = self.config.n_folds

        # Assign folds
        w = Window.orderBy(F.rand(42))
        df_with_fold = df.withColumn("__fold__", F.ntile(n_folds).over(w))

        result: dict[str, dict[int, float]] = {}

        for col in self.categorical_columns_:
            col_result: dict[int, float] = {}

            for fold_id in range(1, n_folds + 1):
                train_part = df_with_fold.filter(F.col("__fold__") != fold_id)
                val_part = df_with_fold.filter(F.col("__fold__") == fold_id)

                # Stats from train portion
                stats_rows = (
                    train_part.groupBy(col)
                    .agg(
                        F.mean(y_col).alias("cat_mean"),
                        F.count(y_col).alias("cat_count"),
                    )
                    .collect()
                )
                fold_map = {}
                for row in stats_rows:
                    cat = row[col]
                    smoothed = (
                        row["cat_count"] * row["cat_mean"] + alpha * global_mean
                    ) / (row["cat_count"] + alpha)
                    fold_map[cat] = smoothed

                # Apply to val rows
                val_rows = val_part.select("__row_id__", col).collect()
                for row in val_rows:
                    cat_val = row[col]
                    encoded = fold_map.get(cat_val, global_mean)
                    col_result[row["__row_id__"]] = encoded

            result[col] = col_result

        return result

    def _fit_frequency_encoding(self, df: SparkDataFrame) -> dict[str, dict[Any, float]]:
        """Compute frequency (proportion) mappings."""
        n = df.count()
        maps: dict[str, dict[Any, float]] = {}
        for col in self.categorical_columns_:
            rows = df.groupBy(col).count().collect()
            maps[col] = {row[col]: row["count"] / n for row in rows}
        return maps

    def _fit_ordinal_encoding(self, df: SparkDataFrame, y_col: str) -> dict[str, dict[Any, int]]:
        """Compute ordinal mappings ordered by target mean."""
        from pyspark.sql import functions as F

        maps: dict[str, dict[Any, int]] = {}
        for col in self.categorical_columns_:
            rows = (
                df.groupBy(col)
                .agg(F.mean(y_col).alias("cat_mean"))
                .orderBy("cat_mean")
                .collect()
            )
            maps[col] = {row[col]: i for i, row in enumerate(rows)}
        return maps

    def _fit_loo_encoding(
        self, df: SparkDataFrame, y_col: str
    ) -> dict[str, dict[Any, tuple[float, int]]]:
        """Compute LOO statistics: (sum_target, count) per category."""
        from pyspark.sql import functions as F

        maps: dict[str, dict[Any, tuple[float, int]]] = {}
        for col in self.categorical_columns_:
            rows = (
                df.groupBy(col)
                .agg(F.sum(y_col).alias("cat_sum"), F.count(y_col).alias("cat_count"))
                .collect()
            )
            maps[col] = {
                row[col]: (float(row["cat_sum"]), int(row["cat_count"])) for row in rows
            }
        return maps

    def _cross_fold_loo_encode(
        self, df: SparkDataFrame, y_col: str
    ) -> dict[str, dict[int, float]]:
        """Compute cross-fold LOO encodings for training data."""
        from pyspark.sql import Window
        from pyspark.sql import functions as F

        global_mean = self.global_mean_
        n_folds = self.config.n_folds

        w = Window.orderBy(F.rand(42))
        df_with_fold = df.withColumn("__fold__", F.ntile(n_folds).over(w))

        result: dict[str, dict[int, float]] = {}

        for col in self.categorical_columns_:
            col_result: dict[int, float] = {}

            for fold_id in range(1, n_folds + 1):
                train_part = df_with_fold.filter(F.col("__fold__") != fold_id)
                val_part = df_with_fold.filter(F.col("__fold__") == fold_id)

                stats_rows = (
                    train_part.groupBy(col)
                    .agg(
                        F.sum(y_col).alias("cat_sum"),
                        F.count(y_col).alias("cat_count"),
                    )
                    .collect()
                )
                fold_stats = {
                    row[col]: (float(row["cat_sum"]), int(row["cat_count"]))
                    for row in stats_rows
                }

                val_rows = val_part.select("__row_id__", col, y_col).collect()
                for row in val_rows:
                    cat_val = row[col]
                    y_val = float(row[y_col])
                    stats = fold_stats.get(cat_val)
                    if stats and stats[1] > 1:
                        loo_val = (stats[0] - y_val) / (stats[1] - 1)
                    else:
                        loo_val = global_mean
                    col_result[row["__row_id__"]] = loo_val

            result[col] = col_result

        return result

    def _fit_woe_encoding(self, df: SparkDataFrame, y_col: str) -> dict[str, dict[Any, float]]:
        """Compute Weight of Evidence mappings for binary classification."""
        from pyspark.sql import functions as F

        # Validate binary target
        unique_count = df.select(y_col).distinct().count()
        if unique_count > 2:
            raise ValueError(
                f"WoE encoding requires binary target. Found {unique_count} unique values."
            )

        total_pos = float(df.filter(F.col(y_col) == 1).count())
        total_neg = float(df.filter(F.col(y_col) == 0).count())
        eps = 1e-8

        maps: dict[str, dict[Any, float]] = {}
        for col in self.categorical_columns_:
            rows = (
                df.groupBy(col)
                .agg(
                    F.sum(y_col).alias("pos_count"),
                    F.count(y_col).alias("total_count"),
                )
                .collect()
            )
            col_map = {}
            for row in rows:
                pos = float(row["pos_count"])
                neg = float(row["total_count"]) - pos
                dist_pos = pos / (total_pos + eps)
                dist_neg = neg / (total_neg + eps)
                woe = np.log((dist_pos + eps) / (dist_neg + eps))
                col_map[row[col]] = float(woe)
            maps[col] = col_map

        return maps

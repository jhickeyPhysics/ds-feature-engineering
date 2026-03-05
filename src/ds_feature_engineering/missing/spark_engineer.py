from __future__ import annotations

import logging
from functools import reduce
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pyspark.sql import DataFrame as SparkDataFrame

from ds_feature_engineering.missing.config import MissingConfig
from ds_feature_engineering.spark_base import SparkBaseFeatureEngineer

logger = logging.getLogger(__name__)


def _is_missing_safe(col_name: str, is_numeric: bool) -> Any:
    """Build a missing check; only uses isnan for numeric types."""
    from pyspark.sql import functions as F

    if is_numeric:
        return F.col(col_name).isNull() | F.isnan(F.col(col_name))
    return F.col(col_name).isNull()


class SparkMissingValueEngineer(SparkBaseFeatureEngineer):
    """Generate features derived from missing-value patterns on Spark DataFrames.

    Spark equivalent of :class:`~ds_feature_engineering.missing.engineer.MissingValueEngineer`.

    Implements:

    1. **Missing indicators** — binary flags per column.
    2. **Row missing count** — total nulls per row.
    3. **Missingness pattern features** — groups of columns always missing
       together encoded as a single binary flag.
    4. **Imputation** — fills remaining nulls (median via ``approxQuantile``,
       mean, mode, or constant).

    Parameters
    ----------
    config : MissingConfig, optional
        Configuration controlling which features are generated.

    Examples
    --------
    >>> from ds_feature_engineering.missing.spark_engineer import SparkMissingValueEngineer
    >>> eng = SparkMissingValueEngineer()
    >>> eng.config.add_indicators
    True
    """

    def __init__(self, config: MissingConfig | None = None) -> None:
        self.config = config or MissingConfig()

    def fit(
        self, df: SparkDataFrame, y_col: str | None = None, **kwargs: Any
    ) -> SparkMissingValueEngineer:
        """Learn missingness statistics from the training data.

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
        >>> from ds_feature_engineering.missing.spark_engineer import SparkMissingValueEngineer
        >>> eng = SparkMissingValueEngineer()
        >>> # eng.fit(spark_df)
        """
        from pyspark.sql import functions as F
        from pyspark.sql import types as T

        df = self._validate_dataframe(df)
        columns = df.columns
        n_rows = df.count()

        # Determine which columns are numeric (for NaN checking)
        self._numeric_flags_: dict[str, bool] = {}
        for c in columns:
            col_type = df.schema[c].dataType
            self._numeric_flags_[c] = isinstance(
                col_type,
                (T.IntegerType, T.LongType, T.FloatType, T.DoubleType, T.ShortType),
            )

        # Compute per-column missing fractions (null + NaN)
        if n_rows > 0:
            missing_exprs = []
            for c in columns:
                expr = F.sum(
                    F.when(_is_missing_safe(c, self._numeric_flags_[c]), 1).otherwise(0)
                ).alias(c)
                missing_exprs.append(expr)
            missing_counts = df.select(*missing_exprs).first()
            missing_fractions = {c: (missing_counts[c] or 0) / n_rows for c in columns}
        else:
            missing_fractions = {c: 0.0 for c in columns}

        # Indicator columns: columns exceeding the threshold
        self.indicator_columns_: list[str] = [
            c
            for c, frac in missing_fractions.items()
            if frac >= self.config.indicator_threshold
        ]

        # Columns with any missing values
        self.missing_any_columns_: list[str] = [
            c for c, frac in missing_fractions.items() if frac > 0
        ]

        # Pattern features
        self.pattern_map_: dict[tuple[str, ...], str] | None = None
        if self.config.add_pattern_features and self.missing_any_columns_:
            self.pattern_map_ = self._learn_patterns(df)

        # Imputation fill values
        self.fill_values_: dict[str, Any] = {}
        if self.config.imputation_strategy is not None:
            self.fill_values_ = self._learn_fill_values(df, columns)

        self.feature_names_in_: list[str] = columns

        logger.info(
            "SparkMissingValueEngineer fitted: %d indicator columns, imputation=%s",
            len(self.indicator_columns_),
            self.config.imputation_strategy,
        )

        return self

    def transform(self, df: SparkDataFrame) -> SparkDataFrame:
        """Apply missing-value feature engineering to *df*.

        Parameters
        ----------
        df : pyspark.sql.DataFrame
            Feature DataFrame (train or test).

        Returns
        -------
        pyspark.sql.DataFrame
            Augmented DataFrame with indicator, count, and pattern
            features appended, and missing values imputed.

        Examples
        --------
        >>> from ds_feature_engineering.missing.spark_engineer import SparkMissingValueEngineer
        >>> eng = SparkMissingValueEngineer()
        >>> # out = eng.fit_transform(spark_df)
        """
        from pyspark.sql import functions as F

        self._check_is_fitted()
        df = self._validate_dataframe(df)
        result = df

        # Column collision check
        new_cols: list[str] = []
        if self.config.add_indicators:
            new_cols.extend(
                f"{col}_missing"
                for col in self.indicator_columns_
                if col in result.columns
            )
        if self.config.add_row_missing_count:
            new_cols.append("missing_count")
        self._warn_column_collisions(result.columns, new_cols)

        # 1. Missing indicators
        if self.config.add_indicators:
            for col in self.indicator_columns_:
                if col in result.columns:
                    is_num = self._numeric_flags_.get(col, False)
                    result = result.withColumn(
                        f"{col}_missing",
                        F.when(_is_missing_safe(col, is_num), F.lit(1))
                        .otherwise(F.lit(0))
                        .cast("tinyint"),
                    )

        # 2. Row-level missing count
        if self.config.add_row_missing_count:
            cols_for_count = [
                c for c in self.missing_any_columns_ if c in result.columns
            ]
            if cols_for_count:
                count_expr = reduce(
                    lambda a, b: a + b,
                    [
                        F.when(
                            _is_missing_safe(c, self._numeric_flags_.get(c, False)),
                            F.lit(1),
                        ).otherwise(F.lit(0))
                        for c in cols_for_count
                    ],
                )
                result = result.withColumn("missing_count", count_expr.cast("smallint"))

        # 3. Pattern features
        if self.config.add_pattern_features and self.pattern_map_:
            result = self._apply_patterns(result)

        # 4. Imputation (replace null and NaN)
        if self.config.imputation_strategy is not None:
            for col, value in self.fill_values_.items():
                if col in result.columns:
                    is_num = self._numeric_flags_.get(col, False)
                    result = result.withColumn(
                        col,
                        F.when(_is_missing_safe(col, is_num), F.lit(value)).otherwise(
                            F.col(col)
                        ),
                    )

        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _learn_patterns(self, df: SparkDataFrame) -> dict[tuple[str, ...], str]:
        """Group columns that are always missing together."""
        from pyspark.sql import functions as F

        cols = self.missing_any_columns_
        null_cols_expr = [
            F.when(
                _is_missing_safe(c, self._numeric_flags_.get(c, False)),
                F.lit(True),
            )
            .otherwise(F.lit(False))
            .alias(c)
            for c in cols
        ]
        null_mask = df.select(*null_cols_expr).collect()

        # Group columns by their missingness vector
        groups: dict[tuple[bool, ...], list[str]] = {}
        for col in cols:
            key = tuple(row[col] for row in null_mask)
            groups.setdefault(key, []).append(col)

        pattern_map: dict[tuple[str, ...], str] = {}
        idx = 0
        for group_cols in groups.values():
            if len(group_cols) >= 2:
                pattern_name = f"missing_pattern_{idx}"
                pattern_map[tuple(sorted(group_cols))] = pattern_name
                idx += 1

        return pattern_map

    def _apply_patterns(self, df: SparkDataFrame) -> SparkDataFrame:
        """Create binary pattern columns from learned groups."""
        from pyspark.sql import functions as F

        if self.pattern_map_ is None:
            return df

        for cols, pattern_name in self.pattern_map_.items():
            present_cols = [c for c in cols if c in df.columns]
            if present_cols:
                all_null_expr = reduce(
                    lambda a, b: a & b,
                    [
                        _is_missing_safe(c, self._numeric_flags_.get(c, False))
                        for c in present_cols
                    ],
                )
                df = df.withColumn(
                    pattern_name,
                    F.when(all_null_expr, F.lit(1)).otherwise(F.lit(0)).cast("tinyint"),
                )

        return df

    def _learn_fill_values(self, df: SparkDataFrame, columns: list[str]) -> dict[str, Any]:
        """Compute per-column fill values from the training set."""
        from pyspark.sql import functions as F

        strategy = self.config.imputation_strategy
        fill: dict[str, Any] = {}

        null_cols = [c for c in self.missing_any_columns_ if c in columns]

        for col in null_cols:
            is_numeric = self._numeric_flags_.get(col, False)

            # For numeric columns, filter out NaN before computing stats
            clean_df = df
            if is_numeric:
                clean_df = df.filter(~F.isnan(F.col(col)))

            if strategy == "median":
                if is_numeric:
                    vals = clean_df.stat.approxQuantile(col, [0.5], 0.001)
                    fill[col] = vals[0] if vals else 0.0
                else:
                    fill[col] = self._compute_mode(clean_df, col)
            elif strategy == "mean":
                if is_numeric:
                    row = clean_df.select(F.mean(col)).first()
                    fill[col] = row[0] if row and row[0] is not None else 0.0
                else:
                    fill[col] = self._compute_mode(clean_df, col)
            elif strategy == "mode":
                fill[col] = self._compute_mode(clean_df, col)
            elif strategy == "constant":
                fill[col] = self.config.fill_value

        return fill

    @staticmethod
    def _compute_mode(df: SparkDataFrame, col: str) -> Any:
        """Compute mode of a column."""
        from pyspark.sql import functions as F

        row = (
            df.filter(F.col(col).isNotNull())
            .groupBy(col)
            .count()
            .orderBy(F.desc("count"))
            .first()
        )
        if row is not None:
            return row[0]
        return None

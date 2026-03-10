from __future__ import annotations

import logging
from itertools import combinations
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pyspark.sql import DataFrame as SparkDataFrame

from ds_feature_engineering.interactions.config import InteractionConfig
from ds_feature_engineering.spark_base import SparkBaseFeatureEngineer

logger = logging.getLogger(__name__)


class SparkInteractionEngineer(SparkBaseFeatureEngineer):
    """Generate pairwise interaction features on Spark DataFrames.

    Spark equivalent of :class:`~ds_feature_engineering.interactions.engineer.InteractionEngineer`.

    Supported operations:

    1. **Multiply** — ``a * b``
    2. **Divide** — ``a / b`` (zero denominators become null)
    3. **Add** — ``a + b``
    4. **Subtract** — ``a - b``
    5. **Ratio-to-sum** — ``a / (a + b)``

    Parameters
    ----------
    config : InteractionConfig, optional
        Controls which operations and column pairs to use.

    Examples
    --------
    >>> from ds_feature_engineering.interactions.spark_engineer import SparkInteractionEngineer
    >>> eng = SparkInteractionEngineer()
    >>> eng.config.operations
    ['multiply', 'divide', 'subtract']
    """

    def __init__(self, config: InteractionConfig | None = None) -> None:
        self.config = config or InteractionConfig()

    def fit(
        self, df: SparkDataFrame, y_col: str | None = None, **kwargs: Any
    ) -> SparkInteractionEngineer:
        """Determine column pairs from training data.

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
        >>> from ds_feature_engineering.interactions.spark_engineer import SparkInteractionEngineer
        >>> eng = SparkInteractionEngineer()
        >>> # eng.fit(spark_df)
        """
        df = self._validate_dataframe(df)
        self.feature_names_in_: list[str] = df.columns
        self.numeric_columns_: list[str] = self._resolve_columns(df)
        self.column_pairs_: list[tuple[str, str]] = self._resolve_pairs()

        logger.info(
            "SparkInteractionEngineer fitted: %d numeric columns, %d pairs, ops=%s",
            len(self.numeric_columns_),
            len(self.column_pairs_),
            self.config.operations,
        )

        return self

    def transform(self, df: SparkDataFrame) -> SparkDataFrame:
        """Apply interaction features to *df*.

        Parameters
        ----------
        df : pyspark.sql.DataFrame
            Feature DataFrame (train or test).

        Returns
        -------
        pyspark.sql.DataFrame
            Original columns plus new interaction feature columns.

        Examples
        --------
        >>> from ds_feature_engineering.interactions.spark_engineer import SparkInteractionEngineer
        >>> eng = SparkInteractionEngineer()
        >>> # out = eng.fit_transform(spark_df)
        """
        from pyspark.sql import functions as F

        self._check_is_fitted()
        df = self._validate_dataframe(df)
        result = df
        cfg = self.config

        # Column collision check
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

            a = F.col(col_a)
            b = F.col(col_b)

            for op in cfg.operations:
                if op == "multiply":
                    result = result.withColumn(f"{col_a}_multiply_{col_b}", a * b)
                elif op == "divide":
                    result = result.withColumn(
                        f"{col_a}_divide_{col_b}",
                        F.when(b == 0, F.lit(None)).otherwise(a / b),
                    )
                elif op == "add":
                    result = result.withColumn(f"{col_a}_add_{col_b}", a + b)
                elif op == "subtract":
                    result = result.withColumn(f"{col_a}_subtract_{col_b}", a - b)

            if cfg.add_ratio_to_sum:
                denom = a + b
                result = result.withColumn(
                    f"{col_a}_ratio_sum_{col_b}",
                    F.when(F.abs(denom) > 1e-12, a / denom).otherwise(F.lit(None)),
                )

        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _resolve_columns(self, df: SparkDataFrame) -> list[str]:
        """Determine which numeric columns to use."""
        from pyspark.sql import types as T

        _numeric_types = (
            T.IntegerType,
            T.LongType,
            T.FloatType,
            T.DoubleType,
            T.ShortType,
        )

        if self.config.columns is not None:
            missing = set(self.config.columns) - set(df.columns)
            if missing:
                raise ValueError(f"Columns not found in DataFrame: {sorted(missing)}")
            return [
                c
                for c in self.config.columns
                if isinstance(df.schema[c].dataType, _numeric_types)
            ]
        return [
            c for c in df.columns if isinstance(df.schema[c].dataType, _numeric_types)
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

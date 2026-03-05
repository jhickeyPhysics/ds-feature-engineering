from __future__ import annotations

import logging
from itertools import combinations_with_replacement
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pyspark.sql import DataFrame as SparkDataFrame

from ds_feature_engineering.spark_base import SparkBaseFeatureEngineer
from ds_feature_engineering.transformations.config import TransformationConfig

logger = logging.getLogger(__name__)


class SparkNumericalTransformer(SparkBaseFeatureEngineer):
    """Generate transformed numerical features on Spark DataFrames.

    Spark equivalent of
    :class:`~ds_feature_engineering.transformations.engineer.NumericalTransformer`.

    Supported transformations:

    1. **Log** — ``log1p(max(x, 0))``
    2. **Power** — Yeo-Johnson via piecewise ``F.when`` chains
       (lambdas fitted on a sample collected to driver).
    3. **Quantile** — skipped with warning (impractical at scale).
    4. **Winsorization** — clips at percentile bounds.
    5. **Binning** — via ``approxQuantile`` bin edges + ``F.when`` chains.
    6. **Polynomial** — pairwise products and squares.

    Parameters
    ----------
    config : TransformationConfig, optional
        Controls which transformations are applied.

    Examples
    --------
    >>> from ds_feature_engineering.transformations.spark_engineer import SparkNumericalTransformer
    >>> eng = SparkNumericalTransformer()
    >>> eng.config.log_transform
    True
    """

    def __init__(self, config: TransformationConfig | None = None) -> None:
        self.config = config or TransformationConfig()

    def fit(
        self, df: SparkDataFrame, y_col: str | None = None, **kwargs: Any
    ) -> SparkNumericalTransformer:
        """Learn transformation parameters from training data.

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
        >>> from ds_feature_engineering.transformations.spark_engineer import (
        ...     SparkNumericalTransformer,
        ... )
        >>> eng = SparkNumericalTransformer()
        >>> # eng.fit(spark_df)
        """
        df = self._validate_dataframe(df)

        self.numeric_columns_: list[str] = self._resolve_columns(df)
        self.feature_names_in_: list[str] = df.columns
        cfg = self.config

        # Power transform: fit sklearn on a sample
        self.power_lambdas_: dict[str, float] | None = None
        if cfg.power_transform and self.numeric_columns_:
            self.power_lambdas_ = self._fit_power_transform(df)

        # Quantile: skip with warning
        if cfg.quantile_transform:
            logger.warning(
                "Quantile transform is not supported in Spark mode — skipping."
            )

        # Winsorization bounds
        self.winsorize_bounds_: dict[str, tuple[float, float]] = {}
        if cfg.winsorize and self.numeric_columns_:
            lo, hi = cfg.winsorize_limits
            for col in self.numeric_columns_:
                bounds = df.stat.approxQuantile(col, [lo, hi], 0.001)
                if len(bounds) == 2:
                    self.winsorize_bounds_[col] = (bounds[0], bounds[1])

        # Binning: compute bin edges
        self.bin_edges_: dict[str, list[float]] | None = None
        if cfg.binning and self.numeric_columns_:
            self.bin_edges_ = self._fit_binning(df)

        # Polynomial feature names (for reference)
        self.poly_feature_names_: list[str] = []
        if cfg.polynomial and self.numeric_columns_:
            cols = self.numeric_columns_
            if cfg.polynomial.interaction_only:
                self.poly_feature_names_ = [
                    f"{a} {b}"
                    for a, b in combinations_with_replacement(cols, 2)
                    if a != b
                ]
            else:
                self.poly_feature_names_ = [
                    f"{a} {b}"
                    for a, b in combinations_with_replacement(cols, 2)
                    if not (
                        a == b and a == cols[0] and len(cols) == 1 and False
                    )  # keep all
                ]
                # Filter out single-column names (original features)
                self.poly_feature_names_ = [
                    name
                    for name in [
                        f"{a} {b}" for a, b in combinations_with_replacement(cols, 2)
                    ]
                    if name.split() != [name]  # always true for pairs
                ]

        logger.info(
            "SparkNumericalTransformer fitted: %d numeric columns",
            len(self.numeric_columns_),
        )

        return self

    def transform(self, df: SparkDataFrame) -> SparkDataFrame:
        """Apply fitted transformations to *df*.

        Parameters
        ----------
        df : pyspark.sql.DataFrame
            Feature DataFrame (train or test).

        Returns
        -------
        pyspark.sql.DataFrame
            Original columns plus new transformed feature columns.

        Examples
        --------
        >>> from ds_feature_engineering.transformations.spark_engineer import (
        ...     SparkNumericalTransformer,
        ... )
        >>> eng = SparkNumericalTransformer()
        >>> # out = eng.fit_transform(spark_df)
        """
        from pyspark.sql import functions as F

        self._check_is_fitted()
        df = self._validate_dataframe(df)
        result = df
        cfg = self.config
        cols = [c for c in self.numeric_columns_ if c in result.columns]

        if not cols:
            return result

        # 1. Log transform
        if cfg.log_transform:
            for col in cols:
                result = result.withColumn(
                    f"{col}_log", F.log1p(F.greatest(F.col(col), F.lit(0)))
                )

        # 2. Power transform (Yeo-Johnson)
        if self.power_lambdas_ is not None:
            for col in cols:
                lmbda = self.power_lambdas_.get(col)
                if lmbda is not None:
                    result = result.withColumn(
                        f"{col}_power", self._yeo_johnson_expr(col, lmbda)
                    )

        # 3. Quantile — skipped

        # 4. Winsorization
        if cfg.winsorize and self.winsorize_bounds_:
            for col in cols:
                if col in self.winsorize_bounds_:
                    lo, hi = self.winsorize_bounds_[col]
                    result = result.withColumn(
                        f"{col}_winsorized",
                        F.greatest(F.least(F.col(col), F.lit(hi)), F.lit(lo)),
                    )

        # 5. Binning
        if self.bin_edges_ is not None:
            for col in cols:
                edges = self.bin_edges_.get(col)
                if edges:
                    result = result.withColumn(
                        f"{col}_bin", self._binning_expr(col, edges)
                    )

        # 6. Polynomial features
        if cfg.polynomial and len(cols) >= 1:
            interaction_only = cfg.polynomial.interaction_only
            pairs = list(combinations_with_replacement(cols, 2))
            for a, b in pairs:
                if interaction_only and a == b:
                    continue
                name = f"{a} {b}"
                result = result.withColumn(name, F.col(a) * F.col(b))

        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _resolve_columns(self, df: SparkDataFrame) -> list[str]:
        """Determine which columns to transform."""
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

    def _fit_power_transform(self, df: SparkDataFrame) -> dict[str, float]:
        """Fit Yeo-Johnson lambdas by sampling to driver."""
        import numpy as np
        from sklearn.preprocessing import PowerTransformer

        sample_size = min(50000, df.count())
        fraction = sample_size / max(df.count(), 1)
        sample_pdf = (
            df.select(*self.numeric_columns_)
            .sample(fraction=min(fraction, 1.0), seed=42)
            .toPandas()
        )

        if sample_pdf.empty:
            return {}

        pt = PowerTransformer(method=self.config.power_transform or "yeo-johnson")
        pt.fit(sample_pdf[self.numeric_columns_].values.astype(np.float64))

        return {
            col: float(lmbda) for col, lmbda in zip(self.numeric_columns_, pt.lambdas_)
        }

    @staticmethod
    def _yeo_johnson_expr(col: str, lmbda: float) -> Any:
        """Build piecewise Yeo-Johnson expression."""
        from pyspark.sql import functions as F

        x = F.col(col)
        eps = 1e-10

        if abs(lmbda) < eps:
            pos_branch = F.log1p(x)
        else:
            pos_branch = (F.pow(x + 1, F.lit(lmbda)) - 1) / F.lit(lmbda)

        if abs(lmbda - 2) < eps:
            neg_branch = -F.log1p(-x)
        else:
            neg_branch = -(F.pow(-x + 1, F.lit(2 - lmbda)) - 1) / F.lit(2 - lmbda)

        return F.when(x >= 0, pos_branch).otherwise(neg_branch)

    def _fit_binning(self, df: SparkDataFrame) -> dict[str, list[float]]:
        """Compute bin edges via approxQuantile."""
        n_bins = self.config.binning.n_bins if self.config.binning else 10
        strategy = self.config.binning.strategy if self.config.binning else "quantile"
        edges: dict[str, list[float]] = {}

        if strategy == "quantile":
            quantiles = [i / n_bins for i in range(1, n_bins)]
            for col in self.numeric_columns_:
                q_vals = df.stat.approxQuantile(col, quantiles, 0.001)
                # Deduplicate edges
                unique_edges = sorted(set(q_vals))
                edges[col] = unique_edges
        else:
            # Uniform strategy
            from pyspark.sql import functions as F

            for col in self.numeric_columns_:
                stats = df.select(
                    F.min(col).alias("lo"), F.max(col).alias("hi")
                ).first()
                if stats and stats["lo"] is not None and stats["hi"] is not None:
                    lo, hi = float(stats["lo"]), float(stats["hi"])
                    step = (hi - lo) / n_bins
                    bin_edges = [lo + step * i for i in range(1, n_bins)]
                    edges[col] = bin_edges

        return edges

    @staticmethod
    def _binning_expr(col: str, edges: list[float]) -> Any:
        """Build a F.when chain for binning."""
        from pyspark.sql import functions as F

        x = F.col(col)
        expr = F.lit(len(edges)).cast("smallint")  # last bin
        for i, edge in enumerate(edges):
            expr = F.when(x <= edge, F.lit(i).cast("smallint")).otherwise(expr)

        return expr

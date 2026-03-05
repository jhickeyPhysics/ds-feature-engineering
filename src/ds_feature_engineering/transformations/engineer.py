from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import (
    KBinsDiscretizer,
    PolynomialFeatures,
    PowerTransformer,
    QuantileTransformer,
)

from ds_feature_engineering.base import BaseFeatureEngineer
from ds_feature_engineering.transformations.config import TransformationConfig

logger = logging.getLogger(__name__)


class NumericalTransformer(BaseFeatureEngineer):
    """Generate transformed numerical features using Kaggle-proven techniques.

    Creates **new columns** for each transformation rather than
    overwriting originals, allowing models to select the most useful
    representation.

    Supported transformations:

    1. **Log** — ``log1p(x)`` for right-skewed features.
    2. **Power** — Yeo-Johnson or Box-Cox normalisation.
    3. **Quantile / Rank** — maps to a normal distribution via ranks.
    4. **Winsorization** — clips outliers at percentile bounds.
    5. **Binning** — discretises into quantile or uniform bins.
    6. **Polynomial** — degree-2+ interaction and power terms.

    Parameters
    ----------
    config : TransformationConfig, optional
        Controls which transformations are applied. Uses sensible
        defaults when omitted.

    Examples
    --------
    >>> import pandas as pd
    >>> df = pd.DataFrame({"x": [1.0, 10.0, 100.0], "y": [2.0, 20.0, 200.0]})
    >>> t = NumericalTransformer()
    >>> out = t.fit_transform(df)
    >>> "x_log" in out.columns
    True
    """

    def __init__(self, config: TransformationConfig | None = None) -> None:
        self.config = config or TransformationConfig()

    def fit(self, X: pd.DataFrame, y: Any = None) -> NumericalTransformer:
        """Learn transformation parameters from training data.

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
        >>> t = NumericalTransformer()
        >>> t.fit(pd.DataFrame({"a": [1.0, 2.0, 3.0]}))
        NumericalTransformer(...)
        """
        X = self._validate_dataframe(X)

        self.numeric_columns_: list[str] = self._resolve_columns(X)
        self.feature_names_in_: list[str] = X.columns.tolist()

        cfg = self.config

        # Power transform
        self.power_transformer_: PowerTransformer | None = None
        if cfg.power_transform and self.numeric_columns_:
            self.power_transformer_ = PowerTransformer(
                method=cfg.power_transform, standardize=True
            )
            self.power_transformer_.fit(X[self.numeric_columns_])

        # Quantile transform
        self.quantile_transformer_: QuantileTransformer | None = None
        if cfg.quantile_transform and self.numeric_columns_:
            self.quantile_transformer_ = QuantileTransformer(
                output_distribution="normal",
                n_quantiles=min(1000, len(X)),
            )
            self.quantile_transformer_.fit(X[self.numeric_columns_])

        # Winsorization bounds
        self.winsorize_bounds_: dict[str, tuple[float, float]] = {}
        if cfg.winsorize and self.numeric_columns_:
            lo, hi = cfg.winsorize_limits
            for col in self.numeric_columns_:
                lower = float(X[col].quantile(lo))
                upper = float(X[col].quantile(hi))
                self.winsorize_bounds_[col] = (lower, upper)

        # Binning
        self.binner_: KBinsDiscretizer | None = None
        if cfg.binning and self.numeric_columns_:
            self.binner_ = KBinsDiscretizer(
                n_bins=cfg.binning.n_bins,
                encode="ordinal",
                strategy=cfg.binning.strategy,
                subsample=None,
            )
            self.binner_.fit(X[self.numeric_columns_])

        # Polynomial features
        self.poly_transformer_: PolynomialFeatures | None = None
        self.poly_feature_names_: list[str] = []
        if cfg.polynomial and self.numeric_columns_:
            self.poly_transformer_ = PolynomialFeatures(
                degree=cfg.polynomial.degree,
                interaction_only=cfg.polynomial.interaction_only,
                include_bias=False,
            )
            self.poly_transformer_.fit(X[self.numeric_columns_])
            self.poly_feature_names_ = [
                name
                for name in self.poly_transformer_.get_feature_names_out(
                    self.numeric_columns_
                )
                if name not in self.numeric_columns_
            ]

        logger.info(
            "NumericalTransformer fitted: %d numeric columns, transforms=%s",
            len(self.numeric_columns_),
            [t for t, on in [
                ("log", cfg.log_transform), ("power", cfg.power_transform),
                ("quantile", cfg.quantile_transform), ("winsorize", cfg.winsorize),
                ("binning", cfg.binning is not None), ("polynomial", cfg.polynomial is not None),
            ] if on],
        )

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply fitted transformations to *X*.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix (train or test).

        Returns
        -------
        pd.DataFrame
            Original columns plus new transformed feature columns.

        Examples
        --------
        >>> import pandas as pd
        >>> t = NumericalTransformer()
        >>> df = pd.DataFrame({"x": [1.0, 10.0, 100.0]})
        >>> out = t.fit_transform(df)
        >>> "x_log" in out.columns
        True
        """
        self._check_is_fitted()
        X = self._validate_dataframe(X)
        result = X.copy()
        cfg = self.config
        cols = [c for c in self.numeric_columns_ if c in result.columns]

        if not cols:
            return result

        # Check for column collisions
        new_cols: list[str] = []
        for col in cols:
            if cfg.log_transform:
                new_cols.append(f"{col}_log")
            if self.power_transformer_ is not None:
                new_cols.append(f"{col}_power")
            if self.quantile_transformer_ is not None:
                new_cols.append(f"{col}_quantile")
            if cfg.winsorize and col in self.winsorize_bounds_:
                new_cols.append(f"{col}_winsorized")
            if self.binner_ is not None:
                new_cols.append(f"{col}_bin")
        self._warn_column_collisions(result.columns, new_cols)

        # 1. Log transform
        if cfg.log_transform:
            for col in cols:
                result[f"{col}_log"] = np.log1p(result[col].clip(lower=0))

        # 2. Power transform
        if self.power_transformer_ is not None:
            powered = self.power_transformer_.transform(result[cols])
            for i, col in enumerate(cols):
                result[f"{col}_power"] = powered[:, i]

        # 3. Quantile transform
        if self.quantile_transformer_ is not None:
            quantiled = self.quantile_transformer_.transform(result[cols])
            for i, col in enumerate(cols):
                result[f"{col}_quantile"] = quantiled[:, i]

        # 4. Winsorization
        if cfg.winsorize and self.winsorize_bounds_:
            for col in cols:
                if col in self.winsorize_bounds_:
                    lo, hi = self.winsorize_bounds_[col]
                    result[f"{col}_winsorized"] = result[col].clip(
                        lower=lo, upper=hi
                    )

        # 5. Binning
        if self.binner_ is not None:
            binned = self.binner_.transform(result[cols])
            for i, col in enumerate(cols):
                result[f"{col}_bin"] = binned[:, i].astype(np.int16)

        # 6. Polynomial features
        if self.poly_transformer_ is not None:
            poly_arr = self.poly_transformer_.transform(result[cols])
            all_names = self.poly_transformer_.get_feature_names_out(cols)
            for name, values in zip(all_names, poly_arr.T, strict=False):
                if name not in cols:
                    result[name] = values

        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _resolve_columns(self, X: pd.DataFrame) -> list[str]:
        """Determine which columns to transform."""
        if self.config.columns is not None:
            missing = set(self.config.columns) - set(X.columns)
            if missing:
                raise ValueError(
                    f"Columns not found in DataFrame: {sorted(missing)}"
                )
            return [
                c
                for c in self.config.columns
                if pd.api.types.is_numeric_dtype(X[c])
            ]
        return [
            c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])
        ]

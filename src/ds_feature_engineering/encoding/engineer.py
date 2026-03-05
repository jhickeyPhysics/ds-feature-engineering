from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from ds_feature_engineering.base import BaseFeatureEngineer
from ds_feature_engineering.constants import NAN_SENTINEL
from ds_feature_engineering.encoding.config import EncodingConfig

logger = logging.getLogger(__name__)


class CategoricalEncoder(BaseFeatureEngineer):
    """Encode categorical features using Kaggle-proven techniques.

    Creates **new columns** for each encoding rather than overwriting
    originals.

    Supported encodings:

    1. **Target encoding** — smoothed category-target mean with
       cross-fold computation to prevent leakage.
    2. **Frequency encoding** — category proportion in training data.
    3. **Ordinal encoding** — integers ordered by target mean.
    4. **Leave-one-out encoding** — target mean excluding current row.
    5. **Weight of Evidence** — log-ratio of positive/negative class
       proportions (binary classification only).

    Parameters
    ----------
    config : EncodingConfig, optional
        Controls which encodings are applied. Uses sensible defaults
        when omitted.

    Examples
    --------
    >>> import pandas as pd
    >>> df = pd.DataFrame({"cat": ["a", "b", "a", "b"], "num": [1, 2, 3, 4]})
    >>> y = pd.Series([0, 1, 1, 0])
    >>> enc = CategoricalEncoder()
    >>> out = enc.fit_transform(df, y)
    >>> "cat_target" in out.columns
    True
    """

    def __init__(self, config: EncodingConfig | None = None) -> None:
        self.config = config or EncodingConfig()

    def fit(
        self, X: pd.DataFrame, y: pd.Series | np.ndarray | None = None
    ) -> CategoricalEncoder:
        """Learn encoding mappings from training data.

        Parameters
        ----------
        X : pd.DataFrame
            Training feature matrix.
        y : pd.Series or np.ndarray
            Target variable. Required for target, ordinal, LOO, and
            WoE encodings.

        Returns
        -------
        self

        Examples
        --------
        >>> import pandas as pd
        >>> enc = CategoricalEncoder()
        >>> enc.fit(pd.DataFrame({"a": ["x", "y"]}), pd.Series([0, 1]))
        CategoricalEncoder(...)
        """
        X = self._validate_dataframe(X)
        cfg = self.config

        needs_target = (
            cfg.target_encode
            or cfg.ordinal_encode
            or cfg.loo_encode
            or cfg.woe_encode
        )
        if needs_target and y is None:
            raise ValueError(
                "y is required for target, ordinal, LOO, or WoE encoding."
            )

        if y is not None:
            y = np.asarray(y, dtype=float)

        self.categorical_columns_: list[str] = self._resolve_columns(X)
        self.feature_names_in_: list[str] = X.columns.tolist()
        self.global_mean_: float = float(y.mean()) if y is not None else 0.0

        # Fill NaN in categorical columns with a sentinel so groupby
        # operations include missing-category rows instead of dropping them.
        X = X.copy()
        for col in self.categorical_columns_:
            if X[col].isna().any():
                logger.info(
                    "Filling NaN in categorical column '%s' with sentinel '%s'",
                    col,
                    NAN_SENTINEL,
                )
                X[col] = X[col].fillna(NAN_SENTINEL)

        # Target encoding mappings (used at transform time for test data)
        self.target_maps_: dict[str, dict[Any, float]] = {}
        if cfg.target_encode and y is not None:
            self.target_maps_ = self._fit_target_encoding(X, y)

        # Cross-fold encoded training values (used only during fit_transform)
        self._train_target_encoded_: pd.DataFrame | None = None
        if cfg.target_encode and y is not None:
            self._train_target_encoded_ = self._cross_fold_target_encode(X, y)

        # Frequency maps
        self.freq_maps_: dict[str, dict[Any, float]] = {}
        if cfg.frequency_encode:
            self.freq_maps_ = self._fit_frequency_encoding(X)

        # Ordinal maps
        self.ordinal_maps_: dict[str, dict[Any, int]] = {}
        if cfg.ordinal_encode and y is not None:
            self.ordinal_maps_ = self._fit_ordinal_encoding(X, y)

        # LOO statistics
        self.loo_maps_: dict[str, dict[Any, tuple[float, int]]] = {}
        self._train_loo_encoded_: pd.DataFrame | None = None
        if cfg.loo_encode and y is not None:
            self.loo_maps_ = self._fit_loo_encoding(X, y)
            self._train_loo_encoded_ = self._cross_fold_loo_encode(X, y)

        # WoE maps
        self.woe_maps_: dict[str, dict[Any, float]] = {}
        if cfg.woe_encode and y is not None:
            self.woe_maps_ = self._fit_woe_encoding(X, y)

        self._is_fit_transform_ = False

        logger.info(
            "CategoricalEncoder fitted: %d categorical columns, encodings=%s",
            len(self.categorical_columns_),
            [e for e, on in [
                ("target", cfg.target_encode), ("frequency", cfg.frequency_encode),
                ("ordinal", cfg.ordinal_encode), ("loo", cfg.loo_encode),
                ("woe", cfg.woe_encode),
            ] if on],
        )

        return self

    def fit_transform(
        self, X: pd.DataFrame, y: pd.Series | np.ndarray | None = None, **fit_params: Any
    ) -> pd.DataFrame:
        """Fit and transform in one step, using cross-fold encoding for training data.

        Parameters
        ----------
        X : pd.DataFrame
            Training feature matrix.
        y : pd.Series or np.ndarray
            Target variable.

        Returns
        -------
        pd.DataFrame
            Augmented DataFrame with encoded features.

        Examples
        --------
        >>> import pandas as pd
        >>> enc = CategoricalEncoder()
        >>> df = pd.DataFrame({"a": ["x", "y", "x", "y"]})
        >>> y = pd.Series([1, 0, 1, 0])
        >>> out = enc.fit_transform(df, y)
        >>> "a_target" in out.columns
        True
        """
        self._is_fit_transform_ = True
        self.fit(X, y)
        result = self.transform(X)
        self._is_fit_transform_ = False
        self._train_target_encoded_ = None
        self._train_loo_encoded_ = None
        return result

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply learned encodings to *X*.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix (train or test).

        Returns
        -------
        pd.DataFrame
            Augmented DataFrame with encoded feature columns.

        Examples
        --------
        >>> import pandas as pd
        >>> enc = CategoricalEncoder()
        >>> enc.fit(pd.DataFrame({"a": ["x", "y", "x"]}), pd.Series([1, 0, 1]))
        CategoricalEncoder(...)
        >>> out = enc.transform(pd.DataFrame({"a": ["x", "y", "z"]}))
        >>> "a_target" in out.columns
        True
        """
        self._check_is_fitted()
        X = self._validate_dataframe(X)
        result = X.copy()
        cfg = self.config
        cols = [c for c in self.categorical_columns_ if c in result.columns]

        # Fill NaN in categorical columns with the same sentinel used in fit
        for col in cols:
            if result[col].isna().any():
                result[col] = result[col].fillna(NAN_SENTINEL)

        # Check for column collisions
        new_cols: list[str] = []
        for col in cols:
            if cfg.target_encode and self.target_maps_:
                new_cols.append(f"{col}_target")
            if cfg.frequency_encode and self.freq_maps_:
                new_cols.append(f"{col}_freq")
            if cfg.ordinal_encode and self.ordinal_maps_:
                new_cols.append(f"{col}_ordinal")
            if cfg.loo_encode and self.loo_maps_:
                new_cols.append(f"{col}_loo")
            if cfg.woe_encode and self.woe_maps_:
                new_cols.append(f"{col}_woe")
        self._warn_column_collisions(result.columns, new_cols)

        # 1. Target encoding
        if cfg.target_encode and self.target_maps_:
            if self._is_fit_transform_ and self._train_target_encoded_ is not None:
                # Use cross-fold values for training data
                for col in cols:
                    col_name = f"{col}_target"
                    if col_name in self._train_target_encoded_.columns:
                        result[col_name] = self._train_target_encoded_[col_name].values
            else:
                # Use global mappings for test data
                for col in cols:
                    result[f"{col}_target"] = (
                        result[col]
                        .map(self.target_maps_.get(col, {}))
                        .fillna(self.global_mean_)
                    )

        # 2. Frequency encoding
        if cfg.frequency_encode and self.freq_maps_:
            for col in cols:
                result[f"{col}_freq"] = (
                    result[col]
                    .map(self.freq_maps_.get(col, {}))
                    .fillna(0.0)
                )

        # 3. Ordinal encoding
        if cfg.ordinal_encode and self.ordinal_maps_:
            for col in cols:
                result[f"{col}_ordinal"] = (
                    result[col]
                    .map(self.ordinal_maps_.get(col, {}))
                    .fillna(-1)
                    .astype(int)
                )

        # 4. LOO encoding
        if cfg.loo_encode and self.loo_maps_:
            if self._is_fit_transform_ and self._train_loo_encoded_ is not None:
                # Use cross-fold LOO values for training data to avoid leakage
                for col in cols:
                    col_name = f"{col}_loo"
                    if col_name in self._train_loo_encoded_.columns:
                        result[col_name] = self._train_loo_encoded_[col_name].values
            else:
                # Use global category means for test data
                for col in cols:
                    mapping = self.loo_maps_.get(col, {})
                    result[f"{col}_loo"] = result[col].map(
                        {k: v[0] / v[1] if v[1] > 0 else self.global_mean_
                         for k, v in mapping.items()}
                    ).fillna(self.global_mean_)

        # 5. WoE encoding
        if cfg.woe_encode and self.woe_maps_:
            for col in cols:
                result[f"{col}_woe"] = (
                    result[col]
                    .map(self.woe_maps_.get(col, {}))
                    .fillna(0.0)
                )

        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _resolve_columns(self, X: pd.DataFrame) -> list[str]:
        """Determine which columns to encode."""
        if self.config.columns is not None:
            missing = set(self.config.columns) - set(X.columns)
            if missing:
                raise ValueError(
                    f"Columns not found in DataFrame: {sorted(missing)}"
                )
            return list(self.config.columns)
        return [
            c
            for c in X.columns
            if not pd.api.types.is_numeric_dtype(X[c])
        ]

    def _fit_target_encoding(
        self, X: pd.DataFrame, y: np.ndarray
    ) -> dict[str, dict[Any, float]]:
        """Compute smoothed target encoding mappings from full training data."""
        alpha = self.config.target_encode_smoothing
        global_mean = self.global_mean_
        maps: dict[str, dict[Any, float]] = {}

        for col in self.categorical_columns_:
            stats = (
                pd.DataFrame({"cat": X[col], "target": y})
                .groupby("cat")["target"]
                .agg(["mean", "count"])
            )
            smoothed = (
                stats["count"] * stats["mean"] + alpha * global_mean
            ) / (stats["count"] + alpha)
            maps[col] = smoothed.to_dict()

        return maps

    def _cross_fold_target_encode(
        self, X: pd.DataFrame, y: np.ndarray
    ) -> pd.DataFrame:
        """Compute cross-fold target encodings for training data."""
        alpha = self.config.target_encode_smoothing
        global_mean = self.global_mean_
        result = pd.DataFrame(index=X.index)

        n_splits = min(self.config.n_folds, len(X))
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

        for col in self.categorical_columns_:
            encoded = pd.Series(np.nan, index=X.index, dtype=float)

            for train_idx, val_idx in kf.split(X):
                train_cats = X[col].iloc[train_idx]
                train_targets = y[train_idx]

                stats = (
                    pd.DataFrame({"cat": train_cats, "target": train_targets})
                    .groupby("cat")["target"]
                    .agg(["mean", "count"])
                )
                smoothed = (
                    stats["count"] * stats["mean"] + alpha * global_mean
                ) / (stats["count"] + alpha)
                fold_map = smoothed.to_dict()

                encoded.iloc[val_idx] = (
                    X[col].iloc[val_idx].map(fold_map).fillna(global_mean).values
                )

            result[f"{col}_target"] = encoded

        return result

    def _fit_frequency_encoding(
        self, X: pd.DataFrame
    ) -> dict[str, dict[Any, float]]:
        """Compute frequency (proportion) mappings."""
        maps: dict[str, dict[Any, float]] = {}
        n = len(X)
        for col in self.categorical_columns_:
            counts = X[col].value_counts()
            maps[col] = (counts / n).to_dict()
        return maps

    def _fit_ordinal_encoding(
        self, X: pd.DataFrame, y: np.ndarray
    ) -> dict[str, dict[Any, int]]:
        """Compute ordinal mappings ordered by target mean."""
        maps: dict[str, dict[Any, int]] = {}
        for col in self.categorical_columns_:
            means = (
                pd.DataFrame({"cat": X[col], "target": y})
                .groupby("cat")["target"]
                .mean()
                .sort_values()
            )
            maps[col] = {cat: i for i, cat in enumerate(means.index)}
        return maps

    def _fit_loo_encoding(
        self, X: pd.DataFrame, y: np.ndarray
    ) -> dict[str, dict[Any, tuple[float, int]]]:
        """Compute LOO statistics: (sum_target, count) per category."""
        maps: dict[str, dict[Any, tuple[float, int]]] = {}
        for col in self.categorical_columns_:
            df = pd.DataFrame({"cat": X[col], "target": y})
            stats = df.groupby("cat")["target"].agg(["sum", "count"])
            maps[col] = {
                cat: (row["sum"], row["count"])
                for cat, row in stats.iterrows()
            }
        return maps

    def _cross_fold_loo_encode(
        self, X: pd.DataFrame, y: np.ndarray
    ) -> pd.DataFrame:
        """Compute cross-fold LOO encodings for training data.

        For each fold, the LOO value for a row is computed as
        ``(category_sum - row_target) / (category_count - 1)``
        using only the training portion of the fold.
        """
        global_mean = self.global_mean_
        result = pd.DataFrame(index=X.index)

        n_splits = min(self.config.n_folds, len(X))
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

        for col in self.categorical_columns_:
            encoded = pd.Series(np.nan, index=X.index, dtype=float)

            for train_idx, val_idx in kf.split(X):
                train_cats = X[col].iloc[train_idx]
                train_targets = y[train_idx]

                stats = (
                    pd.DataFrame({"cat": train_cats, "target": train_targets})
                    .groupby("cat")["target"]
                    .agg(["sum", "count"])
                )

                # For validation rows, compute LOO: (sum - y_i) / (count - 1)
                val_cats = X[col].iloc[val_idx]
                val_targets = y[val_idx]

                cat_sum = val_cats.map(stats["sum"]).fillna(0.0)
                cat_count = val_cats.map(stats["count"]).fillna(0.0)

                loo_values = (cat_sum - val_targets) / (cat_count - 1)
                # Fall back to global mean when count <= 1
                loo_values = loo_values.where(cat_count > 1, global_mean)

                encoded.iloc[val_idx] = loo_values.values

            result[f"{col}_loo"] = encoded

        return result

    def _fit_woe_encoding(
        self, X: pd.DataFrame, y: np.ndarray
    ) -> dict[str, dict[Any, float]]:
        """Compute Weight of Evidence mappings for binary classification."""
        unique_targets = np.unique(y)
        if len(unique_targets) > 2:
            raise ValueError(
                "WoE encoding requires binary target. "
                f"Found {len(unique_targets)} unique values."
            )

        maps: dict[str, dict[Any, float]] = {}
        total_pos = float(y.sum())
        total_neg = float(len(y) - total_pos)

        # Avoid division by zero
        eps = 1e-8

        for col in self.categorical_columns_:
            df = pd.DataFrame({"cat": X[col], "target": y})
            grouped = df.groupby("cat")["target"].agg(["sum", "count"])
            grouped["neg"] = grouped["count"] - grouped["sum"]

            dist_pos = grouped["sum"] / (total_pos + eps)
            dist_neg = grouped["neg"] / (total_neg + eps)

            woe = np.log((dist_pos + eps) / (dist_neg + eps))
            maps[col] = woe.to_dict()

        return maps

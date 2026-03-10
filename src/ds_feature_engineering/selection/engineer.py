from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

from ds_feature_engineering.base import BaseFeatureEngineer
from ds_feature_engineering.selection.config import SelectionConfig
from ds_feature_engineering.types import TaskType

logger = logging.getLogger(__name__)


class FeatureSelector(BaseFeatureEngineer):
    """Select features using Kaggle-proven techniques.

    Identifies and removes redundant, noisy, drifted, or leaky
    features.

    Supported methods:

    1. **High correlation filter** — removes one of correlated pairs.
    2. **Feature importance** — removes low-importance features.
    3. **Null importance** — removes noise via target permutation.
    4. **Mutual information** — removes features with low MI score.
    5. **Adversarial validation** — removes drifted features.
    6. **Target leakage detection** — removes suspiciously correlated
       features.

    Parameters
    ----------
    config : SelectionConfig
        Configuration controlling which selection methods are applied.

    Examples
    --------
    >>> import pandas as pd, numpy as np
    >>> from sklearn.ensemble import RandomForestRegressor
    >>> df = pd.DataFrame(np.random.default_rng(0).normal(size=(100, 5)),
    ...                    columns=[f"f{i}" for i in range(5)])
    >>> y = pd.Series(df["f0"] * 2 + np.random.default_rng(0).normal(0, 0.1, 100))
    >>> sel = FeatureSelector(SelectionConfig(
    ...     correlation_threshold=0.95, task_type="regression",
    ... ))
    >>> out = sel.fit_transform(df, y)
    >>> len(out.columns) <= len(df.columns)
    True
    """

    def __init__(self, config: SelectionConfig) -> None:
        self.config = config

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray | None = None,
        X_test: pd.DataFrame | None = None,
    ) -> FeatureSelector:
        """Identify features to keep based on training data.

        Parameters
        ----------
        X : pd.DataFrame
            Training feature matrix.
        y : pd.Series or np.ndarray
            Target variable. Required for importance, null importance,
            mutual information, and leakage detection.
        X_test : pd.DataFrame, optional
            Test set for adversarial validation.

        Returns
        -------
        self

        Examples
        --------
        >>> import pandas as pd, numpy as np
        >>> sel = FeatureSelector(SelectionConfig(task_type="regression"))
        >>> sel.fit(pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]}),
        ...         pd.Series([1.0, 2.0]))
        FeatureSelector(...)
        """
        X = self._validate_dataframe(X)
        cfg = self.config

        numeric_cols = [
            c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])
        ]
        self.feature_names_in_: list[str] = X.columns.tolist()

        features_to_drop: set[str] = set()

        # 1. High correlation filter
        if cfg.correlation_threshold is not None and len(numeric_cols) > 1:
            corr_drops = self._find_correlated_features(X[numeric_cols])
            features_to_drop.update(corr_drops)
            self.correlated_features_: set[str] = corr_drops
        else:
            self.correlated_features_ = set()

        # 2. Feature importance selection
        self.low_importance_features_: set[str] = set()
        if cfg.importance_estimator is not None and y is not None:
            low_imp = self._find_low_importance_features(X, y, numeric_cols)
            features_to_drop.update(low_imp)
            self.low_importance_features_ = low_imp

        # 3. Null importance
        self.null_importance_features_: set[str] = set()
        if cfg.null_importance and y is not None:
            null_drops = self._find_null_importance_features(X, y, numeric_cols)
            features_to_drop.update(null_drops)
            self.null_importance_features_ = null_drops

        # 4. Mutual information
        self.low_mi_features_: set[str] = set()
        if cfg.mutual_information and y is not None:
            mi_drops = self._find_low_mi_features(X, y, numeric_cols)
            features_to_drop.update(mi_drops)
            self.low_mi_features_ = mi_drops

        # 5. Adversarial validation
        self.drifted_features_: set[str] = set()
        if cfg.adversarial_validation and X_test is not None:
            drifted = self._find_drifted_features(X, X_test, numeric_cols)
            features_to_drop.update(drifted)
            self.drifted_features_ = drifted

        # 6. Leakage detection
        self.leaky_features_: set[str] = set()
        if cfg.leakage_threshold is not None and y is not None:
            leaky = self._find_leaky_features(X, y, numeric_cols)
            features_to_drop.update(leaky)
            self.leaky_features_ = leaky

        self.features_to_keep_: list[str] = [
            c for c in X.columns if c not in features_to_drop
        ]
        self.features_dropped_: set[str] = features_to_drop

        if features_to_drop:
            logger.info(
                "FeatureSelector fitted: dropping %d features — "
                "correlated=%d, low_importance=%d, null_importance=%d, "
                "low_mi=%d, drifted=%d, leaky=%d",
                len(features_to_drop),
                len(self.correlated_features_),
                len(self.low_importance_features_),
                len(self.null_importance_features_),
                len(self.low_mi_features_),
                len(self.drifted_features_),
                len(self.leaky_features_),
            )
        else:
            logger.info("FeatureSelector fitted: no features dropped")

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Keep only selected features.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix.

        Returns
        -------
        pd.DataFrame
            DataFrame with only the selected features.

        Examples
        --------
        >>> import pandas as pd, numpy as np
        >>> sel = FeatureSelector(SelectionConfig(task_type="regression"))
        >>> sel.fit(pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]}),
        ...         pd.Series([1.0, 2.0]))
        FeatureSelector(...)
        >>> out = sel.transform(pd.DataFrame({"a": [5.0], "b": [6.0]}))
        >>> list(out.columns)
        ['a', 'b']
        """
        self._check_is_fitted()
        X = self._validate_dataframe(X)
        available = [c for c in self.features_to_keep_ if c in X.columns]
        return X[available].copy()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _find_correlated_features(self, X: pd.DataFrame) -> set[str]:
        """Find one of each pair exceeding correlation threshold."""
        threshold = self.config.correlation_threshold
        if threshold is None:
            return set()
        corr_matrix = X.corr().abs()
        to_drop: set[str] = set()
        cols = corr_matrix.columns.tolist()
        for i, col_a in enumerate(cols):
            if col_a in to_drop:
                continue
            for col_b in cols[i + 1 :]:
                if col_b in to_drop:
                    continue
                if corr_matrix.loc[col_a, col_b] > threshold:
                    to_drop.add(col_b)
        return to_drop

    def _find_low_importance_features(
        self, X: pd.DataFrame, y: np.ndarray | pd.Series, numeric_cols: list[str]
    ) -> set[str]:
        """Find features below importance threshold."""
        estimator = clone(self.config.importance_estimator)
        estimator.fit(X[numeric_cols], y)
        importances = estimator.feature_importances_
        # Normalise to 0-1
        total = importances.sum()
        if total > 0:
            norm_imp = importances / total
        else:
            norm_imp = importances
        return {
            col
            for col, imp in zip(numeric_cols, norm_imp, strict=False)
            if imp < self.config.importance_threshold
        }

    def _find_null_importance_features(
        self, X: pd.DataFrame, y: np.ndarray | pd.Series, numeric_cols: list[str]
    ) -> set[str]:
        """Find noise features via target permutation."""
        y_arr = np.asarray(y)
        estimator = self.config.importance_estimator
        if estimator is None:
            from sklearn.ensemble import RandomForestRegressor
            estimator = RandomForestRegressor(
                n_estimators=50, max_depth=5,
                random_state=self.config.random_state, n_jobs=-1,
            )

        # Real importances
        model = clone(estimator)
        model.fit(X[numeric_cols], y_arr)
        real_importances = model.feature_importances_

        # Null importances
        rng = np.random.default_rng(self.config.random_state)
        null_importances = np.zeros(
            (self.config.null_importance_rounds, len(numeric_cols))
        )
        for i in range(self.config.null_importance_rounds):
            shuffled_y = rng.permutation(y_arr)
            null_model = clone(estimator)
            null_model.fit(X[numeric_cols], shuffled_y)
            null_importances[i] = null_model.feature_importances_

        # Compare: drop if real importance < percentile of null distribution
        to_drop: set[str] = set()
        for j, col in enumerate(numeric_cols):
            null_threshold = np.percentile(
                null_importances[:, j], self.config.null_importance_percentile
            )
            if real_importances[j] <= null_threshold:
                to_drop.add(col)

        return to_drop

    def _find_low_mi_features(
        self, X: pd.DataFrame, y: np.ndarray | pd.Series, numeric_cols: list[str]
    ) -> set[str]:
        """Find features with low mutual information score."""
        y_arr = np.asarray(y)
        X_num = X[numeric_cols]

        if self.config.task_type == TaskType.BINARY_CLASSIFICATION:
            mi_scores = mutual_info_classif(
                X_num, y_arr, random_state=self.config.random_state
            )
        else:
            mi_scores = mutual_info_regression(
                X_num, y_arr, random_state=self.config.random_state
            )

        self.mi_scores_: dict[str, float] = dict(
            zip(numeric_cols, mi_scores, strict=False)
        )

        return {
            col
            for col, score in zip(numeric_cols, mi_scores, strict=False)
            if score < self.config.mi_threshold
        }

    def _find_drifted_features(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        numeric_cols: list[str],
    ) -> set[str]:
        """Find features that have drifted between train and test."""
        common_cols = [c for c in numeric_cols if c in X_test.columns]
        if not common_cols:
            return set()

        train_data = X_train[common_cols].copy()
        test_data = X_test[common_cols].copy()

        train_data["__is_test__"] = 0
        test_data["__is_test__"] = 1
        combined = pd.concat([train_data, test_data], ignore_index=True)

        adv_target = combined.pop("__is_test__")

        clf = RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            random_state=self.config.random_state,
            n_jobs=-1,
        )
        clf.fit(combined, adv_target)

        importances = clf.feature_importances_

        # Use raw importances — with no drift each feature should
        # have importance near 1/n_features (i.e. random guessing)
        return {
            col
            for col, imp in zip(common_cols, importances, strict=False)
            if imp > self.config.drift_threshold
        }

    def _find_leaky_features(
        self, X: pd.DataFrame, y: np.ndarray | pd.Series, numeric_cols: list[str]
    ) -> set[str]:
        """Find features with suspiciously high target correlation."""
        y_arr = np.asarray(y, dtype=float)
        threshold = self.config.leakage_threshold
        if threshold is None:
            return set()

        leaky: set[str] = set()
        for col in numeric_cols:
            series = X[col].astype(float)
            mask = series.notna() & pd.Series(y_arr, index=X.index).notna()
            if mask.sum() < 2 or series[mask].std() == 0:
                continue
            corr = abs(np.corrcoef(series[mask].values, y_arr[mask])[0, 1])
            if corr >= threshold:
                leaky.add(col)
        return leaky

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pyspark.sql import DataFrame as SparkDataFrame

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

from ds_feature_engineering.selection.config import SelectionConfig
from ds_feature_engineering.spark_base import SparkBaseFeatureEngineer
from ds_feature_engineering.types import TaskType

logger = logging.getLogger(__name__)

_DEFAULT_MAX_SAMPLE = 50000


class SparkFeatureSelector(SparkBaseFeatureEngineer):
    """Select features on Spark DataFrames using Kaggle-proven techniques.

    Spark equivalent of :class:`~ds_feature_engineering.selection.engineer.FeatureSelector`.

    Methods that require sklearn models (importance, null importance,
    mutual information, adversarial validation) sample data to pandas
    on the driver.  The ``max_sample_size`` parameter controls this.

    Native Spark methods:

    - **Correlation filter** — ``df.stat.corr(a, b)``
    - **Leakage detection** — ``df.stat.corr(col, y_col)``

    Parameters
    ----------
    config : SelectionConfig
        Configuration controlling which selection methods are applied.
    max_sample_size : int
        Maximum rows to collect to pandas for sklearn-based methods.

    Examples
    --------
    >>> from ds_feature_engineering.selection.spark_engineer import SparkFeatureSelector
    >>> from ds_feature_engineering.selection.config import SelectionConfig
    >>> sel = SparkFeatureSelector(SelectionConfig(task_type="regression"))
    >>> sel.config.correlation_threshold
    0.95
    """

    def __init__(
        self, config: SelectionConfig, max_sample_size: int = _DEFAULT_MAX_SAMPLE
    ) -> None:
        self.config = config
        self.max_sample_size = max_sample_size

    def fit(
        self,
        df: SparkDataFrame,
        y_col: str | None = None,
        df_test: SparkDataFrame | None = None,
        **kwargs: Any,
    ) -> SparkFeatureSelector:
        """Identify features to keep based on training data.

        Parameters
        ----------
        df : pyspark.sql.DataFrame
            Training feature DataFrame.
        y_col : str, optional
            Name of the target column.
        df_test : pyspark.sql.DataFrame, optional
            Test set for adversarial validation.

        Returns
        -------
        self

        Examples
        --------
        >>> from ds_feature_engineering.selection.spark_engineer import SparkFeatureSelector
        >>> from ds_feature_engineering.selection.config import SelectionConfig
        >>> sel = SparkFeatureSelector(SelectionConfig(task_type="regression"))
        >>> # sel.fit(spark_df, y_col="target")
        """
        from pyspark.sql import types as T

        df = self._validate_dataframe(df)
        cfg = self.config

        _numeric_types = (
            T.IntegerType,
            T.LongType,
            T.FloatType,
            T.DoubleType,
            T.ShortType,
        )
        feature_cols = [c for c in df.columns if c != y_col]
        numeric_cols = [
            c for c in feature_cols if isinstance(df.schema[c].dataType, _numeric_types)
        ]
        self.feature_names_in_: list[str] = feature_cols

        features_to_drop: set[str] = set()

        # 1. Correlation filter (native Spark)
        self.correlated_features_: set[str] = set()
        if cfg.correlation_threshold is not None and len(numeric_cols) > 1:
            corr_drops = self._find_correlated_features(df, numeric_cols)
            features_to_drop.update(corr_drops)
            self.correlated_features_ = corr_drops

        # 2. Feature importance (toPandas sample)
        self.low_importance_features_: set[str] = set()
        if cfg.importance_estimator is not None and y_col is not None:
            low_imp = self._find_low_importance_features(df, y_col, numeric_cols)
            features_to_drop.update(low_imp)
            self.low_importance_features_ = low_imp

        # 3. Null importance (toPandas sample)
        self.null_importance_features_: set[str] = set()
        if cfg.null_importance and y_col is not None:
            null_drops = self._find_null_importance_features(df, y_col, numeric_cols)
            features_to_drop.update(null_drops)
            self.null_importance_features_ = null_drops

        # 4. Mutual information (toPandas sample)
        self.low_mi_features_: set[str] = set()
        if cfg.mutual_information and y_col is not None:
            mi_drops = self._find_low_mi_features(df, y_col, numeric_cols)
            features_to_drop.update(mi_drops)
            self.low_mi_features_ = mi_drops

        # 5. Adversarial validation (toPandas sample)
        self.drifted_features_: set[str] = set()
        if cfg.adversarial_validation and df_test is not None:
            drifted = self._find_drifted_features(df, df_test, numeric_cols)
            features_to_drop.update(drifted)
            self.drifted_features_ = drifted

        # 6. Leakage detection (native Spark)
        self.leaky_features_: set[str] = set()
        if cfg.leakage_threshold is not None and y_col is not None:
            leaky = self._find_leaky_features(df, y_col, numeric_cols)
            features_to_drop.update(leaky)
            self.leaky_features_ = leaky

        self.features_to_keep_: list[str] = [
            c for c in feature_cols if c not in features_to_drop
        ]
        self.features_dropped_: set[str] = features_to_drop

        if features_to_drop:
            logger.info(
                "SparkFeatureSelector fitted: dropping %d features — "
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
            logger.info("SparkFeatureSelector fitted: no features dropped")

        return self

    def transform(self, df: SparkDataFrame) -> SparkDataFrame:
        """Keep only selected features.

        Parameters
        ----------
        df : pyspark.sql.DataFrame
            Feature DataFrame.

        Returns
        -------
        pyspark.sql.DataFrame

        Examples
        --------
        >>> from ds_feature_engineering.selection.spark_engineer import SparkFeatureSelector
        >>> from ds_feature_engineering.selection.config import SelectionConfig
        >>> sel = SparkFeatureSelector(SelectionConfig(task_type="regression"))
        >>> # sel.fit(spark_df, y_col="target")
        >>> # out = sel.transform(test_df)
        """
        self._check_is_fitted()
        df = self._validate_dataframe(df)
        available = [c for c in self.features_to_keep_ if c in df.columns]
        return df.select(*available)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _sample_to_pandas(self, df: SparkDataFrame, columns: list[str]) -> Any:
        """Collect a sample to pandas."""
        n = df.count()
        if n <= self.max_sample_size:
            sample_df = df.select(*columns).toPandas()
        else:
            fraction = self.max_sample_size / n
            sample_df = (
                df.select(*columns).sample(fraction=fraction, seed=42).toPandas()
            )
        logger.info(
            "Collected %d rows to pandas for sklearn-based selection",
            len(sample_df),
        )
        return sample_df

    def _find_correlated_features(self, df: SparkDataFrame, numeric_cols: list[str]) -> set[str]:
        """Find one of each pair exceeding correlation threshold."""
        threshold = self.config.correlation_threshold
        if threshold is None:
            return set()

        to_drop: set[str] = set()
        checked: set[frozenset[str]] = set()

        for i, col_a in enumerate(numeric_cols):
            if col_a in to_drop:
                continue
            for col_b in numeric_cols[i + 1 :]:
                if col_b in to_drop:
                    continue
                pair = frozenset({col_a, col_b})
                if pair in checked:
                    continue
                checked.add(pair)
                corr = abs(df.stat.corr(col_a, col_b))
                if corr > threshold:
                    to_drop.add(col_b)

        return to_drop

    def _find_low_importance_features(
        self, df: SparkDataFrame, y_col: str, numeric_cols: list[str]
    ) -> set[str]:
        """Find features below importance threshold."""
        sample_pdf = self._sample_to_pandas(df, numeric_cols + [y_col])
        estimator = clone(self.config.importance_estimator)
        estimator.fit(sample_pdf[numeric_cols], sample_pdf[y_col])
        importances = estimator.feature_importances_
        total = importances.sum()
        norm_imp = importances / total if total > 0 else importances
        return {
            col
            for col, imp in zip(numeric_cols, norm_imp, strict=False)
            if imp < self.config.importance_threshold
        }

    def _find_null_importance_features(
        self, df: SparkDataFrame, y_col: str, numeric_cols: list[str]
    ) -> set[str]:
        """Find noise features via target permutation."""
        sample_pdf = self._sample_to_pandas(df, numeric_cols + [y_col])
        y_arr = sample_pdf[y_col].values

        estimator = self.config.importance_estimator
        if estimator is None:
            from sklearn.ensemble import RandomForestRegressor

            estimator = RandomForestRegressor(
                n_estimators=50,
                max_depth=5,
                random_state=self.config.random_state,
                n_jobs=-1,
            )

        model = clone(estimator)
        model.fit(sample_pdf[numeric_cols], y_arr)
        real_importances = model.feature_importances_

        rng = np.random.default_rng(self.config.random_state)
        null_importances = np.zeros(
            (self.config.null_importance_rounds, len(numeric_cols))
        )
        for i in range(self.config.null_importance_rounds):
            shuffled_y = rng.permutation(y_arr)
            null_model = clone(estimator)
            null_model.fit(sample_pdf[numeric_cols], shuffled_y)
            null_importances[i] = null_model.feature_importances_

        to_drop: set[str] = set()
        for j, col in enumerate(numeric_cols):
            null_threshold = np.percentile(
                null_importances[:, j], self.config.null_importance_percentile
            )
            if real_importances[j] <= null_threshold:
                to_drop.add(col)

        return to_drop

    def _find_low_mi_features(
        self, df: SparkDataFrame, y_col: str, numeric_cols: list[str]
    ) -> set[str]:
        """Find features with low mutual information score."""
        sample_pdf = self._sample_to_pandas(df, numeric_cols + [y_col])
        y_arr = sample_pdf[y_col].values
        X_num = sample_pdf[numeric_cols]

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
        self, df_train: SparkDataFrame, df_test: SparkDataFrame, numeric_cols: list[str]
    ) -> set[str]:
        """Find features that have drifted between train and test."""
        common_cols = [c for c in numeric_cols if c in df_test.columns]
        if not common_cols:
            return set()

        train_pdf = self._sample_to_pandas(df_train, common_cols)
        test_pdf = self._sample_to_pandas(df_test, common_cols)

        train_pdf["__is_test__"] = 0
        test_pdf["__is_test__"] = 1

        import pandas as pd

        combined = pd.concat([train_pdf, test_pdf], ignore_index=True)
        adv_target = combined.pop("__is_test__")

        clf = RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            random_state=self.config.random_state,
            n_jobs=-1,
        )
        clf.fit(combined, adv_target)
        importances = clf.feature_importances_

        return {
            col
            for col, imp in zip(common_cols, importances, strict=False)
            if imp > self.config.drift_threshold
        }

    def _find_leaky_features(
        self, df: SparkDataFrame, y_col: str, numeric_cols: list[str]
    ) -> set[str]:
        """Find features with suspiciously high target correlation."""
        threshold = self.config.leakage_threshold
        if threshold is None:
            return set()

        leaky: set[str] = set()
        for col in numeric_cols:
            clean = df.select(col, y_col).dropna()
            if clean.count() < 2:
                continue
            corr = clean.stat.corr(col, y_col)
            if corr is not None and abs(corr) >= threshold:
                leaky.add(col)
        return leaky

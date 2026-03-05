from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold

from ds_feature_engineering.base import BaseFeatureEngineer
from ds_feature_engineering.oof.config import OOFConfig
from ds_feature_engineering.types import TaskType

logger = logging.getLogger(__name__)


class OOFEngineer(BaseFeatureEngineer):
    """Generate out-of-fold prediction features from base estimators.

    For each estimator, trains k-fold models and produces a new
    feature column containing the OOF prediction for every training
    row. For test data, predictions are averaged across all k models.

    Parameters
    ----------
    config : OOFConfig
        Configuration specifying estimators, fold count, and task type.

    Examples
    --------
    >>> import pandas as pd
    >>> from sklearn.linear_model import Ridge
    >>> df = pd.DataFrame({"a": range(20), "b": range(20, 40)}, dtype=float)
    >>> y = pd.Series(range(20), dtype=float)
    >>> eng = OOFEngineer(OOFConfig(
    ...     estimators={"ridge": Ridge()}, task_type="regression",
    ... ))
    >>> out = eng.fit_transform(df, y)
    >>> "oof_ridge" in out.columns
    True
    """

    def __init__(self, config: OOFConfig) -> None:
        self.config = config

    def fit(
        self, X: pd.DataFrame, y: pd.Series | np.ndarray | None = None
    ) -> OOFEngineer:
        """Train k-fold models and compute OOF predictions for training data.

        Parameters
        ----------
        X : pd.DataFrame
            Training feature matrix.
        y : pd.Series or np.ndarray
            Target variable (required).

        Returns
        -------
        self

        Examples
        --------
        >>> import pandas as pd
        >>> from sklearn.linear_model import Ridge
        >>> eng = OOFEngineer(OOFConfig(
        ...     estimators={"ridge": Ridge()}, task_type="regression",
        ... ))
        >>> eng.fit(pd.DataFrame({"a": range(10)}, dtype=float), pd.Series(range(10), dtype=float))
        OOFEngineer(...)
        """
        X = self._validate_dataframe(X)
        if y is None:
            raise ValueError("y is required for OOF feature engineering.")

        y_arr = np.asarray(y, dtype=float)
        self.feature_names_in_: list[str] = X.columns.tolist()

        kf = KFold(
            n_splits=self.config.n_folds,
            shuffle=True,
            random_state=self.config.random_state,
        )

        self.fold_models_: dict[str, list[Any]] = {}
        self._oof_predictions_: dict[str, np.ndarray] = {}

        for name, estimator in self.config.estimators.items():
            fold_models: list[Any] = []
            oof_preds = np.full(len(X), np.nan)

            for train_idx, val_idx in kf.split(X):
                model = clone(estimator)
                model.fit(X.iloc[train_idx], y_arr[train_idx])
                fold_models.append(model)

                oof_preds[val_idx] = self._predict(model, X.iloc[val_idx])

            self.fold_models_[name] = fold_models
            self._oof_predictions_[name] = oof_preds

        self._is_fit_transform_ = False

        logger.info(
            "OOFEngineer fitted: %d estimators, %d folds, task=%s",
            len(self.config.estimators),
            self.config.n_folds,
            self.config.task_type.value,
        )

        return self

    def fit_transform(
        self, X: pd.DataFrame, y: pd.Series | np.ndarray | None = None, **fit_params: Any
    ) -> pd.DataFrame:
        """Fit and transform, using OOF predictions for training rows.

        Parameters
        ----------
        X : pd.DataFrame
            Training feature matrix.
        y : pd.Series or np.ndarray
            Target variable.

        Returns
        -------
        pd.DataFrame
            Original columns plus OOF prediction columns.

        Examples
        --------
        >>> import pandas as pd
        >>> from sklearn.linear_model import Ridge
        >>> eng = OOFEngineer(OOFConfig(
        ...     estimators={"ridge": Ridge()}, task_type="regression",
        ... ))
        >>> out = eng.fit_transform(
        ...     pd.DataFrame({"a": range(20)}, dtype=float),
        ...     pd.Series(range(20), dtype=float),
        ... )
        >>> "oof_ridge" in out.columns
        True
        """
        self._is_fit_transform_ = True
        self.fit(X, y)
        result = self.transform(X)
        self._is_fit_transform_ = False
        return result

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply OOF features to *X*.

        For training data (via ``fit_transform``), uses the true OOF
        predictions. For new data, averages predictions across all
        fold models.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix.

        Returns
        -------
        pd.DataFrame
            Original columns plus OOF prediction columns.

        Examples
        --------
        >>> import pandas as pd
        >>> from sklearn.linear_model import Ridge
        >>> eng = OOFEngineer(OOFConfig(
        ...     estimators={"ridge": Ridge()}, task_type="regression",
        ... ))
        >>> eng.fit(pd.DataFrame({"a": range(20)}, dtype=float), pd.Series(range(20), dtype=float))
        OOFEngineer(...)
        >>> test = pd.DataFrame({"a": [100.0, 200.0]})
        >>> out = eng.transform(test)
        >>> "oof_ridge" in out.columns
        True
        """
        self._check_is_fitted()
        X = self._validate_dataframe(X)
        result = X.copy()

        for name in self.fold_models_:
            if self._is_fit_transform_ and name in self._oof_predictions_:
                result[f"oof_{name}"] = self._oof_predictions_[name]
            else:
                preds = np.column_stack([
                    self._predict(model, X)
                    for model in self.fold_models_[name]
                ])
                result[f"oof_{name}"] = preds.mean(axis=1)

        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _predict(self, model: Any, X: pd.DataFrame) -> np.ndarray:
        """Get predictions using the appropriate method for the task type."""
        if self.config.task_type == TaskType.BINARY_CLASSIFICATION:
            if hasattr(model, "predict_proba"):
                return model.predict_proba(X)[:, 1]
            return model.predict(X)
        return model.predict(X)

from __future__ import annotations

import logging
import warnings

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

logger = logging.getLogger(__name__)


class BaseFeatureEngineer(BaseEstimator, TransformerMixin):
    """Base class for all feature engineering transformers.

    Extends scikit-learn's BaseEstimator and TransformerMixin so that
    transformers are compatible with sklearn pipelines and utilities
    such as ``clone``, ``set_params``, and ``get_params``.

    Subclasses must implement ``fit`` and ``transform``.
    """

    def _validate_dataframe(self, X: pd.DataFrame) -> pd.DataFrame:
        """Ensure input is a pandas DataFrame."""
        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                f"Expected pandas DataFrame, got {type(X).__name__}"
            )
        return X

    def _check_is_fitted(self) -> None:
        """Raise ``NotFittedError`` if the transformer has not been fitted."""
        check_is_fitted(self)

    @staticmethod
    def _warn_column_collisions(
        existing: pd.Index, new_columns: list[str]
    ) -> None:
        """Warn if any new column names collide with existing columns."""
        collisions = [c for c in new_columns if c in existing]
        if collisions:
            warnings.warn(
                f"Generated column names collide with existing columns and "
                f"will be overwritten: {collisions}",
                UserWarning,
                stacklevel=3,
            )

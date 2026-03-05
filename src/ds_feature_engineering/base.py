from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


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

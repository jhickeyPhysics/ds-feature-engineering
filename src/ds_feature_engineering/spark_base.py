from __future__ import annotations

import logging
import warnings
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pyspark.sql import DataFrame as SparkDataFrame

logger = logging.getLogger(__name__)


class SparkBaseFeatureEngineer:
    """Base class for all Spark-based feature engineering transformers.

    Provides a ``fit`` / ``transform`` / ``fit_transform`` contract that
    mirrors :class:`BaseFeatureEngineer` but operates on PySpark
    DataFrames instead of pandas.

    Subclasses must implement ``fit`` and ``transform``.

    Examples
    --------
    >>> from ds_feature_engineering.spark_base import SparkBaseFeatureEngineer
    >>> eng = SparkBaseFeatureEngineer()
    >>> eng._check_is_fitted()
    Traceback (most recent call last):
        ...
    RuntimeError: This SparkBaseFeatureEngineer instance is not fitted yet.
    """

    def _validate_dataframe(self, df: SparkDataFrame) -> SparkDataFrame:
        """Ensure input is a PySpark DataFrame.

        Parameters
        ----------
        df : Any
            Input to validate.

        Returns
        -------
        pyspark.sql.DataFrame

        Raises
        ------
        TypeError
            If *df* is not a ``pyspark.sql.DataFrame``.
        """
        from pyspark.sql import DataFrame as SparkDataFrame

        if not isinstance(df, SparkDataFrame):
            raise TypeError(f"Expected pyspark.sql.DataFrame, got {type(df).__name__}")
        return df

    def _check_is_fitted(self) -> None:
        """Raise ``RuntimeError`` if the transformer has not been fitted.

        Checks for any attribute ending with ``_`` (sklearn convention for
        fitted state) that is not a private/dunder attribute.
        """
        fitted_attrs = [
            attr
            for attr in self.__dict__
            if attr.endswith("_")
            and not attr.startswith("__")
            and not attr.startswith("_is_")
        ]
        if not fitted_attrs:
            raise RuntimeError(
                f"This {type(self).__name__} instance is not fitted yet."
            )

    @staticmethod
    def _warn_column_collisions(existing: list[str], new_columns: list[str]) -> None:
        """Warn if any new column names collide with existing columns."""
        existing_set = set(existing)
        collisions = [c for c in new_columns if c in existing_set]
        if collisions:
            warnings.warn(
                f"Generated column names collide with existing columns and "
                f"will be overwritten: {collisions}",
                UserWarning,
                stacklevel=3,
            )

    def fit_transform(
        self, df: SparkDataFrame, y_col: str | None = None, **kwargs: Any
    ) -> SparkDataFrame:
        """Fit and transform in one step.

        Parameters
        ----------
        df : pyspark.sql.DataFrame
            Input DataFrame.
        y_col : str, optional
            Name of the target column.

        Returns
        -------
        pyspark.sql.DataFrame
        """
        self.fit(df, y_col=y_col, **kwargs)
        return self.transform(df)

    def fit(
        self, df: SparkDataFrame, y_col: str | None = None, **kwargs: Any
    ) -> SparkBaseFeatureEngineer:
        """Fit the transformer. Subclasses must override."""
        raise NotImplementedError

    def transform(self, df: SparkDataFrame) -> SparkDataFrame:
        """Transform the DataFrame. Subclasses must override."""
        raise NotImplementedError

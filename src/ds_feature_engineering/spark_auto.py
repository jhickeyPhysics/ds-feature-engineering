from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, Field

from ds_feature_engineering.aggregations.config import AggregationConfig
from ds_feature_engineering.encoding.config import EncodingConfig
from ds_feature_engineering.interactions.config import InteractionConfig
from ds_feature_engineering.missing.config import MissingConfig
from ds_feature_engineering.selection.config import SelectionConfig
from ds_feature_engineering.spark_base import SparkBaseFeatureEngineer
from ds_feature_engineering.transformations.config import TransformationConfig

logger = logging.getLogger(__name__)


class SparkAutoConfig(BaseModel):
    """Configuration for the Spark automatic feature engineering pipeline.

    Same sub-configs as ``AutoConfig`` but without the ``oof`` field.
    OOF is not supported on Spark (sklearn k-fold doesn't translate).

    Parameters
    ----------
    missing : MissingConfig or None
        Missing value handling configuration.
    encoding : EncodingConfig or None
        Categorical encoding configuration.
    transformations : TransformationConfig or None
        Numerical transformation configuration.
    aggregations : AggregationConfig or None
        Group-by aggregation configuration.
    interactions : InteractionConfig or None
        Pairwise interaction configuration.
    selection : SelectionConfig or None
        Feature selection configuration.

    Examples
    --------
    >>> cfg = SparkAutoConfig(missing=MissingConfig())
    >>> cfg.encoding is None
    True
    """

    model_config = {"arbitrary_types_allowed": True}

    missing: MissingConfig | None = Field(
        default_factory=MissingConfig,
        description="Missing value handling. None to skip.",
    )
    encoding: EncodingConfig | None = Field(
        default=None,
        description="Categorical encoding. None to skip.",
    )
    transformations: TransformationConfig | None = Field(
        default=None,
        description="Numerical transformations. None to skip.",
    )
    aggregations: AggregationConfig | None = Field(
        default=None,
        description="Group-by aggregations. None to skip.",
    )
    interactions: InteractionConfig | None = Field(
        default=None,
        description="Pairwise interactions. None to skip.",
    )
    selection: SelectionConfig | None = Field(
        default=None,
        description="Feature selection. None to skip.",
    )


class SparkAutoFeatureEngineer(SparkBaseFeatureEngineer):
    """Orchestrate all Spark feature engineering modules in a single pipeline.

    Applies modules in a logical order:

    1. Missing value handling
    2. Categorical encoding
    3. Numerical transformations
    4. Group-by aggregations
    5. Pairwise interactions
    6. Feature selection

    OOF is **not** supported in Spark mode.

    Parameters
    ----------
    config : SparkAutoConfig
        Configuration controlling which modules are applied.

    Examples
    --------
    >>> from ds_feature_engineering.spark_auto import SparkAutoConfig, SparkAutoFeatureEngineer
    >>> eng = SparkAutoFeatureEngineer(SparkAutoConfig())
    >>> eng.config.missing is not None
    True
    """

    def __init__(self, config: SparkAutoConfig | None = None) -> None:
        self.config = config or SparkAutoConfig()

    def fit(
        self,
        df: Any,
        y_col: str | None = None,
        df_test: Any | None = None,
        **kwargs: Any,
    ) -> SparkAutoFeatureEngineer:
        """Fit all configured modules sequentially on training data.

        Parameters
        ----------
        df : pyspark.sql.DataFrame
            Training feature DataFrame.
        y_col : str, optional
            Name of the target column.
        df_test : pyspark.sql.DataFrame, optional
            Test set for adversarial validation in feature selection.

        Returns
        -------
        self

        Examples
        --------
        >>> from ds_feature_engineering.spark_auto import SparkAutoConfig, SparkAutoFeatureEngineer
        >>> eng = SparkAutoFeatureEngineer(SparkAutoConfig())
        >>> # eng.fit(spark_df, y_col="target")
        """
        from ds_feature_engineering.aggregations.spark_engineer import (
            SparkAggregationEngineer,
        )
        from ds_feature_engineering.encoding.spark_engineer import (
            SparkCategoricalEncoder,
        )
        from ds_feature_engineering.interactions.spark_engineer import (
            SparkInteractionEngineer,
        )
        from ds_feature_engineering.missing.spark_engineer import (
            SparkMissingValueEngineer,
        )
        from ds_feature_engineering.selection.spark_engineer import (
            SparkFeatureSelector,
        )
        from ds_feature_engineering.transformations.spark_engineer import (
            SparkNumericalTransformer,
        )

        df = self._validate_dataframe(df)
        cfg = self.config

        current = df

        # 1. Missing
        self.missing_engineer_: SparkMissingValueEngineer | None = None
        if cfg.missing is not None:
            eng = SparkMissingValueEngineer(cfg.missing)
            eng.fit(current)
            current = eng.transform(current)
            if df_test is not None:
                df_test = eng.transform(df_test)
            self.missing_engineer_ = eng

        # 2. Encoding
        self.encoding_engineer_: SparkCategoricalEncoder | None = None
        if cfg.encoding is not None:
            eng = SparkCategoricalEncoder(cfg.encoding)
            if self._is_fit_transform_:
                current = eng.fit_transform(current, y_col=y_col)
            else:
                eng.fit(current, y_col=y_col)
                current = eng.transform(current)
            if df_test is not None:
                df_test = eng.transform(df_test)
            self.encoding_engineer_ = eng

        # 3. Transformations
        self.transformations_engineer_: SparkNumericalTransformer | None = None
        if cfg.transformations is not None:
            eng = SparkNumericalTransformer(cfg.transformations)
            eng.fit(current)
            current = eng.transform(current)
            if df_test is not None:
                df_test = eng.transform(df_test)
            self.transformations_engineer_ = eng

        # 4. Aggregations
        self.aggregations_engineer_: SparkAggregationEngineer | None = None
        if cfg.aggregations is not None:
            eng = SparkAggregationEngineer(cfg.aggregations)
            eng.fit(current)
            current = eng.transform(current)
            if df_test is not None:
                df_test = eng.transform(df_test)
            self.aggregations_engineer_ = eng

        # 5. Interactions
        self.interactions_engineer_: SparkInteractionEngineer | None = None
        if cfg.interactions is not None:
            eng = SparkInteractionEngineer(cfg.interactions)
            eng.fit(current)
            current = eng.transform(current)
            if df_test is not None:
                df_test = eng.transform(df_test)
            self.interactions_engineer_ = eng

        # 6. Selection
        self.selection_engineer_: SparkFeatureSelector | None = None
        if cfg.selection is not None:
            eng = SparkFeatureSelector(cfg.selection)
            eng.fit(current, y_col=y_col, df_test=df_test)
            current = eng.transform(current)
            self.selection_engineer_ = eng

        self.feature_names_out_: list[str] = current.columns
        self._fit_result_ = current

        logger.info(
            "SparkAutoFeatureEngineer fitted: %d input cols -> %d output cols",
            len(df.columns),
            len(self.feature_names_out_),
        )

        return self

    def fit_transform(
        self,
        df: Any,
        y_col: str | None = None,
        df_test: Any | None = None,
        **kwargs: Any,
    ) -> Any:
        """Fit all modules and return the transformed training data.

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
        pyspark.sql.DataFrame

        Examples
        --------
        >>> from ds_feature_engineering.spark_auto import SparkAutoConfig, SparkAutoFeatureEngineer
        >>> eng = SparkAutoFeatureEngineer(SparkAutoConfig())
        >>> # out = eng.fit_transform(spark_df, y_col="target")
        """
        self._is_fit_transform_ = True
        self.fit(df, y_col=y_col, df_test=df_test)
        self._is_fit_transform_ = False
        result = self._fit_result_
        del self._fit_result_
        return result

    def transform(self, df: Any) -> Any:
        """Apply all fitted modules to new data.

        Parameters
        ----------
        df : pyspark.sql.DataFrame
            Feature DataFrame.

        Returns
        -------
        pyspark.sql.DataFrame

        Examples
        --------
        >>> from ds_feature_engineering.spark_auto import SparkAutoConfig, SparkAutoFeatureEngineer
        >>> eng = SparkAutoFeatureEngineer(SparkAutoConfig())
        >>> # eng.fit(spark_df, y_col="target")
        >>> # out = eng.transform(test_df)
        """
        self._check_is_fitted()
        df = self._validate_dataframe(df)
        current = df

        if self.missing_engineer_ is not None:
            current = self.missing_engineer_.transform(current)

        if self.encoding_engineer_ is not None:
            current = self.encoding_engineer_.transform(current)

        if self.transformations_engineer_ is not None:
            current = self.transformations_engineer_.transform(current)

        if self.aggregations_engineer_ is not None:
            current = self.aggregations_engineer_.transform(current)

        if self.interactions_engineer_ is not None:
            current = self.interactions_engineer_.transform(current)

        if self.selection_engineer_ is not None:
            current = self.selection_engineer_.transform(current)

        return current

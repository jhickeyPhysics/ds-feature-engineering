from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pyspark.sql import DataFrame as SparkDataFrame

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
        df: SparkDataFrame,
        y_col: str | None = None,
        df_test: SparkDataFrame | None = None,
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

        # Modules 1-5: standard fit/transform pipeline
        # (config_attr, engineer_class, attr_name, uses_y_col, use_fit_transform)
        _modules: list[tuple[str, type, str, bool, bool]] = [
            ("missing", SparkMissingValueEngineer, "missing_engineer_", False, False),
            ("encoding", SparkCategoricalEncoder, "encoding_engineer_", True, True),
            ("transformations", SparkNumericalTransformer,
             "transformations_engineer_", False, False),
            ("aggregations", SparkAggregationEngineer, "aggregations_engineer_", False, False),
            ("interactions", SparkInteractionEngineer, "interactions_engineer_", False, False),
        ]

        for config_attr, engineer_cls, attr_name, uses_y, use_ft in _modules:
            sub_cfg = getattr(cfg, config_attr)
            setattr(self, attr_name, None)
            if sub_cfg is not None:
                eng = engineer_cls(sub_cfg)
                if use_ft and self._is_fit_transform_:
                    current = eng.fit_transform(current, y_col=y_col)
                elif uses_y:
                    eng.fit(current, y_col=y_col)
                    current = eng.transform(current)
                else:
                    eng.fit(current)
                    current = eng.transform(current)
                if df_test is not None:
                    df_test = eng.transform(df_test)
                setattr(self, attr_name, eng)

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
        df: SparkDataFrame,
        y_col: str | None = None,
        df_test: SparkDataFrame | None = None,
        **kwargs: Any,
    ) -> SparkDataFrame:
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

    def transform(self, df: SparkDataFrame) -> SparkDataFrame:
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

        for attr_name in (
            "missing_engineer_",
            "encoding_engineer_",
            "transformations_engineer_",
            "aggregations_engineer_",
            "interactions_engineer_",
            "selection_engineer_",
        ):
            eng = getattr(self, attr_name, None)
            if eng is not None:
                current = eng.transform(current)

        return current

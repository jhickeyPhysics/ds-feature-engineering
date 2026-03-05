from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from ds_feature_engineering.aggregations.config import AggregationConfig
from ds_feature_engineering.aggregations.engineer import AggregationEngineer
from ds_feature_engineering.base import BaseFeatureEngineer
from ds_feature_engineering.encoding.config import EncodingConfig
from ds_feature_engineering.encoding.engineer import CategoricalEncoder
from ds_feature_engineering.interactions.config import InteractionConfig
from ds_feature_engineering.interactions.engineer import InteractionEngineer
from ds_feature_engineering.missing.config import MissingConfig
from ds_feature_engineering.missing.engineer import MissingValueEngineer
from ds_feature_engineering.oof.config import OOFConfig
from ds_feature_engineering.oof.engineer import OOFEngineer
from ds_feature_engineering.selection.config import SelectionConfig
from ds_feature_engineering.selection.engineer import FeatureSelector
from ds_feature_engineering.transformations.config import TransformationConfig
from ds_feature_engineering.transformations.engineer import NumericalTransformer

logger = logging.getLogger(__name__)


class AutoConfig(BaseModel):
    """Configuration for the automatic feature engineering pipeline.

    Each sub-config controls a module. Set a config to ``None`` to skip
    that module entirely. Only ``missing`` is enabled by default.

    Parameters
    ----------
    missing : MissingConfig or None
        Missing value handling configuration.
    encoding : EncodingConfig or None
        Categorical encoding configuration.
    transformations : TransformationConfig or None
        Numerical transformation configuration.
    aggregations : AggregationConfig or None
        Group-by aggregation configuration. Requires ``group_by_columns``.
    interactions : InteractionConfig or None
        Pairwise interaction configuration.
    oof : OOFConfig or None
        Out-of-fold prediction configuration.
    selection : SelectionConfig or None
        Feature selection configuration.

    Examples
    --------
    >>> from ds_feature_engineering.missing.config import MissingConfig
    >>> cfg = AutoConfig(missing=MissingConfig())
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
    oof: OOFConfig | None = Field(
        default=None,
        description="Out-of-fold predictions. None to skip.",
    )
    selection: SelectionConfig | None = Field(
        default=None,
        description="Feature selection. None to skip.",
    )


class AutoFeatureEngineer(BaseFeatureEngineer):
    """Orchestrate all feature engineering modules in a single pipeline.

    Applies modules in a logical order:

    1. Missing value handling
    2. Categorical encoding
    3. Numerical transformations
    4. Group-by aggregations
    5. Pairwise interactions
    6. Out-of-fold predictions
    7. Feature selection

    Each step only runs if its config is provided (not ``None``).

    Parameters
    ----------
    config : AutoConfig
        Configuration controlling which modules are applied.

    Examples
    --------
    >>> import pandas as pd, numpy as np
    >>> from ds_feature_engineering.missing.config import MissingConfig
    >>> df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [4.0, 5.0, 6.0]})
    >>> y = pd.Series([1.0, 2.0, 3.0])
    >>> eng = AutoFeatureEngineer(AutoConfig(missing=MissingConfig()))
    >>> out = eng.fit_transform(df, y)
    >>> out.isna().sum().sum() == 0
    True
    """

    def __init__(self, config: AutoConfig | None = None) -> None:
        self.config = config or AutoConfig()

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray | None = None,
        X_test: pd.DataFrame | None = None,
    ) -> AutoFeatureEngineer:
        """Fit all configured modules sequentially on training data.

        Parameters
        ----------
        X : pd.DataFrame
            Training feature matrix.
        y : pd.Series or np.ndarray, optional
            Target variable. Required for encoding, OOF, and selection.
        X_test : pd.DataFrame, optional
            Test set for adversarial validation in feature selection.

        Returns
        -------
        self

        Examples
        --------
        >>> import pandas as pd
        >>> eng = AutoFeatureEngineer(AutoConfig())
        >>> eng.fit(pd.DataFrame({"a": [1.0, 2.0]}), pd.Series([1.0, 2.0]))
        AutoFeatureEngineer(...)
        """
        X = self._validate_dataframe(X)
        cfg = self.config

        current_X = X.copy()
        current_X_test = X_test.copy() if X_test is not None else None

        # 1. Missing
        self.missing_engineer_: MissingValueEngineer | None = None
        if cfg.missing is not None:
            eng = MissingValueEngineer(cfg.missing)
            eng.fit(current_X)
            current_X = eng.transform(current_X)
            if current_X_test is not None:
                current_X_test = eng.transform(current_X_test)
            self.missing_engineer_ = eng

        # 2. Encoding
        self.encoding_engineer_: CategoricalEncoder | None = None
        if cfg.encoding is not None:
            eng = CategoricalEncoder(cfg.encoding)
            eng.fit(current_X, y)
            current_X = eng.transform(current_X)
            if current_X_test is not None:
                current_X_test = eng.transform(current_X_test)
            self.encoding_engineer_ = eng

        # 3. Transformations
        self.transformations_engineer_: NumericalTransformer | None = None
        if cfg.transformations is not None:
            eng = NumericalTransformer(cfg.transformations)
            eng.fit(current_X)
            current_X = eng.transform(current_X)
            if current_X_test is not None:
                current_X_test = eng.transform(current_X_test)
            self.transformations_engineer_ = eng

        # 4. Aggregations
        self.aggregations_engineer_: AggregationEngineer | None = None
        if cfg.aggregations is not None:
            eng = AggregationEngineer(cfg.aggregations)
            eng.fit(current_X)
            current_X = eng.transform(current_X)
            if current_X_test is not None:
                current_X_test = eng.transform(current_X_test)
            self.aggregations_engineer_ = eng

        # 5. Interactions
        self.interactions_engineer_: InteractionEngineer | None = None
        if cfg.interactions is not None:
            eng = InteractionEngineer(cfg.interactions)
            eng.fit(current_X)
            current_X = eng.transform(current_X)
            if current_X_test is not None:
                current_X_test = eng.transform(current_X_test)
            self.interactions_engineer_ = eng

        # 6. OOF — needs y and uses fit_transform for train data
        self.oof_engineer_: OOFEngineer | None = None
        self._oof_train_result_: pd.DataFrame | None = None
        if cfg.oof is not None and y is not None:
            eng = OOFEngineer(cfg.oof)
            self._oof_train_result_ = eng.fit_transform(current_X, y)
            current_X = self._oof_train_result_
            if current_X_test is not None:
                current_X_test = eng.transform(current_X_test)
            self.oof_engineer_ = eng

        # 7. Selection
        self.selection_engineer_: FeatureSelector | None = None
        if cfg.selection is not None:
            eng = FeatureSelector(cfg.selection)
            eng.fit(current_X, y, X_test=current_X_test)
            current_X = eng.transform(current_X)
            self.selection_engineer_ = eng

        self._is_fit_transform_ = False
        self.feature_names_out_: list[str] = current_X.columns.tolist()
        # Store final transformed training data for fit_transform to reuse
        self._fit_result_: pd.DataFrame = current_X

        logger.info(
            "AutoFeatureEngineer fitted: %d input cols -> %d output cols",
            len(X.columns),
            len(self.feature_names_out_),
        )

        return self

    def fit_transform(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray | None = None,
        X_test: pd.DataFrame | None = None,
        **fit_params: Any,
    ) -> pd.DataFrame:
        """Fit all modules and return the transformed training data.

        Parameters
        ----------
        X : pd.DataFrame
            Training feature matrix.
        y : pd.Series or np.ndarray, optional
            Target variable.
        X_test : pd.DataFrame, optional
            Test set for adversarial validation.

        Returns
        -------
        pd.DataFrame
            Fully engineered training features.

        Examples
        --------
        >>> import pandas as pd, numpy as np
        >>> eng = AutoFeatureEngineer(AutoConfig())
        >>> out = eng.fit_transform(
        ...     pd.DataFrame({"a": [1.0, np.nan, 3.0]}),
        ...     pd.Series([1.0, 2.0, 3.0]),
        ... )
        >>> out.isna().sum().sum() == 0
        True
        """
        self._is_fit_transform_ = True
        self.fit(X, y, X_test=X_test)
        self._is_fit_transform_ = False
        result = self._fit_result_
        # Free reference to avoid holding large DataFrame in memory
        del self._fit_result_
        return result

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply all fitted modules to new data.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix.

        Returns
        -------
        pd.DataFrame
            Fully engineered features.

        Examples
        --------
        >>> import pandas as pd
        >>> eng = AutoFeatureEngineer(AutoConfig())
        >>> eng.fit(pd.DataFrame({"a": [1.0, 2.0]}), pd.Series([1.0, 2.0]))
        AutoFeatureEngineer(...)
        >>> out = eng.transform(pd.DataFrame({"a": [3.0]}))
        >>> list(out.columns)
        ['a']
        """
        self._check_is_fitted()
        X = self._validate_dataframe(X)
        current = X.copy()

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

        # OOF: during fit_transform use stored train result, otherwise average
        if self.oof_engineer_ is not None:
            if self._is_fit_transform_ and self._oof_train_result_ is not None:
                current = self._oof_train_result_
            else:
                current = self.oof_engineer_.transform(current)

        if self.selection_engineer_ is not None:
            current = self.selection_engineer_.transform(current)

        return current

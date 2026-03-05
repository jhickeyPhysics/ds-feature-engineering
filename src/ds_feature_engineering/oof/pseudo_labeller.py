from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold

from ds_feature_engineering.base import BaseFeatureEngineer
from ds_feature_engineering.oof.config import PseudoLabelConfig
from ds_feature_engineering.types import TaskType

logger = logging.getLogger(__name__)


class PseudoLabeller(BaseFeatureEngineer):
    """Generate pseudo labels for unlabelled data and merge with training set.

    Trains models on labelled data using k-fold, predicts on unlabelled
    data, filters by confidence, and returns an augmented training set.

    Parameters
    ----------
    config : PseudoLabelConfig
        Configuration specifying the estimator, task type, and
        confidence threshold.

    Examples
    --------
    >>> import pandas as pd
    >>> from sklearn.linear_model import Ridge
    >>> from ds_feature_engineering.oof.config import PseudoLabelConfig
    >>> labeller = PseudoLabeller(PseudoLabelConfig(
    ...     estimator=Ridge(), task_type="regression", confidence_threshold=0.0,
    ... ))
    >>> X_train = pd.DataFrame({"a": range(20)}, dtype=float)
    >>> y_train = pd.Series(range(20), dtype=float)
    >>> X_unlabelled = pd.DataFrame({"a": [100.0, 200.0]})
    >>> X_aug, y_aug = labeller.generate(X_train, y_train, X_unlabelled)
    >>> len(X_aug) > len(X_train)
    True
    """

    def __init__(self, config: PseudoLabelConfig) -> None:
        self.config = config

    def generate(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series | np.ndarray,
        X_unlabelled: pd.DataFrame,
    ) -> tuple[pd.DataFrame, np.ndarray]:
        """Generate pseudo labels and return augmented training data.

        Parameters
        ----------
        X_train : pd.DataFrame
            Labelled training features.
        y_train : pd.Series or np.ndarray
            Training labels.
        X_unlabelled : pd.DataFrame
            Unlabelled data to pseudo-label.

        Returns
        -------
        tuple[pd.DataFrame, np.ndarray]
            ``(X_augmented, y_augmented)`` containing the original
            training data plus pseudo-labelled rows that passed the
            confidence filter.

        Examples
        --------
        >>> import pandas as pd
        >>> from sklearn.linear_model import Ridge
        >>> from ds_feature_engineering.oof.config import PseudoLabelConfig
        >>> labeller = PseudoLabeller(PseudoLabelConfig(
        ...     estimator=Ridge(), task_type="regression", confidence_threshold=0.0,
        ... ))
        >>> X_aug, y_aug = labeller.generate(
        ...     pd.DataFrame({"a": range(20)}, dtype=float),
        ...     pd.Series(range(20), dtype=float),
        ...     pd.DataFrame({"a": [100.0]}),
        ... )
        >>> len(y_aug) == 21
        True
        """
        self._validate_dataframe(X_train)
        self._validate_dataframe(X_unlabelled)

        y_arr = np.asarray(y_train, dtype=float)
        cfg = self.config

        # Train fold models
        kf = KFold(
            n_splits=cfg.n_folds,
            shuffle=True,
            random_state=cfg.random_state,
        )
        fold_models: list[Any] = []
        for train_idx, _val_idx in kf.split(X_train):
            model = clone(cfg.estimator)
            model.fit(X_train.iloc[train_idx], y_arr[train_idx])
            fold_models.append(model)

        self.fold_models_ = fold_models

        # Predict on unlabelled data (average across folds)
        if cfg.task_type == TaskType.BINARY_CLASSIFICATION:
            pseudo_labels, confidence = self._predict_classification(
                fold_models, X_unlabelled
            )
            mask = confidence >= cfg.confidence_threshold
        else:
            pseudo_labels, confidence = self._predict_regression(
                fold_models, X_unlabelled
            )
            # For regression, threshold=0 means include all
            if cfg.confidence_threshold == 0.0:
                mask = np.ones(len(X_unlabelled), dtype=bool)
            else:
                # Lower std = higher confidence; normalise std to [0, 1]
                # and include rows where normalised confidence >= threshold
                max_std = confidence.max() if confidence.max() > 0 else 1.0
                norm_confidence = 1.0 - (confidence / max_std)
                mask = norm_confidence >= cfg.confidence_threshold

        # Filter and merge
        X_pseudo = X_unlabelled[mask].reset_index(drop=True)
        y_pseudo = pseudo_labels[mask]

        X_augmented = pd.concat(
            [X_train.reset_index(drop=True), X_pseudo], ignore_index=True
        )
        y_augmented = np.concatenate([y_arr, y_pseudo])

        logger.info(
            "PseudoLabeller: %d/%d unlabelled rows passed confidence filter "
            "(threshold=%.2f), augmented dataset has %d rows",
            len(X_pseudo),
            len(X_unlabelled),
            cfg.confidence_threshold,
            len(X_augmented),
        )

        return X_augmented, y_augmented

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _predict_classification(
        self, models: list[Any], X: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict class labels and confidence for classification."""
        proba_stack = np.column_stack([
            m.predict_proba(X)[:, 1] if hasattr(m, "predict_proba")
            else m.predict(X)
            for m in models
        ])
        avg_proba = proba_stack.mean(axis=1)
        labels = (avg_proba >= 0.5).astype(float)
        confidence = np.maximum(avg_proba, 1.0 - avg_proba)
        return labels, confidence

    def _predict_regression(
        self, models: list[Any], X: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict values and confidence (inverse std) for regression."""
        pred_stack = np.column_stack([m.predict(X) for m in models])
        avg_pred = pred_stack.mean(axis=1)
        std_pred = pred_stack.std(axis=1)
        return avg_pred, std_pred

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression, Ridge

from ds_feature_engineering.oof.config import PseudoLabelConfig
from ds_feature_engineering.oof.pseudo_labeller import PseudoLabeller


@pytest.fixture()
def regression_data() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    rng = np.random.default_rng(42)
    n = 100
    X_train = pd.DataFrame({"a": rng.normal(0, 1, n), "b": rng.normal(0, 1, n)})
    y_train = pd.Series(X_train["a"] * 2 + X_train["b"] + rng.normal(0, 0.1, n))
    X_unlabelled = pd.DataFrame({"a": rng.normal(0, 1, 20), "b": rng.normal(0, 1, 20)})
    return X_train, y_train, X_unlabelled


@pytest.fixture()
def classification_data() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    rng = np.random.default_rng(42)
    n = 100
    X_train = pd.DataFrame({"a": rng.normal(0, 1, n), "b": rng.normal(0, 1, n)})
    y_train = pd.Series((X_train["a"] + X_train["b"] > 0).astype(float))
    X_unlabelled = pd.DataFrame(
        {"a": rng.normal(0, 1, 20), "b": rng.normal(0, 1, 20)}
    )
    return X_train, y_train, X_unlabelled


class TestPseudoLabelRegression:
    """Tests for pseudo labelling in regression tasks."""

    def test_augmented_data_larger(
        self,
        regression_data: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
    ) -> None:
        X_train, y_train, X_unlabelled = regression_data
        labeller = PseudoLabeller(PseudoLabelConfig(
            estimator=Ridge(), task_type="regression",
            confidence_threshold=0.0,
        ))
        X_aug, y_aug = labeller.generate(X_train, y_train, X_unlabelled)
        assert len(X_aug) == len(X_train) + len(X_unlabelled)
        assert len(y_aug) == len(X_aug)

    def test_columns_preserved(
        self,
        regression_data: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
    ) -> None:
        X_train, y_train, X_unlabelled = regression_data
        labeller = PseudoLabeller(PseudoLabelConfig(
            estimator=Ridge(), task_type="regression",
            confidence_threshold=0.0,
        ))
        X_aug, _y_aug = labeller.generate(X_train, y_train, X_unlabelled)
        assert list(X_aug.columns) == list(X_train.columns)

    def test_high_threshold_filters_rows(
        self,
        regression_data: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
    ) -> None:
        X_train, y_train, X_unlabelled = regression_data
        labeller = PseudoLabeller(PseudoLabelConfig(
            estimator=Ridge(), task_type="regression",
            confidence_threshold=0.99,
        ))
        X_aug, y_aug = labeller.generate(X_train, y_train, X_unlabelled)
        # Very high threshold should filter some rows
        assert len(X_aug) <= len(X_train) + len(X_unlabelled)

    def test_original_data_preserved(
        self,
        regression_data: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
    ) -> None:
        X_train, y_train, X_unlabelled = regression_data
        labeller = PseudoLabeller(PseudoLabelConfig(
            estimator=Ridge(), task_type="regression",
            confidence_threshold=0.0,
        ))
        X_aug, y_aug = labeller.generate(X_train, y_train, X_unlabelled)
        # First len(X_train) rows should match original
        np.testing.assert_array_almost_equal(
            X_aug.iloc[: len(X_train)]["a"].values, X_train["a"].values
        )
        np.testing.assert_array_almost_equal(
            y_aug[: len(y_train)], y_train.values
        )


class TestPseudoLabelClassification:
    """Tests for pseudo labelling in classification tasks."""

    def test_labels_are_binary(
        self,
        classification_data: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
    ) -> None:
        X_train, y_train, X_unlabelled = classification_data
        labeller = PseudoLabeller(PseudoLabelConfig(
            estimator=LogisticRegression(),
            task_type="binary_classification",
            confidence_threshold=0.5,
        ))
        _X_aug, y_aug = labeller.generate(X_train, y_train, X_unlabelled)
        unique_labels = set(np.unique(y_aug))
        assert unique_labels.issubset({0.0, 1.0})

    def test_high_confidence_filters(
        self,
        classification_data: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
    ) -> None:
        X_train, y_train, X_unlabelled = classification_data
        # Low threshold -> more pseudo labels
        low = PseudoLabeller(PseudoLabelConfig(
            estimator=LogisticRegression(),
            task_type="binary_classification",
            confidence_threshold=0.5,
        ))
        X_low, _y_low = low.generate(X_train, y_train, X_unlabelled)

        # High threshold -> fewer pseudo labels
        high = PseudoLabeller(PseudoLabelConfig(
            estimator=LogisticRegression(),
            task_type="binary_classification",
            confidence_threshold=0.99,
        ))
        X_high, _y_high = high.generate(X_train, y_train, X_unlabelled)

        assert len(X_low) >= len(X_high)

    def test_augmented_data_includes_originals(
        self,
        classification_data: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
    ) -> None:
        X_train, y_train, X_unlabelled = classification_data
        labeller = PseudoLabeller(PseudoLabelConfig(
            estimator=LogisticRegression(),
            task_type="binary_classification",
            confidence_threshold=0.5,
        ))
        X_aug, y_aug = labeller.generate(X_train, y_train, X_unlabelled)
        assert len(X_aug) >= len(X_train)
        assert len(y_aug) == len(X_aug)


class TestValidation:
    """Input validation tests."""

    def test_invalid_X_train_type(self) -> None:
        labeller = PseudoLabeller(PseudoLabelConfig(
            estimator=Ridge(), task_type="regression",
        ))
        with pytest.raises(TypeError, match="Expected pandas DataFrame"):
            labeller.generate([[1]], pd.Series([1]), pd.DataFrame({"a": [1]}))

    def test_invalid_X_unlabelled_type(self) -> None:
        labeller = PseudoLabeller(PseudoLabelConfig(
            estimator=Ridge(), task_type="regression",
        ))
        with pytest.raises(TypeError, match="Expected pandas DataFrame"):
            labeller.generate(pd.DataFrame({"a": [1]}), pd.Series([1]), [[1]])

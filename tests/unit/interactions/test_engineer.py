import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from ds_feature_engineering.interactions.config import InteractionConfig
from ds_feature_engineering.interactions.engineer import InteractionEngineer


@pytest.fixture()
def df_numeric() -> pd.DataFrame:
    """Simple numeric DataFrame for interaction tests."""
    return pd.DataFrame(
        {
            "a": [2.0, 4.0, 6.0, 8.0],
            "b": [1.0, 2.0, 3.0, 4.0],
            "c": [10.0, 20.0, 30.0, 40.0],
        }
    )


class TestMultiply:
    """Tests for multiplication interactions."""

    def test_multiply_columns_created(self, df_numeric: pd.DataFrame) -> None:
        eng = InteractionEngineer(InteractionConfig(operations=["multiply"]))
        result = eng.fit_transform(df_numeric)
        assert "a_multiply_b" in result.columns
        assert "a_multiply_c" in result.columns
        assert "b_multiply_c" in result.columns

    def test_multiply_values_correct(self, df_numeric: pd.DataFrame) -> None:
        eng = InteractionEngineer(InteractionConfig(operations=["multiply"]))
        result = eng.fit_transform(df_numeric)
        expected = df_numeric["a"] * df_numeric["b"]
        pd.testing.assert_series_equal(
            result["a_multiply_b"], expected, check_names=False
        )

    def test_multiply_commutative_single_direction(self, df_numeric: pd.DataFrame) -> None:
        eng = InteractionEngineer(InteractionConfig(operations=["multiply"]))
        result = eng.fit_transform(df_numeric)
        # Only a_multiply_b, not b_multiply_a
        assert "a_multiply_b" in result.columns
        assert "b_multiply_a" not in result.columns


class TestDivide:
    """Tests for division interactions."""

    def test_divide_columns_created(self, df_numeric: pd.DataFrame) -> None:
        eng = InteractionEngineer(InteractionConfig(operations=["divide"]))
        result = eng.fit_transform(df_numeric)
        assert "a_divide_b" in result.columns

    def test_divide_values_correct(self, df_numeric: pd.DataFrame) -> None:
        eng = InteractionEngineer(InteractionConfig(operations=["divide"]))
        result = eng.fit_transform(df_numeric)
        expected = df_numeric["a"] / df_numeric["b"]
        pd.testing.assert_series_equal(
            result["a_divide_b"], expected, check_names=False
        )

    def test_divide_by_zero_produces_nan(self) -> None:
        df = pd.DataFrame({"a": [10.0, 20.0], "b": [0.0, 5.0]})
        eng = InteractionEngineer(InteractionConfig(operations=["divide"]))
        result = eng.fit_transform(df)
        assert np.isnan(result["a_divide_b"].iloc[0])
        assert result["a_divide_b"].iloc[1] == pytest.approx(4.0)


class TestAdd:
    """Tests for addition interactions."""

    def test_add_columns_created(self, df_numeric: pd.DataFrame) -> None:
        eng = InteractionEngineer(InteractionConfig(operations=["add"]))
        result = eng.fit_transform(df_numeric)
        assert "a_add_b" in result.columns

    def test_add_values_correct(self, df_numeric: pd.DataFrame) -> None:
        eng = InteractionEngineer(InteractionConfig(operations=["add"]))
        result = eng.fit_transform(df_numeric)
        expected = df_numeric["a"] + df_numeric["b"]
        pd.testing.assert_series_equal(
            result["a_add_b"], expected, check_names=False
        )


class TestSubtract:
    """Tests for subtraction interactions."""

    def test_subtract_columns_created(self, df_numeric: pd.DataFrame) -> None:
        eng = InteractionEngineer(InteractionConfig(operations=["subtract"]))
        result = eng.fit_transform(df_numeric)
        assert "a_subtract_b" in result.columns

    def test_subtract_values_correct(self, df_numeric: pd.DataFrame) -> None:
        eng = InteractionEngineer(InteractionConfig(operations=["subtract"]))
        result = eng.fit_transform(df_numeric)
        expected = df_numeric["a"] - df_numeric["b"]
        pd.testing.assert_series_equal(
            result["a_subtract_b"], expected, check_names=False
        )


class TestRatioToSum:
    """Tests for a / (a + b) proportion features."""

    def test_ratio_sum_columns_created(self, df_numeric: pd.DataFrame) -> None:
        eng = InteractionEngineer(InteractionConfig(
            operations=[], add_ratio_to_sum=True,
        ))
        result = eng.fit_transform(df_numeric)
        assert "a_ratio_sum_b" in result.columns
        assert "a_ratio_sum_c" in result.columns
        assert "b_ratio_sum_c" in result.columns

    def test_ratio_sum_values_correct(self) -> None:
        df = pd.DataFrame({"a": [3.0, 6.0], "b": [1.0, 4.0]})
        eng = InteractionEngineer(InteractionConfig(
            operations=[], add_ratio_to_sum=True,
        ))
        result = eng.fit_transform(df)
        # a / (a + b): 3/(3+1)=0.75, 6/(6+4)=0.6
        expected = pd.Series([0.75, 0.6])
        np.testing.assert_array_almost_equal(
            result["a_ratio_sum_b"].values, expected.values
        )

    def test_ratio_sum_zero_denominator(self) -> None:
        df = pd.DataFrame({"a": [5.0, -3.0], "b": [-5.0, 3.0]})
        eng = InteractionEngineer(InteractionConfig(
            operations=[], add_ratio_to_sum=True,
        ))
        result = eng.fit_transform(df)
        # a + b = 0 -> NaN
        assert result["a_ratio_sum_b"].isnull().all()

    def test_ratio_sum_disabled(self, df_numeric: pd.DataFrame) -> None:
        eng = InteractionEngineer(InteractionConfig(
            operations=["multiply"], add_ratio_to_sum=False,
        ))
        result = eng.fit_transform(df_numeric)
        ratio_cols = [c for c in result.columns if "ratio_sum" in c]
        assert ratio_cols == []


class TestColumnSelection:
    """Tests for column selection and pair configuration."""

    def test_specific_columns(self, df_numeric: pd.DataFrame) -> None:
        eng = InteractionEngineer(InteractionConfig(
            operations=["multiply"], columns=["a", "b"],
        ))
        result = eng.fit_transform(df_numeric)
        assert "a_multiply_b" in result.columns
        assert "a_multiply_c" not in result.columns
        assert "b_multiply_c" not in result.columns

    def test_explicit_pairs(self, df_numeric: pd.DataFrame) -> None:
        eng = InteractionEngineer(InteractionConfig(
            operations=["multiply"],
            column_pairs=[("a", "c")],
        ))
        result = eng.fit_transform(df_numeric)
        assert "a_multiply_c" in result.columns
        assert "a_multiply_b" not in result.columns

    def test_max_pairs_limits_output(self) -> None:
        df = pd.DataFrame({
            "a": [1.0], "b": [2.0], "c": [3.0], "d": [4.0], "e": [5.0],
        })
        # 5 columns -> 10 pairs, limit to 3
        eng = InteractionEngineer(InteractionConfig(
            operations=["multiply"], max_pairs=3,
        ))
        result = eng.fit_transform(df)
        multiply_cols = [c for c in result.columns if "multiply" in c]
        assert len(multiply_cols) == 3

    def test_max_pairs_none_no_limit(self) -> None:
        df = pd.DataFrame({
            "a": [1.0], "b": [2.0], "c": [3.0], "d": [4.0], "e": [5.0],
        })
        eng = InteractionEngineer(InteractionConfig(
            operations=["multiply"], max_pairs=None,
        ))
        result = eng.fit_transform(df)
        multiply_cols = [c for c in result.columns if "multiply" in c]
        assert len(multiply_cols) == 10  # C(5,2) = 10

    def test_missing_column_raises(self) -> None:
        df = pd.DataFrame({"a": [1.0]})
        eng = InteractionEngineer(InteractionConfig(columns=["a", "nonexistent"]))
        with pytest.raises(ValueError, match="Columns not found"):
            eng.fit(df)

    def test_non_numeric_columns_skipped(self) -> None:
        df = pd.DataFrame({"num": [1.0, 2.0], "cat": ["a", "b"]})
        eng = InteractionEngineer(InteractionConfig(operations=["multiply"]))
        result = eng.fit_transform(df)
        # Only 1 numeric column -> 0 pairs -> no interaction columns
        interact_cols = [c for c in result.columns if "multiply" in c]
        assert interact_cols == []


class TestMultipleOperations:
    """Tests for applying multiple operations simultaneously."""

    def test_all_operations(self) -> None:
        df = pd.DataFrame({"a": [6.0], "b": [3.0]})
        eng = InteractionEngineer(InteractionConfig(
            operations=["multiply", "divide", "add", "subtract"],
            add_ratio_to_sum=True,
        ))
        result = eng.fit_transform(df)
        assert result["a_multiply_b"].iloc[0] == pytest.approx(18.0)
        assert result["a_divide_b"].iloc[0] == pytest.approx(2.0)
        assert result["a_add_b"].iloc[0] == pytest.approx(9.0)
        assert result["a_subtract_b"].iloc[0] == pytest.approx(3.0)
        assert result["a_ratio_sum_b"].iloc[0] == pytest.approx(6.0 / 9.0)

    def test_empty_operations(self, df_numeric: pd.DataFrame) -> None:
        eng = InteractionEngineer(InteractionConfig(
            operations=[], add_ratio_to_sum=False,
        ))
        result = eng.fit_transform(df_numeric)
        assert list(result.columns) == list(df_numeric.columns)


class TestTransformOnNewData:
    """Tests for correct behaviour on unseen test data."""

    def test_same_pairs_on_test(self, df_numeric: pd.DataFrame) -> None:
        eng = InteractionEngineer(InteractionConfig(operations=["multiply"]))
        eng.fit(df_numeric)

        test = pd.DataFrame({"a": [10.0], "b": [5.0], "c": [2.0]})
        result = eng.transform(test)
        assert result["a_multiply_b"].iloc[0] == pytest.approx(50.0)

    def test_transform_without_fit_raises(self) -> None:
        eng = InteractionEngineer()
        with pytest.raises(Exception):
            eng.transform(pd.DataFrame({"a": [1.0], "b": [2.0]}))


class TestSklearnCompatibility:
    """Tests for scikit-learn API compatibility."""

    def test_clone(self) -> None:
        eng = InteractionEngineer(InteractionConfig(
            operations=["add"], max_pairs=10,
        ))
        cloned = clone(eng)
        assert cloned.config.operations == ["add"]
        assert cloned.config.max_pairs == 10

    def test_pipeline_integration(self, df_numeric: pd.DataFrame) -> None:
        pipe = Pipeline([("interact", InteractionEngineer())])
        result = pipe.fit_transform(df_numeric)
        assert isinstance(result, pd.DataFrame)
        assert len(result.columns) > len(df_numeric.columns)

    def test_invalid_input_type(self) -> None:
        eng = InteractionEngineer()
        with pytest.raises(TypeError, match="Expected pandas DataFrame"):
            eng.fit([[1, 2]])


class TestEdgeCases:
    """Edge case tests."""

    def test_single_numeric_column(self) -> None:
        df = pd.DataFrame({"a": [1.0, 2.0]})
        eng = InteractionEngineer()
        result = eng.fit_transform(df)
        # 1 column -> 0 pairs -> no new columns
        assert list(result.columns) == ["a"]

    def test_originals_preserved(self, df_numeric: pd.DataFrame) -> None:
        eng = InteractionEngineer()
        result = eng.fit_transform(df_numeric)
        for col in df_numeric.columns:
            pd.testing.assert_series_equal(result[col], df_numeric[col])

    def test_no_numeric_columns(self) -> None:
        df = pd.DataFrame({"cat": ["a", "b"]})
        eng = InteractionEngineer()
        result = eng.fit_transform(df)
        assert list(result.columns) == ["cat"]

    def test_nan_propagation(self) -> None:
        df = pd.DataFrame({"a": [1.0, np.nan], "b": [3.0, 4.0]})
        eng = InteractionEngineer(InteractionConfig(operations=["multiply"]))
        result = eng.fit_transform(df)
        assert not np.isnan(result["a_multiply_b"].iloc[0])
        assert np.isnan(result["a_multiply_b"].iloc[1])

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from ds_feature_engineering.aggregations.config import AggregationConfig
from ds_feature_engineering.aggregations.engineer import AggregationEngineer


@pytest.fixture()
def df_transactions() -> pd.DataFrame:
    """Simulated transaction data for aggregation tests."""
    return pd.DataFrame(
        {
            "customer": ["A", "A", "A", "B", "B", "B", "C", "C", "C", "C"],
            "category": ["food", "tech", "food", "tech", "food", "tech",
                         "food", "food", "tech", "tech"],
            "amount": [10.0, 200.0, 30.0, 150.0, 20.0, 300.0,
                       50.0, 60.0, 100.0, 120.0],
            "quantity": [1, 2, 3, 1, 2, 1, 4, 5, 2, 3],
        }
    )


class TestBasicAggregations:
    """Tests for standard group-by aggregation statistics."""

    def test_agg_columns_created(self, df_transactions: pd.DataFrame) -> None:
        cfg = AggregationConfig(
            group_by_columns=["customer"],
            agg_functions=["mean", "std"],
            add_group_deviation=False,
            add_group_ratio=False,
        )
        eng = AggregationEngineer(cfg)
        result = eng.fit_transform(df_transactions)
        assert "amount_mean_by_customer" in result.columns
        assert "amount_std_by_customer" in result.columns
        assert "quantity_mean_by_customer" in result.columns

    def test_mean_values_correct(self, df_transactions: pd.DataFrame) -> None:
        cfg = AggregationConfig(
            group_by_columns=["customer"],
            agg_functions=["mean"],
            add_group_deviation=False,
            add_group_ratio=False,
        )
        eng = AggregationEngineer(cfg)
        result = eng.fit_transform(df_transactions)

        # Customer A: amounts [10, 200, 30] -> mean = 80
        a_rows = result[result["customer"] == "A"]
        assert a_rows["amount_mean_by_customer"].iloc[0] == pytest.approx(80.0)

    def test_count_values_correct(self, df_transactions: pd.DataFrame) -> None:
        cfg = AggregationConfig(
            group_by_columns=["customer"],
            agg_functions=["count"],
            add_group_deviation=False,
            add_group_ratio=False,
        )
        eng = AggregationEngineer(cfg)
        result = eng.fit_transform(df_transactions)

        # Customer A: 3 rows, B: 3 rows, C: 4 rows
        a_rows = result[result["customer"] == "A"]
        assert a_rows["amount_count_by_customer"].iloc[0] == 3

        c_rows = result[result["customer"] == "C"]
        assert c_rows["amount_count_by_customer"].iloc[0] == 4

    def test_multiple_group_by_columns(self, df_transactions: pd.DataFrame) -> None:
        cfg = AggregationConfig(
            group_by_columns=["customer", "category"],
            agg_functions=["mean"],
            add_group_deviation=False,
            add_group_ratio=False,
        )
        eng = AggregationEngineer(cfg)
        result = eng.fit_transform(df_transactions)
        assert "amount_mean_by_customer" in result.columns
        assert "amount_mean_by_category" in result.columns

    def test_specific_numeric_columns(self, df_transactions: pd.DataFrame) -> None:
        cfg = AggregationConfig(
            group_by_columns=["customer"],
            numeric_columns=["amount"],
            agg_functions=["mean"],
            add_group_deviation=False,
            add_group_ratio=False,
        )
        eng = AggregationEngineer(cfg)
        result = eng.fit_transform(df_transactions)
        assert "amount_mean_by_customer" in result.columns
        assert "quantity_mean_by_customer" not in result.columns

    def test_all_agg_functions(self, df_transactions: pd.DataFrame) -> None:
        cfg = AggregationConfig(
            group_by_columns=["customer"],
            agg_functions=["mean", "std", "min", "max", "median", "sum", "count"],
            add_group_deviation=False,
            add_group_ratio=False,
        )
        eng = AggregationEngineer(cfg)
        result = eng.fit_transform(df_transactions)
        for func in ["mean", "std", "min", "max", "median", "sum", "count"]:
            assert f"amount_{func}_by_customer" in result.columns


class TestGroupDeviation:
    """Tests for value - group_mean features."""

    def test_deviation_columns_created(self, df_transactions: pd.DataFrame) -> None:
        cfg = AggregationConfig(
            group_by_columns=["customer"],
            agg_functions=[],
            add_group_deviation=True,
            add_group_ratio=False,
        )
        eng = AggregationEngineer(cfg)
        result = eng.fit_transform(df_transactions)
        assert "amount_by_customer_dev" in result.columns

    def test_deviation_values_correct(self, df_transactions: pd.DataFrame) -> None:
        cfg = AggregationConfig(
            group_by_columns=["customer"],
            agg_functions=[],
            add_group_deviation=True,
            add_group_ratio=False,
        )
        eng = AggregationEngineer(cfg)
        result = eng.fit_transform(df_transactions)

        # Customer A: mean=80, first row amount=10 -> dev = -70
        a_dev = result[result["customer"] == "A"]["amount_by_customer_dev"].iloc[0]
        assert a_dev == pytest.approx(-70.0)

    def test_deviation_disabled(self, df_transactions: pd.DataFrame) -> None:
        cfg = AggregationConfig(
            group_by_columns=["customer"],
            agg_functions=[],
            add_group_deviation=False,
            add_group_ratio=False,
        )
        eng = AggregationEngineer(cfg)
        result = eng.fit_transform(df_transactions)
        dev_cols = [c for c in result.columns if c.endswith("_dev")]
        assert dev_cols == []


class TestGroupZscore:
    """Tests for (value - group_mean) / group_std features."""

    def test_zscore_columns_created(self, df_transactions: pd.DataFrame) -> None:
        cfg = AggregationConfig(
            group_by_columns=["customer"],
            agg_functions=[],
            add_group_deviation=False,
            add_group_ratio=False,
            add_group_zscore=True,
        )
        eng = AggregationEngineer(cfg)
        result = eng.fit_transform(df_transactions)
        assert "amount_by_customer_zscore" in result.columns

    def test_zscore_approximately_standard(self, df_transactions: pd.DataFrame) -> None:
        cfg = AggregationConfig(
            group_by_columns=["customer"],
            agg_functions=[],
            add_group_deviation=False,
            add_group_ratio=False,
            add_group_zscore=True,
        )
        eng = AggregationEngineer(cfg)
        result = eng.fit_transform(df_transactions)

        # Z-scores within each group should have mean ~0
        for cust in ["A", "B", "C"]:
            group = result[result["customer"] == cust]["amount_by_customer_zscore"]
            assert group.mean() == pytest.approx(0.0, abs=1e-10)

    def test_single_member_group_produces_nan(self) -> None:
        df = pd.DataFrame(
            {"grp": ["a", "b"], "val": [10.0, 20.0]}
        )
        cfg = AggregationConfig(
            group_by_columns=["grp"],
            agg_functions=[],
            add_group_deviation=False,
            add_group_ratio=False,
            add_group_zscore=True,
        )
        eng = AggregationEngineer(cfg)
        result = eng.fit_transform(df)
        # std=NaN for single-member groups -> zscore=NaN
        assert result["val_by_grp_zscore"].isnull().all()


class TestGroupRatio:
    """Tests for value / group_mean features."""

    def test_ratio_columns_created(self, df_transactions: pd.DataFrame) -> None:
        cfg = AggregationConfig(
            group_by_columns=["customer"],
            agg_functions=[],
            add_group_deviation=False,
            add_group_ratio=True,
        )
        eng = AggregationEngineer(cfg)
        result = eng.fit_transform(df_transactions)
        assert "amount_by_customer_ratio" in result.columns

    def test_ratio_values_correct(self, df_transactions: pd.DataFrame) -> None:
        cfg = AggregationConfig(
            group_by_columns=["customer"],
            agg_functions=[],
            add_group_deviation=False,
            add_group_ratio=True,
        )
        eng = AggregationEngineer(cfg)
        result = eng.fit_transform(df_transactions)

        # Customer A: mean=80, first row amount=10 -> ratio = 10/80 = 0.125
        a_ratio = result[result["customer"] == "A"]["amount_by_customer_ratio"].iloc[0]
        assert a_ratio == pytest.approx(0.125)

    def test_zero_mean_produces_nan(self) -> None:
        df = pd.DataFrame(
            {"grp": ["a", "a"], "val": [5.0, -5.0]}
        )
        cfg = AggregationConfig(
            group_by_columns=["grp"],
            agg_functions=[],
            add_group_deviation=False,
            add_group_ratio=True,
        )
        eng = AggregationEngineer(cfg)
        result = eng.fit_transform(df)
        # Mean is 0 -> ratio should be NaN
        assert result["val_by_grp_ratio"].isnull().all()

    def test_ratio_disabled(self, df_transactions: pd.DataFrame) -> None:
        cfg = AggregationConfig(
            group_by_columns=["customer"],
            agg_functions=[],
            add_group_deviation=False,
            add_group_ratio=False,
        )
        eng = AggregationEngineer(cfg)
        result = eng.fit_transform(df_transactions)
        ratio_cols = [c for c in result.columns if c.endswith("_ratio")]
        assert ratio_cols == []


class TestGroupRank:
    """Tests for within-group ranking."""

    def test_rank_columns_created(self, df_transactions: pd.DataFrame) -> None:
        cfg = AggregationConfig(
            group_by_columns=["customer"],
            agg_functions=[],
            add_group_deviation=False,
            add_group_ratio=False,
            add_group_rank=True,
        )
        eng = AggregationEngineer(cfg)
        result = eng.fit_transform(df_transactions)
        assert "amount_by_customer_rank" in result.columns

    def test_rank_values_correct(self) -> None:
        df = pd.DataFrame(
            {
                "grp": ["a", "a", "a"],
                "val": [30.0, 10.0, 20.0],
            }
        )
        cfg = AggregationConfig(
            group_by_columns=["grp"],
            agg_functions=[],
            add_group_deviation=False,
            add_group_ratio=False,
            add_group_rank=True,
        )
        eng = AggregationEngineer(cfg)
        result = eng.fit_transform(df)
        # Ascending rank: 10->1, 20->2, 30->3
        expected = [3.0, 1.0, 2.0]
        np.testing.assert_array_equal(
            result["val_by_grp_rank"].values, expected
        )

    def test_rank_disabled(self, df_transactions: pd.DataFrame) -> None:
        cfg = AggregationConfig(
            group_by_columns=["customer"],
            agg_functions=[],
            add_group_deviation=False,
            add_group_ratio=False,
            add_group_rank=False,
        )
        eng = AggregationEngineer(cfg)
        result = eng.fit_transform(df_transactions)
        rank_cols = [c for c in result.columns if c.endswith("_rank")]
        assert rank_cols == []


class TestGroupNunique:
    """Tests for unique value count per group."""

    def test_nunique_columns_created(self, df_transactions: pd.DataFrame) -> None:
        cfg = AggregationConfig(
            group_by_columns=["customer"],
            agg_functions=[],
            add_group_deviation=False,
            add_group_ratio=False,
            add_group_nunique=True,
        )
        eng = AggregationEngineer(cfg)
        result = eng.fit_transform(df_transactions)
        assert "category_by_customer_nunique" in result.columns

    def test_nunique_values_correct(self, df_transactions: pd.DataFrame) -> None:
        cfg = AggregationConfig(
            group_by_columns=["customer"],
            agg_functions=[],
            add_group_deviation=False,
            add_group_ratio=False,
            add_group_nunique=True,
        )
        eng = AggregationEngineer(cfg)
        result = eng.fit_transform(df_transactions)

        # Customer A has categories [food, tech, food] -> 2 unique
        a_nunique = result[result["customer"] == "A"][
            "category_by_customer_nunique"
        ].iloc[0]
        assert a_nunique == 2

    def test_nunique_disabled(self, df_transactions: pd.DataFrame) -> None:
        cfg = AggregationConfig(
            group_by_columns=["customer"],
            agg_functions=[],
            add_group_deviation=False,
            add_group_ratio=False,
            add_group_nunique=False,
        )
        eng = AggregationEngineer(cfg)
        result = eng.fit_transform(df_transactions)
        nunique_cols = [c for c in result.columns if c.endswith("_nunique")]
        assert nunique_cols == []


class TestTransformOnNewData:
    """Tests for correct behaviour on unseen test data."""

    def test_uses_train_statistics(self, df_transactions: pd.DataFrame) -> None:
        cfg = AggregationConfig(
            group_by_columns=["customer"],
            agg_functions=["mean"],
            add_group_deviation=False,
            add_group_ratio=False,
        )
        eng = AggregationEngineer(cfg)
        eng.fit(df_transactions)

        test = pd.DataFrame(
            {"customer": ["A"], "category": ["food"],
             "amount": [999.0], "quantity": [1]}
        )
        result = eng.transform(test)
        # Should use training mean for A (80), not test data
        assert result["amount_mean_by_customer"].iloc[0] == pytest.approx(80.0)

    def test_unseen_group_gets_nan(self, df_transactions: pd.DataFrame) -> None:
        cfg = AggregationConfig(
            group_by_columns=["customer"],
            agg_functions=["mean"],
            add_group_deviation=False,
            add_group_ratio=False,
        )
        eng = AggregationEngineer(cfg)
        eng.fit(df_transactions)

        test = pd.DataFrame(
            {"customer": ["Z"], "category": ["food"],
             "amount": [10.0], "quantity": [1]}
        )
        result = eng.transform(test)
        assert result["amount_mean_by_customer"].isnull().iloc[0]

    def test_transform_without_fit_raises(self) -> None:
        cfg = AggregationConfig(group_by_columns=["a"])
        eng = AggregationEngineer(cfg)
        with pytest.raises(Exception):
            eng.transform(pd.DataFrame({"a": ["x"], "val": [1.0]}))


class TestValidation:
    """Tests for input validation."""

    def test_missing_group_column_raises(self) -> None:
        cfg = AggregationConfig(group_by_columns=["nonexistent"])
        eng = AggregationEngineer(cfg)
        with pytest.raises(ValueError, match="Group-by columns not found"):
            eng.fit(pd.DataFrame({"a": [1]}))

    def test_missing_numeric_column_raises(self) -> None:
        cfg = AggregationConfig(
            group_by_columns=["a"],
            numeric_columns=["nonexistent"],
        )
        eng = AggregationEngineer(cfg)
        with pytest.raises(ValueError, match="Numeric columns not found"):
            eng.fit(pd.DataFrame({"a": ["x"]}))

    def test_invalid_input_type(self) -> None:
        cfg = AggregationConfig(group_by_columns=["a"])
        eng = AggregationEngineer(cfg)
        with pytest.raises(TypeError, match="Expected pandas DataFrame"):
            eng.fit([[1, 2]])


class TestSklearnCompatibility:
    """Tests for scikit-learn API compatibility."""

    def test_clone(self) -> None:
        cfg = AggregationConfig(group_by_columns=["a"], agg_functions=["sum"])
        eng = AggregationEngineer(cfg)
        cloned = clone(eng)
        assert cloned.config.agg_functions == ["sum"]

    def test_pipeline_integration(self, df_transactions: pd.DataFrame) -> None:
        cfg = AggregationConfig(
            group_by_columns=["customer"],
            agg_functions=["mean"],
            add_group_deviation=False,
            add_group_ratio=False,
        )
        pipe = Pipeline([("agg", AggregationEngineer(cfg))])
        result = pipe.fit_transform(df_transactions)
        assert isinstance(result, pd.DataFrame)
        assert len(result.columns) > len(df_transactions.columns)


class TestEdgeCases:
    """Edge case tests."""

    def test_no_numeric_columns(self) -> None:
        df = pd.DataFrame({"grp": ["a", "b"], "cat": ["x", "y"]})
        cfg = AggregationConfig(
            group_by_columns=["grp"],
            agg_functions=["mean"],
            add_group_deviation=False,
            add_group_ratio=False,
        )
        eng = AggregationEngineer(cfg)
        result = eng.fit_transform(df)
        assert list(result.columns) == ["grp", "cat"]

    def test_originals_preserved(self, df_transactions: pd.DataFrame) -> None:
        cfg = AggregationConfig(
            group_by_columns=["customer"],
            agg_functions=["mean"],
            add_group_deviation=False,
            add_group_ratio=False,
        )
        eng = AggregationEngineer(cfg)
        result = eng.fit_transform(df_transactions)
        for col in df_transactions.columns:
            pd.testing.assert_series_equal(result[col], df_transactions[col])

    def test_all_features_together(self, df_transactions: pd.DataFrame) -> None:
        cfg = AggregationConfig(
            group_by_columns=["customer"],
            agg_functions=["mean", "std", "min", "max"],
            add_group_deviation=True,
            add_group_zscore=True,
            add_group_ratio=True,
            add_group_rank=True,
            add_group_nunique=True,
        )
        eng = AggregationEngineer(cfg)
        result = eng.fit_transform(df_transactions)

        for suffix in ["_dev", "_zscore", "_ratio", "_rank"]:
            cols = [c for c in result.columns if c.endswith(suffix)]
            assert len(cols) >= 1, f"Expected columns with suffix {suffix}"
        assert any(c.endswith("_nunique") for c in result.columns)

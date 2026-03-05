"""Using individual modules independently.

Demonstrates how to use each feature engineering module on its own,
outside the AutoFeatureEngineer orchestrator.
"""

import numpy as np
import pandas as pd

from ds_feature_engineering.aggregations.config import AggregationConfig
from ds_feature_engineering.aggregations.engineer import AggregationEngineer
from ds_feature_engineering.encoding.config import EncodingConfig
from ds_feature_engineering.encoding.engineer import CategoricalEncoder
from ds_feature_engineering.interactions.config import InteractionConfig
from ds_feature_engineering.interactions.engineer import InteractionEngineer
from ds_feature_engineering.missing.config import MissingConfig
from ds_feature_engineering.missing.engineer import MissingValueEngineer
from ds_feature_engineering.selection.config import SelectionConfig
from ds_feature_engineering.selection.engineer import FeatureSelector
from ds_feature_engineering.transformations.config import TransformationConfig
from ds_feature_engineering.transformations.engineer import NumericalTransformer


def main() -> None:
    rng = np.random.default_rng(42)
    n = 200

    X = pd.DataFrame({
        "income": np.where(rng.random(n) > 0.9, np.nan, rng.lognormal(10, 1, n)),
        "age": rng.normal(40, 12, n),
        "region": rng.choice(["north", "south", "east"], n),
    })
    y = pd.Series(rng.normal(0, 1, n))

    # 1. Missing values
    print("=== Missing Value Engineer ===")
    missing_eng = MissingValueEngineer(MissingConfig(
        add_indicators=True,
        imputation_strategy="median",
    ))
    X_imputed = missing_eng.fit_transform(X)
    print(f"  Columns: {list(X_imputed.columns)}")
    print(f"  NaN remaining: {X_imputed.isna().sum().sum()}")

    # 2. Encoding
    print("\n=== Categorical Encoder ===")
    encoder = CategoricalEncoder(EncodingConfig(
        target_encode=True,
        frequency_encode=True,
    ))
    X_encoded = encoder.fit_transform(X_imputed, y)
    new_cols = [c for c in X_encoded.columns if c not in X_imputed.columns]
    print(f"  New columns: {new_cols}")

    # 3. Transformations
    print("\n=== Numerical Transformer ===")
    transformer = NumericalTransformer(TransformationConfig(
        log_transform=True,
        winsorize=True,
    ))
    X_transformed = transformer.fit_transform(X_encoded)
    log_cols = [c for c in X_transformed.columns if "_log" in c]
    print(f"  Log columns: {log_cols}")

    # 4. Aggregations
    print("\n=== Aggregation Engineer ===")
    agg_eng = AggregationEngineer(AggregationConfig(
        group_by_columns=["region"],
        agg_functions=["mean", "std"],
    ))
    X_agg = agg_eng.fit_transform(X_encoded)
    agg_cols = [c for c in X_agg.columns if c not in X_encoded.columns]
    print(f"  Aggregation columns ({len(agg_cols)}): {agg_cols[:5]}...")

    # 5. Interactions
    print("\n=== Interaction Engineer ===")
    int_eng = InteractionEngineer(InteractionConfig(
        operations=["multiply", "divide"],
        columns=["income", "age"],
        max_pairs=10,
    ))
    X_int = int_eng.fit_transform(X_encoded)
    int_cols = [c for c in X_int.columns if c not in X_encoded.columns]
    print(f"  Interaction columns: {int_cols}")

    # 6. Selection
    print("\n=== Feature Selector ===")
    selector = FeatureSelector(SelectionConfig(
        correlation_threshold=0.95,
        task_type="regression",
        leakage_threshold=None,
    ))
    X_selected = selector.fit_transform(X_transformed, y)
    print(f"  Before: {len(X_transformed.columns)} columns")
    print(f"  After:  {len(X_selected.columns)} columns")
    if selector.correlated_features_:
        print(f"  Correlated removed: {selector.correlated_features_}")

    # Demonstrate transform on test data
    print("\n=== Transform on Test Data ===")
    X_test = pd.DataFrame({
        "income": [50000.0, np.nan],
        "age": [25.0, 55.0],
        "region": ["north", "south"],
    })
    # Chain transforms using fitted engineers
    result = missing_eng.transform(X_test)
    result = encoder.transform(result)
    result = transformer.transform(result)
    result = selector.transform(result)
    print(f"  Test columns: {list(result.columns)}")
    print(f"  Test NaN: {result.isna().sum().sum()}")


if __name__ == "__main__":
    main()

"""End-to-end regression feature engineering pipeline.

Demonstrates using AutoFeatureEngineer to automatically generate and
select features for a regression task using synthetic data.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

from ds_feature_engineering.aggregations.config import AggregationConfig
from ds_feature_engineering.auto import AutoConfig, AutoFeatureEngineer
from ds_feature_engineering.encoding.config import EncodingConfig
from ds_feature_engineering.interactions.config import InteractionConfig
from ds_feature_engineering.missing.config import MissingConfig
from ds_feature_engineering.selection.config import SelectionConfig
from ds_feature_engineering.transformations.config import TransformationConfig


def generate_regression_data(
    n_samples: int = 1000, random_state: int = 42
) -> tuple[pd.DataFrame, pd.Series]:
    """Generate synthetic regression data with mixed feature types."""
    rng = np.random.default_rng(random_state)

    income = rng.lognormal(10, 1, n_samples)
    age = rng.normal(40, 12, n_samples).clip(18, 80)
    tenure = rng.exponential(5, n_samples)
    region = rng.choice(["north", "south", "east", "west"], n_samples)
    category = rng.choice(["A", "B", "C", "D"], n_samples)
    noise_1 = rng.normal(0, 1, n_samples)
    noise_2 = rng.normal(0, 1, n_samples)

    # Inject missing values
    income_with_nan = income.copy()
    income_with_nan[rng.random(n_samples) > 0.9] = np.nan
    tenure_with_nan = tenure.copy()
    tenure_with_nan[rng.random(n_samples) > 0.85] = np.nan

    X = pd.DataFrame({
        "income": income_with_nan,
        "age": age,
        "tenure": tenure_with_nan,
        "region": region,
        "category": category,
        "noise_1": noise_1,
        "noise_2": noise_2,
    })

    # Target depends on income, age, and tenure
    y = pd.Series(
        0.5 * income / 1000 + 2 * age + 10 * tenure + rng.normal(0, 5, n_samples),
        name="target",
    )

    return X, y


def main() -> None:
    print("Generating synthetic regression data...")
    X, y = generate_regression_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"  Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"  Missing values in train: {X_train.isna().sum().sum()}")

    # Configure the full pipeline
    config = AutoConfig(
        missing=MissingConfig(
            add_indicators=True,
            add_row_missing_count=True,
            imputation_strategy="median",
        ),
        encoding=EncodingConfig(
            target_encode=True,
            frequency_encode=True,
        ),
        transformations=TransformationConfig(
            log_transform=True,
            winsorize=True,
            winsorize_limits=(0.01, 0.99),
        ),
        aggregations=AggregationConfig(
            group_by_columns=["region", "category"],
            agg_functions=["mean", "std"],
            add_group_deviation=True,
            add_group_ratio=True,
        ),
        interactions=InteractionConfig(
            operations=["multiply", "divide"],
            max_pairs=20,
        ),
        selection=SelectionConfig(
            correlation_threshold=0.95,
            leakage_threshold=0.99,
            task_type="regression",
        ),
    )

    # Fit and transform
    print("\nRunning AutoFeatureEngineer...")
    engineer = AutoFeatureEngineer(config)
    X_train_eng = engineer.fit_transform(X_train, y_train, X_test=X_test)
    X_test_eng = engineer.transform(X_test)

    print(f"  Features before: {X_train.shape[1]}")
    print(f"  Features after:  {X_train_eng.shape[1]}")
    print(f"  Missing in train: {X_train_eng.isna().sum().sum()}")

    # Inspect what was dropped/created
    if engineer.selection_engineer_ is not None:
        sel = engineer.selection_engineer_
        if sel.correlated_features_:
            print(f"  Correlated features removed: {len(sel.correlated_features_)}")
        if sel.leaky_features_:
            print(f"  Leaky features removed: {sel.leaky_features_}")

    # Train a model on engineered features
    print("\nTraining RandomForestRegressor...")
    # Drop original categorical columns and fill remaining NaN
    X_train_clean = X_train_eng.select_dtypes(include="number").fillna(0)
    X_test_clean = X_test_eng.select_dtypes(include="number").fillna(0)

    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train_clean, y_train)

    train_rmse = mean_squared_error(y_train, model.predict(X_train_clean)) ** 0.5
    test_rmse = mean_squared_error(y_test, model.predict(X_test_clean)) ** 0.5
    print(f"  Train RMSE: {train_rmse:.2f}")
    print(f"  Test RMSE:  {test_rmse:.2f}")

    # Compare with baseline (no feature engineering)
    print("\nBaseline (numeric columns only, no engineering)...")
    numeric_cols = X_train.select_dtypes(include="number").columns.tolist()
    X_train_base = X_train[numeric_cols].fillna(0)
    X_test_base = X_test[numeric_cols].fillna(0)

    baseline = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    baseline.fit(X_train_base, y_train)
    base_rmse = mean_squared_error(y_test, baseline.predict(X_test_base)) ** 0.5
    print(f"  Baseline Test RMSE: {base_rmse:.2f}")

    improvement = (base_rmse - test_rmse) / base_rmse * 100
    print(f"\n  Improvement: {improvement:.1f}%")


if __name__ == "__main__":
    main()

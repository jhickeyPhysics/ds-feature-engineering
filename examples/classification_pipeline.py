"""End-to-end binary classification feature engineering pipeline.

Demonstrates using AutoFeatureEngineer for a binary classification
task with synthetic customer churn data.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from ds_feature_engineering.auto import AutoConfig, AutoFeatureEngineer
from ds_feature_engineering.encoding.config import EncodingConfig
from ds_feature_engineering.missing.config import MissingConfig
from ds_feature_engineering.selection.config import SelectionConfig
from ds_feature_engineering.transformations.config import TransformationConfig


def generate_churn_data(
    n_samples: int = 1000, random_state: int = 42
) -> tuple[pd.DataFrame, pd.Series]:
    """Generate synthetic binary classification data."""
    rng = np.random.default_rng(random_state)

    tenure = rng.exponential(12, n_samples)
    monthly_charge = rng.lognormal(3.5, 0.5, n_samples)
    total_charge = tenure * monthly_charge + rng.normal(0, 50, n_samples)
    support_calls = rng.poisson(2, n_samples).astype(float)
    contract = rng.choice(["month-to-month", "one-year", "two-year"], n_samples)
    payment = rng.choice(["credit_card", "bank_transfer", "electronic"], n_samples)

    # Inject missing values
    support_calls[rng.random(n_samples) > 0.9] = np.nan
    total_charge[rng.random(n_samples) > 0.95] = np.nan

    X = pd.DataFrame({
        "tenure": tenure,
        "monthly_charge": monthly_charge,
        "total_charge": total_charge,
        "support_calls": support_calls,
        "contract": contract,
        "payment": payment,
    })

    # Churn depends on short tenure, high charges, many support calls
    churn_prob = 1 / (1 + np.exp(
        -(-2 + 0.1 * support_calls.clip(0, 10) - 0.05 * tenure
          + 0.01 * monthly_charge)
    ))
    churn_prob = np.nan_to_num(churn_prob, nan=0.5)
    y = pd.Series(rng.binomial(1, churn_prob).astype(float), name="churn")

    return X, y


def main() -> None:
    print("Generating synthetic churn data...")
    X, y = generate_churn_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"  Churn rate: {y.mean():.1%}")

    # Configure pipeline for classification
    config = AutoConfig(
        missing=MissingConfig(
            add_indicators=True,
            imputation_strategy="median",
        ),
        encoding=EncodingConfig(
            target_encode=True,
            frequency_encode=True,
            woe_encode=True,
        ),
        transformations=TransformationConfig(
            log_transform=True,
            winsorize=True,
        ),
        selection=SelectionConfig(
            correlation_threshold=0.95,
            leakage_threshold=0.99,
            mutual_information=True,
            mi_threshold=0.001,
            task_type="binary_classification",
        ),
    )

    print("\nRunning AutoFeatureEngineer...")
    engineer = AutoFeatureEngineer(config)
    X_train_eng = engineer.fit_transform(X_train, y_train, X_test=X_test)
    X_test_eng = engineer.transform(X_test)

    print(f"  Features before: {X_train.shape[1]}")
    print(f"  Features after:  {X_train_eng.shape[1]}")

    if engineer.selection_engineer_ is not None:
        sel = engineer.selection_engineer_
        if sel.features_dropped_:
            print(f"  Features dropped: {len(sel.features_dropped_)}")

    # Train classifier
    print("\nTraining RandomForestClassifier...")
    X_train_clean = X_train_eng.select_dtypes(include="number").fillna(0)
    X_test_clean = X_test_eng.select_dtypes(include="number").fillna(0)

    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train_clean, y_train)

    train_auc = roc_auc_score(y_train, model.predict_proba(X_train_clean)[:, 1])
    test_auc = roc_auc_score(y_test, model.predict_proba(X_test_clean)[:, 1])
    print(f"  Train AUC: {train_auc:.4f}")
    print(f"  Test AUC:  {test_auc:.4f}")

    # Baseline
    print("\nBaseline (numeric only, no engineering)...")
    numeric_cols = X_train.select_dtypes(include="number").columns.tolist()
    X_train_base = X_train[numeric_cols].fillna(0)
    X_test_base = X_test[numeric_cols].fillna(0)

    baseline = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    baseline.fit(X_train_base, y_train)
    base_auc = roc_auc_score(y_test, baseline.predict_proba(X_test_base)[:, 1])
    print(f"  Baseline Test AUC: {base_auc:.4f}")

    improvement = (test_auc - base_auc) / base_auc * 100
    print(f"\n  AUC Improvement: {improvement:.1f}%")


if __name__ == "__main__":
    main()

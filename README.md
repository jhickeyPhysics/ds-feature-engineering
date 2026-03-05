# ds_feature_engineering

A Python package collating the best preprocessing and feature engineering techniques from Kaggle to improve model development. It provides an interface to automatically engineer and select features for modelling, supporting binary classification and regression tasks.

Supports both **pandas** and **PySpark** DataFrames.

## Installation

```bash
uv add ds-feature-engineering
```

With PySpark support:

```bash
uv add "ds-feature-engineering[spark]"
```

## Quick Start

### Pandas

```python
import pandas as pd
from ds_feature_engineering.auto import AutoConfig, AutoFeatureEngineer
from ds_feature_engineering.missing.config import MissingConfig
from ds_feature_engineering.encoding.config import EncodingConfig
from ds_feature_engineering.selection.config import SelectionConfig

config = AutoConfig(
    missing=MissingConfig(imputation_strategy="median"),
    encoding=EncodingConfig(target_encode=True, frequency_encode=True),
    selection=SelectionConfig(correlation_threshold=0.95, task_type="regression"),
)

engineer = AutoFeatureEngineer(config)
X_train_eng = engineer.fit_transform(X_train, y_train)
X_test_eng = engineer.transform(X_test)
```

All pandas transformers follow the scikit-learn `BaseEstimator` / `TransformerMixin` interface, so they work with `Pipeline`, `clone`, and other sklearn utilities.

### PySpark

```python
from ds_feature_engineering.spark_auto import SparkAutoConfig, SparkAutoFeatureEngineer
from ds_feature_engineering.missing.config import MissingConfig
from ds_feature_engineering.encoding.config import EncodingConfig

config = SparkAutoConfig(
    missing=MissingConfig(imputation_strategy="median"),
    encoding=EncodingConfig(target_encode=True, frequency_encode=True),
)

engineer = SparkAutoFeatureEngineer(config)
df_train_eng = engineer.fit_transform(df_train, y_col="target")
df_test_eng = engineer.transform(df_test)
```

Spark engineers share the same config classes as their pandas counterparts. The target column is passed by name (`y_col`) rather than as a separate array.

## Modules

The pipeline applies modules in the following order. Each module can be used independently or orchestrated via `AutoFeatureEngineer` (pandas) or `SparkAutoFeatureEngineer` (PySpark).

### 1. Missing Value Engineering (`missing/`)

Generates features from missingness patterns before imputing remaining nulls.

| Technique | Description |
|-----------|-------------|
| **Missing indicators** | Binary flag per column indicating whether the value was originally missing. Only created when the column's missing rate exceeds `indicator_threshold`. |
| **Row missing count** | Integer column counting how many values are missing in each row. Captures overall data quality per observation. |
| **Missingness pattern features** | Identifies groups of columns that are always missing together (correlated missingness) and encodes each pattern as a single feature. |
| **Imputation** | Fills remaining nulls using a configurable strategy: `median`, `mean`, `mode`, or `constant`. Statistics are learned from training data and applied consistently to test data. |

### 2. Categorical Encoding (`encoding/`)

Converts categorical features into numeric representations. All encodings create new columns (originals are preserved) and use training-set statistics at transform time.

| Technique | Description |
|-----------|-------------|
| **Target encoding** | Replaces each category with the smoothed mean of the target variable. Uses cross-fold computation during training to prevent target leakage. The smoothing parameter blends category means with the global mean, regularising rare categories. |
| **Frequency encoding** | Replaces each category with its proportion in the training set. Unseen categories receive zero. |
| **Ordinal encoding** | Maps categories to integers ordered by their target mean. Captures the ordinal relationship between categories and the target. |
| **Leave-one-out encoding** | For each row, computes the target mean of all other rows sharing the same category. Reduces overfitting compared to naive target encoding. |
| **Weight of Evidence (WoE)** | Log-ratio of the proportion of positive to negative class members within each category. Binary classification only. Handles zero counts with Laplace smoothing. |

### 3. Numerical Transformations (`transformations/`)

Applies mathematical transformations to numeric features, creating new columns for each transformation so the model can select the most useful representation.

| Technique | Description |
|-----------|-------------|
| **Log transform** | Applies `log1p(x)` to compress right-skewed distributions. Negative values are clipped to zero before transformation. |
| **Power transform** | Yeo-Johnson (handles negative values) or Box-Cox (positive values only) normalisation. Learned parameters are stored for consistent test-time application. |
| **Quantile / rank transform** | Maps feature values to a normal distribution via their ranks. Makes features robust to outliers and comparable in scale. |
| **Winsorization** | Clips outliers at configurable percentile bounds (default 1st and 99th). Percentile values are learned from training data. |
| **Binning** | Discretises continuous features into bins using quantile (equal-frequency) or uniform (equal-width) strategies. Useful for capturing non-linear relationships in linear models. |
| **Polynomial features** | Generates degree-2+ interaction and power terms from numeric columns. Configurable degree and interaction-only mode. |

### 4. Group-by Aggregations (`aggregations/`)

Creates features capturing group-level statistics and each row's relationship to its group. Requires specifying `group_by_columns` (categorical columns to group by).

| Technique | Description |
|-----------|-------------|
| **Basic aggregations** | Computes configurable statistics (mean, std, min, max, median, sum, count) of numeric columns within each group. |
| **Group deviation** | `value - group_mean`. Measures how far each observation deviates from its group average. |
| **Group z-score** | `(value - group_mean) / group_std`. Standardised deviation within each group. |
| **Group ratio** | `value / group_mean`. Captures relative magnitude compared to the group average. |
| **Group rank** | Rank of each value within its group (ascending). Captures relative position. |
| **Group nunique** | Count of unique values per group for categorical columns. Measures group diversity. |

### 5. Feature Interactions (`interactions/`)

Generates pairwise features from arithmetic operations on numeric column pairs.

| Technique | Description |
|-----------|-------------|
| **Multiply** | `a * b`. Captures joint effects and interactions between features. |
| **Divide** | `a / b`. Captures relative magnitudes and ratios. Division by zero produces `NaN`. |
| **Add** | `a + b`. Captures combined quantities. |
| **Subtract** | `a - b`. Captures spreads, gaps, and differences. |
| **Ratio-to-sum** | `a / (a + b)`. Captures proportions and share of total. |

Column pairs are generated via `itertools.combinations` with a configurable `max_pairs` cap to prevent feature explosion. Explicit `column_pairs` can also be provided.

### 6. Out-of-Fold Predictions (`oof/`)

Generates meta-features from base estimators using cross-validation, plus optional pseudo labelling for semi-supervised learning. **Pandas only** — sklearn k-fold does not translate to distributed Spark.

| Technique | Description |
|-----------|-------------|
| **OOF predictions** | For each estimator, trains k-fold models and produces a new feature column containing the out-of-fold prediction for every training row. For test data, predictions are averaged across all k models. Uses `predict` for regression and `predict_proba[:, 1]` for classification. |
| **Pseudo labelling** | Generates pseudo labels for unlabelled data using cross-fold trained models. For classification, includes only rows where `max(predict_proba) >= confidence_threshold`. For regression, uses cross-fold prediction standard deviation as a confidence measure. Returns augmented `(X, y)` combining original and pseudo-labelled data. |

### 7. Feature Selection (`selection/`)

Identifies and removes redundant, noisy, drifted, or leaky features. All methods expose diagnostic attributes for inspection.

| Technique | Description |
|-----------|-------------|
| **High correlation filter** | Computes pairwise Pearson correlation among numeric features. When a pair exceeds the threshold (default 0.95), one feature is dropped. |
| **Feature importance** | Fits a configurable estimator (e.g. `RandomForestRegressor`) and removes features whose normalised importance falls below `importance_threshold`. |
| **Null importance** | Target permutation test. Compares real feature importances against importances computed on shuffled targets across multiple rounds. Features whose real importance doesn't exceed the configured percentile of the null distribution are dropped. |
| **Mutual information** | Computes mutual information between each feature and the target using `mutual_info_regression` or `mutual_info_classif`. Features below `mi_threshold` are removed. |
| **Adversarial validation** | Trains a `RandomForestClassifier` to distinguish train from test data. Features with high importance in this classifier have drifted between splits and are removed. Requires passing `X_test` to `fit()`. |
| **Target leakage detection** | Flags features with suspiciously high Pearson correlation to the target (default threshold 0.99). These features likely contain information that would not be available at prediction time. |

## PySpark Support

Every module except OOF has a Spark equivalent (`spark_engineer.py` alongside `engineer.py`). Key differences from the pandas API:

- Target is passed as a column name (`y_col="target"`) rather than a separate array
- Spark engineers inherit from `SparkBaseFeatureEngineer` (no sklearn dependency)
- Selection ML methods sample data to the driver for sklearn model fitting (configurable `max_sample_size`)
- `pyspark` is an optional dependency — install via `pip install ds-feature-engineering[spark]`

| Pandas | PySpark |
|--------|---------|
| `AutoFeatureEngineer` | `SparkAutoFeatureEngineer` |
| `MissingValueEngineer` | `SparkMissingValueEngineer` |
| `CategoricalEncoder` | `SparkCategoricalEncoder` |
| `NumericalTransformer` | `SparkNumericalTransformer` |
| `AggregationEngineer` | `SparkAggregationEngineer` |
| `InteractionEngineer` | `SparkInteractionEngineer` |
| `FeatureSelector` | `SparkFeatureSelector` |
| `OOFEngineer` | *not supported* |

## Architecture

```
src/ds_feature_engineering/
  auto.py              # AutoFeatureEngineer orchestrator (pandas)
  spark_auto.py        # SparkAutoFeatureEngineer orchestrator (PySpark)
  base.py              # BaseFeatureEngineer (sklearn compatible)
  spark_base.py        # SparkBaseFeatureEngineer (PySpark base)
  constants.py         # Shared constants
  types.py             # TaskType enum
  missing/             # Missing value engineering
  encoding/            # Categorical encoding
  transformations/     # Numerical transformations
  aggregations/        # Group-by aggregations
  interactions/        # Pairwise interactions
  oof/                 # Out-of-fold predictions & pseudo labelling (pandas only)
  selection/           # Feature selection
examples/              # Example scripts with synthetic data
tests/                 # Unit and regression tests (394 tests)
```

## Development

```bash
uv sync                          # Install dependencies
uv run pytest                    # Run all tests
uv run pytest -m "not spark"     # Run pandas tests only
uv run pytest tests/unit/ -v     # Run unit tests verbosely
uv run ruff check .              # Lint
uv run ruff format .             # Format
uv run mypy src/                 # Type check
```

## Examples

Example scripts demonstrating package usage are in the `examples/` directory:

- **`regression_pipeline.py`** — Full auto pipeline for a regression task with synthetic data.
- **`classification_pipeline.py`** — Auto pipeline for binary classification with encoding, transformations, and selection.
- **`module_by_module.py`** — Using each module independently and chaining transforms manually.

```bash
uv run python examples/regression_pipeline.py
uv run python examples/classification_pipeline.py
uv run python examples/module_by_module.py
```

## Key Assumptions

- The primary user is a data scientist familiar with Python.
- Downstream models may be of any form: tree-based, parametric, or otherwise.
- All transformers learn statistics at `fit` time and apply them at `transform` time for proper train/test separation.

import numpy as np
import pandas as pd
import pytest


@pytest.fixture()
def df_with_missing() -> pd.DataFrame:
    """DataFrame with various missingness patterns for testing."""
    rng = np.random.default_rng(42)
    n = 100
    data = {
        "num_a": rng.normal(0, 1, n).astype(float),
        "num_b": rng.normal(5, 2, n).astype(float),
        "cat_a": rng.choice(["x", "y", "z"], n),
    }
    df = pd.DataFrame(data)

    # Inject missing values
    df.loc[0:9, "num_a"] = np.nan  # 10% missing
    df.loc[0:4, "num_b"] = np.nan  # 5% missing

    # Correlated missingness: cat_a missing whenever num_b is missing
    df.loc[0:4, "cat_a"] = np.nan

    return df


@pytest.fixture()
def df_no_missing() -> pd.DataFrame:
    """DataFrame with no missing values."""
    return pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0],
            "b": [4.0, 5.0, 6.0],
        }
    )

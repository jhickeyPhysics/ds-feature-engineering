import numpy as np
import pandas as pd
import pytest

# Auto-skip tests marked with @pytest.mark.spark when pyspark is not installed
try:
    import pyspark  # noqa: F401

    _has_pyspark = True
except ImportError:
    _has_pyspark = False


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "spark: marks tests requiring PySpark")


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    if not _has_pyspark:
        skip_spark = pytest.mark.skip(reason="pyspark not installed")
        for item in items:
            if "spark" in item.keywords:
                item.add_marker(skip_spark)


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


if _has_pyspark:
    from pyspark.sql import SparkSession

    @pytest.fixture(scope="session")
    def spark() -> SparkSession:
        """Session-scoped local Spark instance for testing."""
        session = (
            SparkSession.builder.master("local[*]")
            .appName("ds-feature-engineering-tests")
            .config("spark.sql.shuffle.partitions", "2")
            .config("spark.ui.enabled", "false")
            .getOrCreate()
        )
        yield session  # type: ignore[misc]
        session.stop()

from ds_feature_engineering.aggregations.config import AggregationConfig
from ds_feature_engineering.aggregations.engineer import AggregationEngineer

__all__ = ["AggregationConfig", "AggregationEngineer"]

try:
    from ds_feature_engineering.aggregations.spark_engineer import (
        SparkAggregationEngineer,  # noqa: F401
    )

    __all__.append("SparkAggregationEngineer")
except ImportError:
    pass

from ds_feature_engineering.interactions.config import InteractionConfig
from ds_feature_engineering.interactions.engineer import InteractionEngineer

__all__ = ["InteractionConfig", "InteractionEngineer"]

try:
    from ds_feature_engineering.interactions.spark_engineer import (
        SparkInteractionEngineer,  # noqa: F401
    )

    __all__.append("SparkInteractionEngineer")
except ImportError:
    pass

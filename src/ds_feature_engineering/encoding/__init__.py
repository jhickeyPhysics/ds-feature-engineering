from ds_feature_engineering.encoding.config import EncodingConfig
from ds_feature_engineering.encoding.engineer import CategoricalEncoder

__all__ = ["CategoricalEncoder", "EncodingConfig"]

try:
    from ds_feature_engineering.encoding.spark_engineer import SparkCategoricalEncoder  # noqa: F401

    __all__.append("SparkCategoricalEncoder")
except ImportError:
    pass

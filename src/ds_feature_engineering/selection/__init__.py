from ds_feature_engineering.selection.config import SelectionConfig
from ds_feature_engineering.selection.engineer import FeatureSelector

__all__ = ["FeatureSelector", "SelectionConfig"]

try:
    from ds_feature_engineering.selection.spark_engineer import SparkFeatureSelector  # noqa: F401

    __all__.append("SparkFeatureSelector")
except ImportError:
    pass

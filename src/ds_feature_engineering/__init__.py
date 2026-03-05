from pathlib import Path

from ds_feature_engineering.auto import AutoConfig, AutoFeatureEngineer
from ds_feature_engineering.base import BaseFeatureEngineer
from ds_feature_engineering.types import TaskType

__version__ = (Path(__file__).resolve().parent.parent / ".version").read_text().strip()

__all__ = [
    "AutoConfig",
    "AutoFeatureEngineer",
    "BaseFeatureEngineer",
    "TaskType",
    "__version__",
]

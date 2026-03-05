from enum import Enum


class TaskType(str, Enum):
    """Supported prediction task types."""

    REGRESSION = "regression"
    BINARY_CLASSIFICATION = "binary_classification"

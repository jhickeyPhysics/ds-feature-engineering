from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class BinningConfig(BaseModel):
    """Configuration for binning transformation.

    Parameters
    ----------
    n_bins : int
        Number of bins to create.
    strategy : {"quantile", "uniform"}
        Binning strategy — ``"quantile"`` for equal-frequency bins,
        ``"uniform"`` for equal-width bins.

    Examples
    --------
    >>> cfg = BinningConfig(n_bins=10, strategy="quantile")
    >>> cfg.n_bins
    10
    """

    n_bins: int = Field(default=10, ge=2)
    strategy: Literal["quantile", "uniform"] = "quantile"


class PolynomialConfig(BaseModel):
    """Configuration for polynomial feature generation.

    Parameters
    ----------
    degree : int
        Maximum polynomial degree.
    interaction_only : bool
        If ``True``, only interaction terms (no powers) are produced.

    Examples
    --------
    >>> cfg = PolynomialConfig(degree=2, interaction_only=True)
    >>> cfg.interaction_only
    True
    """

    degree: int = Field(default=2, ge=2, le=4)
    interaction_only: bool = True


class TransformationConfig(BaseModel):
    """Configuration for numerical feature transformations.

    Parameters
    ----------
    log_transform : bool
        Apply ``log1p`` to numeric columns and append as new features.
    power_transform : {"yeo-johnson", "box-cox"} or None
        Power transformation method. ``None`` disables.
    quantile_transform : bool
        Apply rank / quantile transformation to a normal distribution.
    winsorize : bool
        Clip outliers at configurable percentiles.
    winsorize_limits : tuple[float, float]
        Lower and upper percentile bounds for winsorization.
    binning : BinningConfig or None
        Binning configuration. ``None`` disables binning.
    polynomial : PolynomialConfig or None
        Polynomial feature configuration. ``None`` disables.
    columns : list[str] or None
        Specific columns to transform. ``None`` means all numeric columns.

    Examples
    --------
    >>> cfg = TransformationConfig(log_transform=True, winsorize=True)
    >>> cfg.log_transform
    True
    """

    log_transform: bool = Field(
        default=True,
        description="Apply log1p transformation.",
    )
    power_transform: Literal["yeo-johnson", "box-cox"] | None = Field(
        default=None,
        description="Power transformation method.",
    )
    quantile_transform: bool = Field(
        default=False,
        description="Apply quantile (rank) transformation.",
    )
    winsorize: bool = Field(
        default=False,
        description="Clip outliers at percentile bounds.",
    )
    winsorize_limits: tuple[float, float] = Field(
        default=(0.01, 0.99),
        description="Lower and upper percentile bounds for winsorization.",
    )
    binning: BinningConfig | None = Field(
        default=None,
        description="Binning configuration.",
    )
    polynomial: PolynomialConfig | None = Field(
        default=None,
        description="Polynomial feature configuration.",
    )
    columns: list[str] | None = Field(
        default=None,
        description="Columns to transform. None means all numeric columns.",
    )

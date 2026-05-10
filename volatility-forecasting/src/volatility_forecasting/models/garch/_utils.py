"""Shared utilities for GARCH-family volatility forecasters."""
from __future__ import annotations

import numpy as np
import pandas as pd

VARIANCE_FLOOR = 1e-12
RETURN_SCALE = 100.0
VARIANCE_RESCALE = RETURN_SCALE**2


def clean_returns(returns: pd.Series) -> pd.Series:
    """Return finite float returns with missing values removed."""
    out = pd.Series(returns).astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    if out.empty:
        raise ValueError("returns series is empty after dropping NaN/inf")
    return out


def scale_returns(returns: pd.Series) -> pd.Series:
    """Scale log returns to percentage points for stable arch estimation."""
    return clean_returns(returns) * RETURN_SCALE


def unscale_variance(variance_forecast: float) -> float:
    """Convert variance from percentage-return units back to log-return units."""
    variance = float(variance_forecast) / VARIANCE_RESCALE
    if not np.isfinite(variance):
        return VARIANCE_FLOOR
    return max(variance, VARIANCE_FLOOR)
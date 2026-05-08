"""Feature construction for HAR-family models.

Implements the daily/weekly/monthly lag aggregations used by Corsi (2009)
HAR-RV and the negative-truncated-return aggregations used by Corsi & Reno
(2012) HAR-L.

Convention for predicting RV at date t: regressors are computed from RV
strictly before t (i.e., from rv.shift(1)). Weekly = 5-day mean, monthly =
22-day mean.
"""
from __future__ import annotations

import pandas as pd

HAR_LAG_DAILY = 1
HAR_LAG_WEEKLY = 5
HAR_LAG_MONTHLY = 22


def build_har_features(rv: pd.Series) -> pd.DataFrame:
    """Daily/weekly/monthly lagged-RV regressors per Corsi (2009)."""
    rv = pd.Series(rv).astype(float)
    shifted = rv.shift(1)
    return pd.DataFrame(
        {
            "rv_d": shifted,
            "rv_w": shifted.rolling(HAR_LAG_WEEKLY).mean(),
            "rv_m": shifted.rolling(HAR_LAG_MONTHLY).mean(),
        }
    )


def build_leverage_features(returns: pd.Series) -> pd.DataFrame:
    """Daily/weekly/monthly negative-truncated-return regressors per Corsi & Reno (2012).

    Uses r^-_t = min(r_t, 0). Aggregations are simple means at the 5-day and
    22-day horizons.
    """
    returns = pd.Series(returns).astype(float)
    r_neg = returns.clip(upper=0.0)
    shifted = r_neg.shift(1)
    return pd.DataFrame(
        {
            "rl_d": shifted,
            "rl_w": shifted.rolling(HAR_LAG_WEEKLY).mean(),
            "rl_m": shifted.rolling(HAR_LAG_MONTHLY).mean(),
        }
    )

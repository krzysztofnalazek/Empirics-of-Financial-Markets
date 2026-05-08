"""Hurst-parameter estimator via the variation-of-variation method.

Standard q=2 variant of Gatheral, Jaisson & Rosenbaum (2018):

    m(Delta) = (1/N) sum_t |log sigma^2_{t+Delta} - log sigma^2_t|^q

For a self-similar series with Hurst parameter H, log m(Delta) ~ q*H * log Delta + c,
so H is recovered as slope/q from a log-log regression across Delta.

CAVEAT: on noisy daily proxies (Yang-Zhang), the proxy-noise term adds an
i.i.d. component to log-variance which biases the H estimate toward 0.5
(short-memory). Reading H estimates from YZ requires this caveat; the
notebook compares YZ vs Oxford-Man H estimates where both are available.

Reference
---------
Gatheral, J., Jaisson, T., & Rosenbaum, M. (2018). Volatility is rough.
Quantitative Finance, 18(6), 933-949.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class HurstEstimate:
    """Result of variation-of-variation Hurst estimation."""

    H: float
    slope: float
    intercept: float
    r2: float
    q: int
    lags: np.ndarray
    log_moments: np.ndarray


def estimate_hurst(
    log_var: pd.Series | np.ndarray,
    q: int = 2,
    max_lag: int = 30,
) -> HurstEstimate:
    """Estimate Hurst exponent via log-log regression of q-th absolute moments."""
    arr = np.asarray(log_var, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size < max_lag * 4:
        raise ValueError(
            f"need at least {max_lag * 4} non-NaN observations; got {arr.size}"
        )

    lags = np.arange(1, max_lag + 1)
    moments = np.empty(max_lag, dtype=float)
    for i, delta in enumerate(lags):
        diffs = arr[delta:] - arr[:-delta]
        moments[i] = float(np.mean(np.abs(diffs) ** q))

    log_lags = np.log(lags)
    log_moments = np.log(moments)
    result = stats.linregress(log_lags, log_moments)
    H = result.slope / q

    return HurstEstimate(
        H=float(H),
        slope=float(result.slope),
        intercept=float(result.intercept),
        r2=float(result.rvalue ** 2),
        q=q,
        lags=lags,
        log_moments=log_moments,
    )

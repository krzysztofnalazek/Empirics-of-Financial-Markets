"""Rough-volatility forecaster.

Pipeline per fit:
1. log_var = log(variance) on the training window.
2. Estimate H via variation-of-variation (q=2) on log_var.
3. Build kernel feature x(t) = sum_{k=0..K-1} w_k(H) * log_var_{t-k}
   with w_k from the discretized Riemann-Liouville fractional kernel
   (sum_k w_k = 1).
4. OLS regression of log_var_{t+1} on x(t):
       log_var_{t+1} = alpha + beta * x(t) + e
5. Forecast in variance space with Jensen correction:
       sigma^2_{t+1} = exp(alpha + beta * x(t) + 0.5 * sigma^2_resid)

A 2-parameter (alpha, beta) fit on top of the H estimate. Captures the spirit
of Bennedsen, Lunde & Pakkanen (2022) without full TBSS parametric estimation.
beta close to 1 implies the kernel projection is well-calibrated; smaller
beta indicates OLS shrinkage toward the unconditional mean.

CAVEAT: Yang-Zhang variance is a noisy daily proxy; H estimated from log YZ
variance is biased toward 0.5. The OLS step partly absorbs this bias via beta
and the resid_var Jensen term. Read H estimates with the proxy-noise caveat.

References
----------
Gatheral, J., Jaisson, T., & Rosenbaum, M. (2018). Volatility is rough.
Quantitative Finance, 18(6), 933-949.
Bennedsen, M., Lunde, A., & Pakkanen, M. S. (2022). Decoupling the short-
and long-term behavior of stochastic volatility. Journal of Financial
Econometrics, 20(5), 961-1006.
"""
from __future__ import annotations

from typing import Self

import numpy as np
import pandas as pd
import statsmodels.api as sm

from ._utils import DEFAULT_TRUNCATION_K, kernel_weights
from .hurst import estimate_hurst

VARIANCE_FLOOR = 1e-12


class RoughForecaster:
    """Rough-volatility forecaster (fractional-kernel projection of log-variance)."""

    name: str = "rough"

    def __init__(
        self,
        K: int = DEFAULT_TRUNCATION_K,
        hurst_max_lag: int = 30,
    ) -> None:
        self.K = K
        self.hurst_max_lag = hurst_max_lag
        self.H_: float | None = None
        self.weights_: np.ndarray | None = None
        self.coef_: pd.Series | None = None
        self.resid_var_: float | None = None
        self.fit_result_ = None

    def _build_feature(self, log_var: np.ndarray) -> np.ndarray:
        """x(t) = sum_{k=0}^{K-1} w_k * log_var[t-k], aligned to log_var index."""
        n = len(log_var)
        feature = np.full(n, np.nan)
        if n >= self.K:
            feature[self.K - 1 :] = np.convolve(log_var, self.weights_, mode="valid")
        return feature

    def fit(self, variance: pd.Series, returns: pd.Series | None = None) -> Self:
        var_arr = np.asarray(pd.Series(variance).astype(float).values)
        if (var_arr <= 0).any():
            raise ValueError("variance must be strictly positive")
        log_var = np.log(var_arr)

        H_est = estimate_hurst(log_var, q=2, max_lag=self.hurst_max_lag)
        self.H_ = float(np.clip(H_est.H, 0.01, 0.99))
        self.weights_ = kernel_weights(self.K, self.H_)

        feature = self._build_feature(log_var)
        # Predict log_var[t+1] from feature[t]
        y = log_var[1:]
        x = feature[:-1]
        mask = ~np.isnan(x)
        if mask.sum() < 30:
            raise ValueError(
                f"too few usable training points ({mask.sum()}); window may be smaller than K + buffer"
            )

        X = pd.DataFrame({"const": 1.0, "x_K": x[mask]})
        self.fit_result_ = sm.OLS(y[mask], X).fit()
        self.coef_ = self.fit_result_.params.copy()
        self.resid_var_ = float(self.fit_result_.mse_resid)
        return self

    def _next_features(
        self, variance: pd.Series, returns: pd.Series | None = None
    ) -> dict[str, float]:
        """Regressor row for forecasting one day after the end of `variance`."""
        if self.weights_ is None:
            raise RuntimeError("model not fit")
        var_arr = np.asarray(pd.Series(variance).astype(float).values)
        if len(var_arr) < self.K:
            raise ValueError(f"need at least K={self.K} observations; got {len(var_arr)}")
        log_var_window = np.log(var_arr[-self.K :])
        x_K = float(np.dot(self.weights_, log_var_window[::-1]))
        return {"const": 1.0, "x_K": x_K}

    def forecast(
        self,
        variance: pd.Series,
        returns: pd.Series | None = None,
        horizon: int = 1,
    ) -> float:
        """One-step-ahead variance forecast (Jensen-corrected exponentiation)."""
        if horizon != 1:
            raise NotImplementedError("only one-step-ahead is supported")
        if self.coef_ is None or self.resid_var_ is None:
            raise RuntimeError("model not fit")
        feats = self._next_features(variance, returns)
        log_pred = float(sum(self.coef_[name] * feats[name] for name in self.coef_.index))
        return max(float(np.exp(log_pred + 0.5 * self.resid_var_)), VARIANCE_FLOOR)

    def rolling_forecast(
        self,
        variance: pd.Series,
        returns: pd.Series | None = None,
        window: int = 1000,
        proxy_used: str = "yz",
    ) -> pd.DataFrame:
        """Rolling-window one-step-ahead forecasts (same scheme as HARRV)."""
        n = len(variance)
        if window <= self.K:
            raise ValueError(f"window must exceed truncation K={self.K}")
        if n <= window:
            raise ValueError(f"need more than {window} observations; got {n}")

        forecasts: list[dict] = []
        for t in range(window, n):
            train_var = variance.iloc[t - window : t]
            train_ret = returns.iloc[t - window : t] if returns is not None else None
            self.fit(train_var, train_ret)
            pred = self.forecast(train_var, train_ret)
            forecasts.append({"date": variance.index[t], "forecast_variance": pred})

        out = pd.DataFrame(forecasts)
        out["model"] = self.name
        out["proxy_used"] = proxy_used
        return out[["date", "model", "forecast_variance", "proxy_used"]]

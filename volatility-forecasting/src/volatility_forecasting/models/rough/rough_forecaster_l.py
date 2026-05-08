"""Rough-volatility forecaster with leverage extension.

Extends RoughForecaster by adding a third OLS regressor: a kernel-weighted
leverage signal using the same Riemann-Liouville fractional kernel and the
same Hurst parameter H estimated from log-variance.

    log_var_{t+1} = alpha + beta * x_K(t) + gamma * L_K(t) + eps

with
    x_K(t) = sum_{k=0}^{K-1} w_k(H) * log_var_{t-k}     (variance kernel)
    L_K(t) = sum_{k=0}^{K-1} w_k(H) * r^-_{t-k}         (leverage kernel)
    r^-_t  = min(r_t, 0)                                (negative-truncated return)

Same kernel weights, same H, three OLS parameters total. gamma should be
negative for a real leverage effect: gamma * L_K(t) > 0 when L_K(t) < 0
(history dominated by negative shocks), pushing the variance forecast up.

This is the rough-family asymmetric variant; pairs with HAR-L and GJR-GARCH
in the project's 3x2 asymmetry grid.

Reference
---------
Corsi, F., & Reno, R. (2012). Discrete-time volatility forecasting with
persistent leverage effect... Journal of Business & Economic Statistics,
30(3), 368-380.  (Source of the negative-truncated-return asymmetry term;
the rough-family adaptation here pairs that asymmetry term with the
fractional kernel of Gatheral, Jaisson & Rosenbaum 2018.)
"""
from __future__ import annotations

from typing import Self

import numpy as np
import pandas as pd
import statsmodels.api as sm

from ._utils import kernel_weights
from .hurst import estimate_hurst
from .rough_forecaster import VARIANCE_FLOOR, RoughForecaster


class RoughForecasterL(RoughForecaster):
    """RoughForecaster + kernel-weighted leverage feature (shared H)."""

    name: str = "rough_l"

    def __init__(
        self,
        K: int = 500,
        hurst_max_lag: int = 30,
        include_leverage: bool = True,
    ) -> None:
        super().__init__(K=K, hurst_max_lag=hurst_max_lag)
        self.include_leverage = include_leverage

    def _build_leverage_feature(self, returns: np.ndarray) -> np.ndarray:
        """L_K(t) = sum_{k=0}^{K-1} w_k(H) * r^-_{t-k}, aligned to returns index."""
        n = len(returns)
        feature = np.full(n, np.nan)
        if n >= self.K:
            r_neg = np.clip(returns, a_min=None, a_max=0.0)
            feature[self.K - 1 :] = np.convolve(r_neg, self.weights_, mode="valid")
        return feature

    def fit(self, variance: pd.Series, returns: pd.Series | None = None) -> Self:
        if returns is None:
            raise ValueError("RoughForecasterL requires a returns series for the leverage term")

        var_arr = np.asarray(pd.Series(variance).astype(float).values)
        if (var_arr <= 0).any():
            raise ValueError("variance must be strictly positive")
        log_var = np.log(var_arr)
        ret_arr = np.asarray(pd.Series(returns).astype(float).values)

        H_est = estimate_hurst(log_var, q=2, max_lag=self.hurst_max_lag)
        self.H_ = float(np.clip(H_est.H, 0.01, 0.99))
        self.weights_ = kernel_weights(self.K, self.H_)

        x_K = self._build_feature(log_var)
        L_K = self._build_leverage_feature(ret_arr)

        y = log_var[1:]
        x_K_lag = x_K[:-1]
        L_K_lag = L_K[:-1]
        mask = ~(np.isnan(x_K_lag) | np.isnan(L_K_lag))
        if mask.sum() < 30:
            raise ValueError(f"too few usable training points ({mask.sum()})")

        cols: dict[str, object] = {"const": 1.0, "x_K": x_K_lag[mask]}
        if self.include_leverage:
            cols["L_K"] = L_K_lag[mask]
        X = pd.DataFrame(cols)

        self.fit_result_ = sm.OLS(y[mask], X).fit()
        self.coef_ = self.fit_result_.params.copy()
        self.resid_var_ = float(self.fit_result_.mse_resid)
        return self

    def _next_features(
        self, variance: pd.Series, returns: pd.Series | None = None
    ) -> dict[str, float]:
        if returns is None:
            raise ValueError("RoughForecasterL requires returns for forecasting")
        feats = super()._next_features(variance, returns)
        if self.include_leverage:
            ret_arr = np.asarray(pd.Series(returns).astype(float).values)
            if len(ret_arr) < self.K:
                raise ValueError(f"need at least K={self.K} returns; got {len(ret_arr)}")
            ret_window = np.clip(ret_arr[-self.K :], a_min=None, a_max=0.0)
            feats["L_K"] = float(np.dot(self.weights_, ret_window[::-1]))
        return feats

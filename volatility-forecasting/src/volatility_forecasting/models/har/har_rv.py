"""HAR-RV: Heterogeneous Autoregressive model of Realized Volatility.

Corsi (2009) original formulation, modeling variance directly (not log-variance):

    RV_t = c + b_d * RV_{t-1} + b_w * RV(w)_{t-1} + b_m * RV(m)_{t-1} + e

with RV(w), RV(m) the 5-day and 22-day means of RV, all indexed at t-1.
OLS via statsmodels. Forecasts are floored at a small positive value to
guard against rare negative OLS predictions when fit on noisy proxies.

Reference
---------
Corsi, F. (2009). A simple approximate long-memory model of realized
volatility. Journal of Financial Econometrics, 7(2), 174-196.
"""
from __future__ import annotations

from typing import Self

import pandas as pd
import statsmodels.api as sm

from ._utils import build_har_features

VARIANCE_FLOOR = 1e-7  # below min observed YZ variance (1.1e-6); avoids QLIKE blowup


class HARRV:
    """HAR-RV (Corsi 2009). Sklearn-style fit / forecast / rolling_forecast."""

    name: str = "har_rv"

    def __init__(self) -> None:
        self.coef_: pd.Series | None = None
        self.feature_names_: list[str] = ["const", "rv_d", "rv_w", "rv_m"]
        self.fit_result_ = None  # statsmodels RegressionResults, for diagnostics

    def _design(
        self, variance: pd.Series, returns: pd.Series | None = None
    ) -> tuple[pd.DataFrame, pd.Series]:
        """Build (X, y) for OLS, dropping rows with NaN regressors."""
        features = build_har_features(variance)
        df = features.copy()
        df["__y__"] = pd.Series(variance).astype(float)
        df = df.dropna()
        X = sm.add_constant(df[["rv_d", "rv_w", "rv_m"]], has_constant="add")
        return X, df["__y__"]

    def fit(self, variance: pd.Series, returns: pd.Series | None = None) -> Self:
        """Fit the HAR-RV regression by OLS."""
        X, y = self._design(variance, returns)
        self.fit_result_ = sm.OLS(y, X).fit()
        self.coef_ = self.fit_result_.params.copy()
        return self

    def _next_features(
        self, variance: pd.Series, returns: pd.Series | None = None
    ) -> dict[str, float]:
        """Regressor row for predicting one day after the end of `variance`."""
        return {
            "const": 1.0,
            "rv_d": float(variance.iloc[-1]),
            "rv_w": float(variance.iloc[-5:].mean()),
            "rv_m": float(variance.iloc[-22:].mean()),
        }

    def _predict_from_features(self, features: dict[str, float]) -> float:
        if self.coef_ is None:
            raise RuntimeError("model has not been fit")
        pred = sum(self.coef_[name] * features[name] for name in self.feature_names_)
        return max(float(pred), VARIANCE_FLOOR)

    def forecast(
        self,
        variance: pd.Series,
        returns: pd.Series | None = None,
        horizon: int = 1,
    ) -> float:
        """One-step-ahead forecast given training data ending at the last index."""
        if horizon != 1:
            raise NotImplementedError("only one-step-ahead forecasting is supported")
        return self._predict_from_features(self._next_features(variance, returns))

    def rolling_forecast(
        self,
        variance: pd.Series,
        returns: pd.Series | None = None,
        window: int = 1000,
        proxy_used: str = "yz",
    ) -> pd.DataFrame:
        """Rolling-window one-step-ahead forecasts.

        For each t in [window, len-1], refit on variance.iloc[t-window:t] and
        forecast variance.iloc[t]. Returns columns [date, model,
        forecast_variance, proxy_used].
        """
        n = len(variance)
        if window <= 22:
            raise ValueError("window must exceed the monthly lag (22)")
        if n <= window:
            raise ValueError(f"need more than {window} observations; got {n}")

        forecasts: list[dict] = []
        for t in range(window, n):
            train_var = variance.iloc[t - window : t]
            train_ret = returns.iloc[t - window : t] if returns is not None else None
            self.fit(train_var, train_ret)
            pred = self.forecast(train_var, train_ret)
            forecasts.append(
                {"date": variance.index[t], "forecast_variance": pred}
            )

        out = pd.DataFrame(forecasts)
        out["model"] = self.name
        out["proxy_used"] = proxy_used
        return out[["date", "model", "forecast_variance", "proxy_used"]]

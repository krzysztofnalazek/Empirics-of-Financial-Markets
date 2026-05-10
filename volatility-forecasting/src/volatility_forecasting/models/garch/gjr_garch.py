"""GJR-GARCH(1,1,1) volatility forecaster."""
from __future__ import annotations

from typing import Self

import pandas as pd
from arch import arch_model

from ._utils import VARIANCE_FLOOR, scale_returns, unscale_variance


class GJRGARCH:
    """GJR-GARCH(1,1,1) rolling one-step-ahead variance forecaster."""

    name: str = "gjr_garch"

    def __init__(self) -> None:
        self.fit_result_ = None

    def fit(self, returns: pd.Series) -> Self:
        y = scale_returns(returns)

        model = arch_model(
            y,
            mean="Zero",
            vol="GARCH",
            p=1,
            o=1,
            q=1,
            dist="normal",
            rescale=False,
        )

        self.fit_result_ = model.fit(disp="off", show_warning=False)
        return self

    def forecast(self, returns: pd.Series, horizon: int = 1) -> float:
        if horizon != 1:
            raise NotImplementedError("only one-step-ahead forecasting is supported")

        if self.fit_result_ is None:
            raise RuntimeError("model has not been fit")

        fcst = self.fit_result_.forecast(horizon=1, reindex=False)
        variance_scaled = fcst.variance.iloc[-1, 0]

        return max(unscale_variance(float(variance_scaled)), VARIANCE_FLOOR)

    def rolling_forecast(
        self,
        returns: pd.Series,
        window: int = 1000,
        proxy_used: str = "yz",
    ) -> pd.DataFrame:
        returns = pd.Series(returns).astype(float).dropna()
        n = len(returns)

        if n <= window:
            raise ValueError(f"need more than {window} observations; got {n}")

        forecasts: list[dict] = []

        for t in range(window, n):
            train_ret = returns.iloc[t - window : t]

            self.fit(train_ret)
            pred = self.forecast(train_ret)

            forecasts.append(
                {
                    "date": returns.index[t],
                    "forecast_variance": float(pred),
                }
            )

        out = pd.DataFrame(forecasts)
        out["date"] = pd.to_datetime(out["date"])
        out["model"] = self.name
        out["forecast_variance"] = out["forecast_variance"].astype(float)
        out["proxy_used"] = proxy_used

        return out[["date", "model", "forecast_variance", "proxy_used"]]
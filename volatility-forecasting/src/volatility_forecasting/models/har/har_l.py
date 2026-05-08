"""HAR-L: HAR with leverage (Corsi & Reno 2012).

Adds three asymmetric terms to baseline HAR-RV: negative-truncated returns
r^-_t = min(r_t, 0), aggregated at daily, weekly, and monthly horizons.

    RV_t = c + b_d * RV_{t-1} + b_w * RV(w)_{t-1} + b_m * RV(m)_{t-1}
              + g_d * r^-_{t-1} + g_w * r^-(w)_{t-1} + g_m * r^-(m)_{t-1} + e

Per Corsi & Reno (JBES 2012), this is the canonical "Leverage HAR" (LHAR)
in the published HAR literature. r^- is signed (<= 0), so the leverage
coefficients are typically negative when the leverage effect is real:
g_j * r^-_{t-1} > 0 when r^-_{t-1} < 0.

Reference
---------
Corsi, F., & Reno, R. (2012). Discrete-time volatility forecasting with
persistent leverage effect and the link with continuous-time volatility
modeling. Journal of Business & Economic Statistics, 30(3), 368-380.
"""
from __future__ import annotations

import pandas as pd
import statsmodels.api as sm

from ._utils import build_har_features, build_leverage_features
from .har_rv import HARRV


class HARL(HARRV):
    """HAR-RV + three Corsi-Reno (2012) negative-return leverage terms."""

    name: str = "har_l"

    def __init__(self, include_leverage: bool = True) -> None:
        super().__init__()
        self.include_leverage = include_leverage
        if include_leverage:
            self.feature_names_ = [
                "const", "rv_d", "rv_w", "rv_m", "rl_d", "rl_w", "rl_m"
            ]

    def _design(
        self, variance: pd.Series, returns: pd.Series | None = None
    ) -> tuple[pd.DataFrame, pd.Series]:
        if returns is None:
            raise ValueError("HARL requires a returns series for the leverage terms")

        var_features = build_har_features(variance)
        lev_features = build_leverage_features(returns).reindex(var_features.index)
        df = pd.concat([var_features, lev_features], axis=1)
        df["__y__"] = pd.Series(variance).astype(float)
        df = df.dropna()

        cols = ["rv_d", "rv_w", "rv_m"]
        if self.include_leverage:
            cols += ["rl_d", "rl_w", "rl_m"]
        X = sm.add_constant(df[cols], has_constant="add")
        return X, df["__y__"]

    def _next_features(
        self, variance: pd.Series, returns: pd.Series | None = None
    ) -> dict[str, float]:
        if returns is None:
            raise ValueError("HARL requires returns for forecasting")
        feats = super()._next_features(variance, returns)
        if self.include_leverage:
            r_neg = returns.clip(upper=0.0)
            feats["rl_d"] = float(r_neg.iloc[-1])
            feats["rl_w"] = float(r_neg.iloc[-5:].mean())
            feats["rl_m"] = float(r_neg.iloc[-22:].mean())
        return feats

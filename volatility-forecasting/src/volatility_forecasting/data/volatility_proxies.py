"""Daily volatility proxies.

Implements two proxies for latent daily variance:

(a) Yang-Zhang (2000), per-day decomposition (project's primary proxy).
(b) Oxford-Man Realized Library archived realized variance (robustness check).

Yang-Zhang per-day formulation (Yang & Zhang 2000; Molnar 2012):

    sigma^2_YZ(t) = o_t^2 + k * c_t^2 + (1 - k) * sigma^2_RS(t)

where
    o_t       = log(O_t / C_{t-1})              # overnight return
    c_t       = log(C_t / O_t)                  # open-to-close return
    u_t       = log(H_t / O_t)
    d_t       = log(L_t / O_t)
    RS(t)     = u_t (u_t - c_t) + d_t (d_t - c_t)   # single-day Rogers-Satchell
    k         = 0.34 / (1.34 + (N+1)/(N-1)) at N=22  ->  k ~ 0.157

This is the per-day variant used as a daily proxy in forecasting work; the
windowed YZ would average each component over a rolling window.

References
----------
Yang, D., & Zhang, Q. (2000). Drift-independent volatility estimation based
    on high, low, open, and close prices. Journal of Business, 73(3), 477-491.
Molnar, P. (2012). Properties of range-based volatility estimators.
    International Review of Financial Analysis, 23, 20-29.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

YZ_N = 22
YZ_K = 0.34 / (1.34 + (YZ_N + 1) / (YZ_N - 1))  # ~ 0.1568

OXMAN_DEFAULT_COLUMN = "rv5_ss"


def yang_zhang_variance(ohlc: pd.DataFrame, k: float = YZ_K) -> pd.Series:
    """Per-day Yang-Zhang variance proxy from an OHLC DataFrame."""
    required = {"open", "high", "low", "close"}
    missing = required - set(ohlc.columns)
    if missing:
        raise ValueError(f"yang_zhang_variance: missing columns {missing}")

    open_ = ohlc["open"].astype(float)
    high = ohlc["high"].astype(float)
    low = ohlc["low"].astype(float)
    close = ohlc["close"].astype(float)
    close_prev = close.shift(1)

    o = np.log(open_ / close_prev)
    c = np.log(close / open_)
    u = np.log(high / open_)
    d = np.log(low / open_)

    rs = u * (u - c) + d * (d - c)
    var = o**2 + k * c**2 + (1.0 - k) * rs
    var.name = "yz_variance"
    return var


def load_oxford_man(
    path: Path | str | None = None,
    column: str = OXMAN_DEFAULT_COLUMN,
    symbol: str = ".SPX",
) -> pd.Series | None:
    """Load archived Oxford-Man realized variance for `symbol`.

    Returns a Series indexed by date with the chosen RV column, or None
    (with a warning) if the file is absent. The Oxford-Man Realized Library
    was discontinued in 2022; expected file is the standard CSV with columns
    [Symbol, rv5, rv5_ss, bv, ...] and a date column.
    """
    if path is None:
        path = (
            Path(__file__).resolve().parents[2]
            / "data"
            / "raw"
            / "oxfordmanrealizedvolatilityindices.csv"
        )
    path = Path(path)

    if not path.exists():
        logger.warning(
            "Oxford-Man archive not found at %s; oxman_variance will be NaN. "
            "Place the archived CSV there to enable the robustness proxy.",
            path,
        )
        return None

    df = pd.read_csv(path)
    date_col = _detect_date_column(df)
    df[date_col] = pd.to_datetime(df[date_col], utc=True, errors="coerce").dt.tz_convert(None)

    symbol_col = "Symbol" if "Symbol" in df.columns else "symbol"
    if symbol_col not in df.columns:
        raise ValueError("Oxford-Man CSV missing Symbol column")
    if column not in df.columns:
        raise ValueError(
            f"Oxford-Man CSV missing column '{column}'; available: {list(df.columns)}"
        )

    sub = df[df[symbol_col] == symbol].copy()
    if sub.empty:
        logger.warning("Oxford-Man archive has no rows for symbol=%s", symbol)
        return None

    sub = sub.dropna(subset=[date_col]).set_index(date_col).sort_index()
    sub.index = sub.index.normalize()
    sub.index.name = "date"
    return sub[column].rename("oxman_variance")


def _detect_date_column(df: pd.DataFrame) -> str:
    for cand in ("Date", "date", "DateTime", "datetime", "Unnamed: 0"):
        if cand in df.columns:
            return cand
    return df.columns[0]

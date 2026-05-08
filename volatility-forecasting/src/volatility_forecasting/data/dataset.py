"""Build the canonical project dataset.

Combines OHLC, log returns, both volatility proxies, and a calm/crisis
regime label into a single tidy DataFrame written to
data/processed/sp500_volatility.parquet.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .loader import DEFAULT_END, DEFAULT_START, download_ohlc
from .volatility_proxies import load_oxford_man, yang_zhang_variance

logger = logging.getLogger(__name__)

DEFAULT_CRISIS_WINDOWS: tuple[tuple[str, str], ...] = (
    ("2008-09-01", "2009-06-30"),  # GFC
    ("2020-02-15", "2020-06-30"),  # COVID shock
    ("2022-01-01", "2022-12-31"),  # rate-hike year
)


def build_dataset(
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    crisis_windows: tuple[tuple[str, str], ...] = DEFAULT_CRISIS_WINDOWS,
    oxman_path: Path | str | None = None,
    output_path: Path | str | None = None,
) -> pd.DataFrame:
    """Build the project dataset for [start, end] and write a parquet copy."""
    ohlc = download_ohlc(start=start, end=end)
    log_return = np.log(ohlc["close"] / ohlc["close"].shift(1))

    yz_var = yang_zhang_variance(ohlc)
    oxman_var = load_oxford_man(path=oxman_path)

    df = pd.DataFrame(
        {
            "open": ohlc["open"],
            "high": ohlc["high"],
            "low": ohlc["low"],
            "close": ohlc["close"],
            "log_return": log_return,
            "yz_variance": yz_var,
            "yz_volatility": np.sqrt(yz_var),
        },
        index=ohlc.index,
    )

    if oxman_var is not None:
        oxman_aligned = oxman_var.reindex(df.index)
        df["oxman_variance"] = oxman_aligned
        df["oxman_volatility"] = np.sqrt(oxman_aligned)
    else:
        df["oxman_variance"] = np.nan
        df["oxman_volatility"] = np.nan

    df["regime"] = _label_regime(df.index, crisis_windows)
    df = df.dropna(subset=["log_return", "yz_variance"]).copy()

    if output_path is None:
        output_path = (
            Path(__file__).resolve().parents[2]
            / "data"
            / "processed"
            / "sp500_volatility.parquet"
        )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path)
    logger.info("wrote %d rows to %s", len(df), output_path)
    return df


def _label_regime(
    index: pd.DatetimeIndex,
    crisis_windows: tuple[tuple[str, str], ...],
) -> pd.Series:
    regime = pd.Series("calm", index=index, name="regime")
    for start, end in crisis_windows:
        mask = (index >= pd.Timestamp(start)) & (index <= pd.Timestamp(end))
        regime.loc[mask] = "crisis"
    return regime

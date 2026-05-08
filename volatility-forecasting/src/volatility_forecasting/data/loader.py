"""S&P 500 OHLC data loader.

Downloads daily OHLC data from Yahoo Finance via yfinance and caches locally
as parquet so re-runs are free. The loader is the only entry point that
touches the network; downstream modules consume the cached parquet.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

DEFAULT_TICKER = "^GSPC"
DEFAULT_START = "2005-01-01"
DEFAULT_END = "2024-12-31"


def download_ohlc(
    ticker: str = DEFAULT_TICKER,
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    cache_path: Path | str | None = None,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Download daily OHLC for `ticker` between `start` and `end`, cached as parquet."""
    if cache_path is None:
        cache_path = (
            Path(__file__).resolve().parents[2]
            / "data"
            / "raw"
            / f"{_safe_name(ticker)}_{start}_{end}.parquet"
        )
    cache_path = Path(cache_path)

    if cache_path.exists() and not force_refresh:
        logger.info("loading cached OHLC from %s", cache_path)
        return pd.read_parquet(cache_path)

    logger.info("downloading %s OHLC from yfinance: %s -> %s", ticker, start, end)
    raw = yf.download(ticker, start=start, end=end, auto_adjust=False, progress=False)
    if raw.empty:
        raise RuntimeError(f"yfinance returned no data for {ticker} {start}..{end}")

    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    df = (
        raw[["Open", "High", "Low", "Close", "Volume"]]
        .rename(columns=str.lower)
        .copy()
    )
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "date"

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path)
    return df


def _safe_name(ticker: str) -> str:
    return ticker.replace("^", "").replace("/", "_")

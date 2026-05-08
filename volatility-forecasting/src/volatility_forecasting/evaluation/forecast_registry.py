"""Joint forecast registry.

Loads every model's rolling-forecast parquet from results/forecasts/ and
concatenates them into a single multi-model, multi-proxy DataFrame for the
joint SPA evaluation.

Expected per-file schema (frozen contract — every contributor must match):

    columns:
        date              datetime64[ns]   forecast target date
                                           (one-step-ahead from training cutoff)
        model             str              short model identifier:
                                              HAR family:    'har_rv', 'har_l'
                                              rough family:  'rough', 'rough_l'
                                              GARCH family:  'garch_n', 'garch_t',
                                                             'gjr_garch', 'egarch'
        forecast_variance float64          strictly-positive predicted daily
                                           variance for `date`
        proxy_used        str              'yz'  -> Yang-Zhang range-based variance
                                           'oxman' -> Oxford-Man rv5_ss

    index:        RangeIndex (no special index)
    file naming:  {model}_{proxy}.parquet
    no duplicates on (date, model, proxy_used)

The registry is the single hand-off point between the HAR/rough track
(Krzysiek) and the GARCH track (Benek). GARCH outputs MUST conform to this
schema; `load_forecasts(strict=True)` validates and raises early.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

EXPECTED_COLUMNS: list[str] = ["date", "model", "forecast_variance", "proxy_used"]


def load_forecasts(
    directory: Path | str | None = None,
    strict: bool = True,
) -> pd.DataFrame:
    """Load and concatenate every *.parquet file under `directory`."""
    if directory is None:
        directory = (
            Path(__file__).resolve().parents[2] / "results" / "forecasts"
        )
    directory = Path(directory)

    files = sorted(directory.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files found in {directory}")

    frames: list[pd.DataFrame] = []
    for f in files:
        df = pd.read_parquet(f)
        if strict:
            _validate_schema(df, source=f.name)
        frames.append(df)

    registry = pd.concat(frames, ignore_index=True)
    registry["date"] = pd.to_datetime(registry["date"])
    return registry


def summarize_registry(registry: pd.DataFrame) -> pd.DataFrame:
    """Per-(model, proxy) count and date coverage; useful for sanity checks."""
    summary = (
        registry.groupby(["model", "proxy_used"], as_index=False)
        .agg(
            n=("forecast_variance", "size"),
            first_date=("date", "min"),
            last_date=("date", "max"),
            median_variance=("forecast_variance", "median"),
        )
        .sort_values(["proxy_used", "model"])
        .reset_index(drop=True)
    )
    return summary


def _validate_schema(df: pd.DataFrame, source: str) -> None:
    """Strict per-file schema check; raises on any drift."""
    cols = list(df.columns)
    if cols != EXPECTED_COLUMNS:
        raise ValueError(
            f"{source}: column mismatch.\n"
            f"  expected {EXPECTED_COLUMNS}\n"
            f"  got      {cols}"
        )
    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        raise TypeError(
            f"{source}: 'date' must be datetime; got {df['date'].dtype}"
        )
    if not pd.api.types.is_float_dtype(df["forecast_variance"]):
        raise TypeError(
            f"{source}: 'forecast_variance' must be float; got "
            f"{df['forecast_variance'].dtype}"
        )
    if (df["forecast_variance"] <= 0).any():
        raise ValueError(f"{source}: 'forecast_variance' must be strictly positive")
    if df.duplicated(subset=["date", "model", "proxy_used"]).any():
        raise ValueError(
            f"{source}: duplicate (date, model, proxy_used) tuples"
        )

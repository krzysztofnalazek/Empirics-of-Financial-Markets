"""Tests for the data pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from volatility_forecasting.data.dataset import DEFAULT_CRISIS_WINDOWS, _label_regime, build_dataset
from volatility_forecasting.data.volatility_proxies import yang_zhang_variance


@pytest.fixture(scope="module")
def synthetic_ohlc() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 60
    dates = pd.bdate_range("2020-01-01", periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    open_ = close * np.exp(rng.normal(0, 0.005, n))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.005, n)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.005, n)))
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close},
        index=dates,
    )


def test_yang_zhang_strictly_positive(synthetic_ohlc: pd.DataFrame) -> None:
    var = yang_zhang_variance(synthetic_ohlc).dropna()
    assert (var > 0).all(), "Yang-Zhang variance must be strictly positive"


def test_yang_zhang_first_row_nan(synthetic_ohlc: pd.DataFrame) -> None:
    var = yang_zhang_variance(synthetic_ohlc)
    assert pd.isna(var.iloc[0]), "first YZ value should be NaN (no previous close)"


def test_yang_zhang_missing_columns_raises() -> None:
    bad = pd.DataFrame({"open": [1.0], "high": [1.0]})
    with pytest.raises(ValueError, match="missing columns"):
        yang_zhang_variance(bad)


def test_regime_labelling_covers_all_three_windows() -> None:
    idx = pd.bdate_range("2008-01-01", "2023-01-01")
    regime = _label_regime(idx, DEFAULT_CRISIS_WINDOWS)
    assert (regime.loc["2008-09-15":"2009-06-30"] == "crisis").all()
    assert (regime.loc["2020-03-01":"2020-04-30"] == "crisis").all()
    assert (regime.loc["2022-06-01":"2022-12-31"] == "crisis").all()
    assert (regime.loc["2010-01-01":"2010-12-31"] == "calm").all()
    assert set(regime.unique()) <= {"calm", "crisis"}


def test_build_dataset_smoke(tmp_path) -> None:
    """End-to-end: hits yfinance once, then cached. Verifies schema invariants.

    Writes to a temp output path so this test does NOT overwrite the
    canonical production dataset at data/processed/sp500_volatility.parquet.
    """
    df = build_dataset(
        start="2010-01-01",
        end="2011-12-31",
        output_path=tmp_path / "sp500_volatility.parquet",
    )

    critical = [
        "open", "high", "low", "close", "log_return",
        "yz_variance", "yz_volatility", "regime",
    ]
    assert df[critical].notna().all().all(), "no NaN allowed in critical columns"

    assert (df["yz_variance"] > 0).all()
    assert (df["yz_volatility"] > 0).all()

    assert df.index.is_monotonic_increasing
    assert df.index.is_unique

    expected_lr = np.log(df["close"]).diff().dropna()
    pd.testing.assert_series_equal(
        df["log_return"].loc[expected_lr.index],
        expected_lr,
        check_names=False,
    )

    assert set(df["regime"].unique()) <= {"calm", "crisis"}

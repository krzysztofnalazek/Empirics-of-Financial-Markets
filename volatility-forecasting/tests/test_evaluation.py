"""Tests for the forecast registry."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volatility_forecasting.evaluation.forecast_registry import (
    EXPECTED_COLUMNS,
    load_forecasts,
    summarize_registry,
)


def _write_good_parquet(directory: Path, model: str, proxy: str, n: int = 50) -> Path:
    dates = pd.bdate_range("2020-01-01", periods=n)
    df = pd.DataFrame(
        {
            "date": dates,
            "model": model,
            "forecast_variance": np.linspace(1e-4, 2e-4, n),
            "proxy_used": proxy,
        }
    )
    path = directory / f"{model}_{proxy}.parquet"
    df.to_parquet(path)
    return path


def test_load_forecasts_concatenates_and_sorts(tmp_path: Path) -> None:
    _write_good_parquet(tmp_path, "har_rv", "yz")
    _write_good_parquet(tmp_path, "har_l", "yz")
    _write_good_parquet(tmp_path, "rough", "yz")

    reg = load_forecasts(tmp_path)
    assert list(reg.columns) == EXPECTED_COLUMNS
    assert len(reg) == 150
    assert set(reg["model"].unique()) == {"har_rv", "har_l", "rough"}
    assert pd.api.types.is_datetime64_any_dtype(reg["date"])


def test_load_forecasts_rejects_negative_variance(tmp_path: Path) -> None:
    path = _write_good_parquet(tmp_path, "bad", "yz")
    df = pd.read_parquet(path)
    df.loc[0, "forecast_variance"] = -1.0
    df.to_parquet(path)
    with pytest.raises(ValueError, match="strictly positive"):
        load_forecasts(tmp_path)


def test_load_forecasts_rejects_wrong_columns(tmp_path: Path) -> None:
    path = tmp_path / "wrong_yz.parquet"
    pd.DataFrame(
        {"date": [pd.Timestamp("2020-01-01")], "model": ["x"], "vol": [0.1]}
    ).to_parquet(path)
    with pytest.raises(ValueError, match="column mismatch"):
        load_forecasts(tmp_path)


def test_load_forecasts_rejects_duplicates(tmp_path: Path) -> None:
    path = _write_good_parquet(tmp_path, "dup", "yz", n=10)
    df = pd.read_parquet(path)
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    df.to_parquet(path)
    with pytest.raises(ValueError, match="duplicate"):
        load_forecasts(tmp_path)


def test_load_forecasts_empty_directory_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_forecasts(tmp_path)


def test_summarize_registry_shape(tmp_path: Path) -> None:
    _write_good_parquet(tmp_path, "har_rv", "yz", n=30)
    _write_good_parquet(tmp_path, "har_rv", "oxman", n=20)
    _write_good_parquet(tmp_path, "har_l", "yz", n=30)
    reg = load_forecasts(tmp_path)
    summary = summarize_registry(reg)
    assert set(summary.columns) >= {
        "model", "proxy_used", "n", "first_date", "last_date", "median_variance"
    }
    assert len(summary) == 3  # three (model, proxy) pairs
    assert summary["n"].sum() == len(reg)

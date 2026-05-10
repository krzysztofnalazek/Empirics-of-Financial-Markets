"""Tests for asymmetry-grid evaluation utilities."""
from __future__ import annotations

import numpy as np
import pandas as pd

from volatility_forecasting.evaluation.asymmetry_grid import (
    absolute_error_loss,
    evaluate_losses,
    merge_forecasts_with_realized,
    qlike_loss,
    squared_error_loss,
    summarize_family_comparisons,
)


def test_qlike_zero_at_perfect_forecast() -> None:
    realized = pd.Series([1e-4, 2e-4, 3e-4])
    forecast = realized.copy()

    loss = qlike_loss(realized, forecast)

    assert np.allclose(loss.values, 0.0)


def test_squared_error_zero_at_perfect_forecast() -> None:
    realized = pd.Series([1.0, 2.0, 3.0])
    forecast = realized.copy()

    loss = squared_error_loss(realized, forecast)

    assert np.allclose(loss.values, 0.0)


def test_absolute_error_zero_at_perfect_forecast() -> None:
    realized = pd.Series([1.0, 2.0, 3.0])
    forecast = realized.copy()

    loss = absolute_error_loss(realized, forecast)

    assert np.allclose(loss.values, 0.0)


def test_merge_forecasts_with_realized() -> None:
    dates = pd.bdate_range("2020-01-01", periods=5)

    registry = pd.DataFrame(
        {
            "date": dates,
            "model": ["har_rv"] * 5,
            "forecast_variance": np.linspace(1e-4, 2e-4, 5),
            "proxy_used": ["yz"] * 5,
        }
    )

    dataset = pd.DataFrame(
        {
            "yz_variance": np.linspace(1e-4, 2e-4, 5),
            "oxman_variance": np.nan,
            "regime": ["calm"] * 5,
        },
        index=dates,
    )

    merged = merge_forecasts_with_realized(registry, dataset)

    assert "realized_variance" in merged.columns
    assert "regime" in merged.columns
    assert len(merged) == 5


def test_evaluate_losses_adds_columns() -> None:
    df = pd.DataFrame(
        {
            "realized_variance": [1e-4, 2e-4],
            "forecast_variance": [1.1e-4, 2.2e-4],
        }
    )

    out = evaluate_losses(df)

    assert {"qlike", "mse", "mae"} <= set(out.columns)


def test_summarize_family_comparisons() -> None:
    dates = pd.bdate_range("2020-01-01", periods=5)

    df = pd.DataFrame(
        {
            "date": list(dates) * 2,
            "model": ["har_rv"] * 5 + ["har_l"] * 5,
            "forecast_variance": np.linspace(1e-4, 2e-4, 10),
            "proxy_used": ["yz"] * 10,
            "realized_variance": np.linspace(1e-4, 2e-4, 10),
            "qlike": np.random.rand(10),
            "mse": np.random.rand(10),
            "mae": np.random.rand(10),
        }
    )

    summary = summarize_family_comparisons(df)

    assert len(summary) >= 1
    assert "baseline_qlike" in summary.columns
    assert "asymmetric_qlike" in summary.columns
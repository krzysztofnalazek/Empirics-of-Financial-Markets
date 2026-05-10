"""Tests for forecast diagnostics."""
from __future__ import annotations

import numpy as np
import pandas as pd

from volatility_forecasting.evaluation.diagnostics import (
    VARIANCE_FLOOR,
    summarize_forecast_diagnostics,
)


def test_summarize_forecast_diagnostics_flags_floor_and_extremes() -> None:
    dates = pd.bdate_range("2020-01-01", periods=5)

    reg = pd.DataFrame(
        {
            "date": dates,
            "model": ["x"] * 5,
            "forecast_variance": [
                VARIANCE_FLOOR,
                1e-6,
                1e-4,
                1e-2,
                2e-2,
            ],
            "proxy_used": ["yz"] * 5,
        }
    )

    out = summarize_forecast_diagnostics(
        reg,
        extreme_threshold=1e-2,
    )

    assert len(out) == 1
    assert out.loc[0, "model"] == "x"
    assert out.loc[0, "floor_count"] == 1
    assert np.isclose(out.loc[0, "floor_share"], 1 / 5)
    assert out.loc[0, "extreme_high_count"] == 2
    assert np.isclose(out.loc[0, "extreme_high_share"], 2 / 5)


def test_summarize_forecast_diagnostics_groups_by_model_and_proxy() -> None:
    dates = pd.bdate_range("2020-01-01", periods=4)

    reg = pd.DataFrame(
        {
            "date": list(dates) * 2,
            "model": ["a"] * 4 + ["b"] * 4,
            "forecast_variance": [1e-4] * 8,
            "proxy_used": ["yz"] * 4 + ["oxman"] * 4,
        }
    )

    out = summarize_forecast_diagnostics(reg)

    assert len(out) == 2
    assert set(out["model"]) == {"a", "b"}
    assert set(out["proxy_used"]) == {"yz", "oxman"}
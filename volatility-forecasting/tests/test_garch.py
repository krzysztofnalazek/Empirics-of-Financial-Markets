"""Tests for GARCH-family volatility forecasters."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from volatility_forecasting.models.garch.garch_n import GARCHN
from volatility_forecasting.models.garch._utils import VARIANCE_FLOOR


@pytest.fixture(scope="module")
def synthetic_returns() -> pd.Series:
    rng = np.random.default_rng(11)
    n = 350
    dates = pd.bdate_range("2015-01-01", periods=n)

    sigma2 = np.empty(n)
    eps = np.empty(n)
    sigma2[0] = 1e-4
    eps[0] = rng.normal(0, np.sqrt(sigma2[0]))

    for t in range(1, n):
        sigma2[t] = 1e-6 + 0.08 * eps[t - 1] ** 2 + 0.90 * sigma2[t - 1]
        eps[t] = rng.normal(0, np.sqrt(sigma2[t]))

    return pd.Series(eps, index=dates, name="log_return")


def test_garch_n_fit_and_forecast_positive(synthetic_returns: pd.Series) -> None:
    model = GARCHN().fit(synthetic_returns)
    pred = model.forecast(synthetic_returns)

    assert isinstance(pred, float)
    assert pred >= VARIANCE_FLOOR


def test_garch_n_forecast_before_fit_raises(
    synthetic_returns: pd.Series,
) -> None:
    with pytest.raises(RuntimeError, match="not been fit"):
        GARCHN().forecast(synthetic_returns)


def test_garch_n_rejects_multi_step_forecast(
    synthetic_returns: pd.Series,
) -> None:
    model = GARCHN().fit(synthetic_returns)
    with pytest.raises(NotImplementedError, match="one-step"):
        model.forecast(synthetic_returns, horizon=2)


def test_garch_n_rolling_forecast_schema_and_length(
    synthetic_returns: pd.Series,
) -> None:
    window = 200
    out = GARCHN().rolling_forecast(
        synthetic_returns,
        window=window,
        proxy_used="test",
    )

    assert list(out.columns) == ["date", "model", "forecast_variance", "proxy_used"]
    assert len(out) == len(synthetic_returns) - window
    assert (out["forecast_variance"] >= VARIANCE_FLOOR).all()
    assert out["model"].unique().tolist() == ["garch_n"]
    assert out["proxy_used"].unique().tolist() == ["test"]
    assert pd.api.types.is_datetime64_any_dtype(out["date"])


def test_garch_n_window_too_large_raises(
    synthetic_returns: pd.Series,
) -> None:
    with pytest.raises(ValueError, match="need more than"):
        GARCHN().rolling_forecast(synthetic_returns, window=len(synthetic_returns))
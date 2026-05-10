"""Tests for GARCH-family volatility forecasters."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from volatility_forecasting.models.garch._utils import VARIANCE_FLOOR
from volatility_forecasting.models.garch.egarch import EGARCH
from volatility_forecasting.models.garch.garch_n import GARCHN
from volatility_forecasting.models.garch.garch_t import GARCHT
from volatility_forecasting.models.garch.gjr_garch import GJRGARCH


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


@pytest.mark.parametrize(
    "model_cls, expected_name",
    [
        (GARCHN, "garch_n"),
        (GARCHT, "garch_t"),
        (GJRGARCH, "gjr_garch"),
        (EGARCH, "egarch"),
    ],
)
def test_garch_models_fit_and_forecast_positive(
    synthetic_returns: pd.Series,
    model_cls,
    expected_name: str,
) -> None:
    model = model_cls().fit(synthetic_returns)
    pred = model.forecast(synthetic_returns)

    assert model.name == expected_name
    assert isinstance(pred, float)
    assert pred >= VARIANCE_FLOOR


@pytest.mark.parametrize(
    "model_cls",
    [GARCHN, GARCHT, GJRGARCH, EGARCH],
)
def test_garch_models_forecast_before_fit_raises(
    synthetic_returns: pd.Series,
    model_cls,
) -> None:
    with pytest.raises(RuntimeError, match="not been fit"):
        model_cls().forecast(synthetic_returns)


@pytest.mark.parametrize(
    "model_cls",
    [GARCHN, GARCHT, GJRGARCH, EGARCH],
)
def test_garch_models_reject_multi_step_forecast(
    synthetic_returns: pd.Series,
    model_cls,
) -> None:
    model = model_cls().fit(synthetic_returns)

    with pytest.raises(NotImplementedError, match="one-step"):
        model.forecast(synthetic_returns, horizon=2)


@pytest.mark.parametrize(
    "model_cls, expected_name",
    [
        (GARCHN, "garch_n"),
        (GARCHT, "garch_t"),
        (GJRGARCH, "gjr_garch"),
        (EGARCH, "egarch"),
    ],
)
def test_garch_models_rolling_forecast_schema_and_length(
    synthetic_returns: pd.Series,
    model_cls,
    expected_name: str,
) -> None:
    window = 300

    out = model_cls().rolling_forecast(
        synthetic_returns,
        window=window,
        proxy_used="test",
    )

    assert list(out.columns) == ["date", "model", "forecast_variance", "proxy_used"]
    assert len(out) == len(synthetic_returns) - window
    assert (out["forecast_variance"] >= VARIANCE_FLOOR).all()
    assert out["model"].unique().tolist() == [expected_name]
    assert out["proxy_used"].unique().tolist() == ["test"]
    assert pd.api.types.is_datetime64_any_dtype(out["date"])


@pytest.mark.parametrize(
    "model_cls",
    [GARCHN, GARCHT, GJRGARCH, EGARCH],
)
def test_garch_models_window_too_large_raises(
    synthetic_returns: pd.Series,
    model_cls,
) -> None:
    with pytest.raises(ValueError, match="need more than"):
        model_cls().rolling_forecast(
            synthetic_returns,
            window=len(synthetic_returns),
        )
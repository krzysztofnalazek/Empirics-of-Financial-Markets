"""Tests for HAR-RV and HAR-L."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from volatility_forecasting.models.har._utils import (
    HAR_LAG_MONTHLY,
    HAR_LAG_WEEKLY,
    build_har_features,
    build_leverage_features,
)
from volatility_forecasting.models.har.har_l import HARL
from volatility_forecasting.models.har.har_rv import HARRV, VARIANCE_FLOOR


@pytest.fixture(scope="module")
def synthetic_series() -> tuple[pd.Series, pd.Series]:
    rng = np.random.default_rng(7)
    n = 500
    dates = pd.bdate_range("2010-01-01", periods=n)
    rv = np.empty(n)
    rv[0] = 1e-4
    for t in range(1, n):
        rv[t] = 0.95 * rv[t - 1] + abs(rng.normal(0, 1e-5))
    rv = pd.Series(rv + 1e-6, index=dates, name="rv")
    ret = pd.Series(rng.normal(0, np.sqrt(rv.values)), index=dates, name="ret")
    return rv, ret


def test_build_har_features_shape_and_lag_alignment(
    synthetic_series: tuple[pd.Series, pd.Series],
) -> None:
    rv, _ = synthetic_series
    feats = build_har_features(rv)
    assert list(feats.columns) == ["rv_d", "rv_w", "rv_m"]
    pd.testing.assert_series_equal(feats["rv_d"], rv.shift(1).rename("rv_d"))
    assert feats["rv_m"].iloc[: HAR_LAG_MONTHLY].isna().all()
    assert feats["rv_m"].iloc[HAR_LAG_MONTHLY:].notna().all()
    assert feats["rv_w"].iloc[: HAR_LAG_WEEKLY].isna().all()


def test_leverage_features_clipped_at_zero(
    synthetic_series: tuple[pd.Series, pd.Series],
) -> None:
    _, ret = synthetic_series
    lev = build_leverage_features(ret)
    valid = lev.dropna()
    assert (valid <= 0).all().all(), "negative-truncated returns must be <= 0"


def test_har_rv_matches_statsmodels_ols(
    synthetic_series: tuple[pd.Series, pd.Series],
) -> None:
    """Closed-form check: HARRV.fit should produce the exact statsmodels OLS result."""
    rv, _ = synthetic_series
    model = HARRV().fit(rv)

    feats = build_har_features(rv)
    df = feats.copy()
    df["y"] = rv
    df = df.dropna()
    X = sm.add_constant(df[["rv_d", "rv_w", "rv_m"]], has_constant="add")
    expected = sm.OLS(df["y"], X).fit().params

    pd.testing.assert_series_equal(model.coef_, expected, check_names=False)


def test_harl_collapses_to_harrv(
    synthetic_series: tuple[pd.Series, pd.Series],
) -> None:
    """HARL with include_leverage=False should fit identical coefficients to HARRV."""
    rv, ret = synthetic_series
    rv_model = HARRV().fit(rv)
    l_model = HARL(include_leverage=False).fit(rv, ret)
    pd.testing.assert_series_equal(rv_model.coef_, l_model.coef_, check_names=False)


def test_harl_requires_returns(
    synthetic_series: tuple[pd.Series, pd.Series],
) -> None:
    rv, _ = synthetic_series
    with pytest.raises(ValueError, match="returns"):
        HARL().fit(rv)


def test_harrv_rolling_forecast_schema_and_length(
    synthetic_series: tuple[pd.Series, pd.Series],
) -> None:
    rv, ret = synthetic_series
    window = 200
    out = HARRV().rolling_forecast(rv, ret, window=window, proxy_used="test")

    assert list(out.columns) == ["date", "model", "forecast_variance", "proxy_used"]
    assert len(out) == len(rv) - window
    assert (out["forecast_variance"] >= VARIANCE_FLOOR).all()
    assert out["model"].unique().tolist() == ["har_rv"]
    assert out["proxy_used"].unique().tolist() == ["test"]
    assert pd.api.types.is_datetime64_any_dtype(out["date"])


def test_harl_rolling_forecast_schema(
    synthetic_series: tuple[pd.Series, pd.Series],
) -> None:
    rv, ret = synthetic_series
    out = HARL().rolling_forecast(rv, ret, window=200, proxy_used="test")

    assert list(out.columns) == ["date", "model", "forecast_variance", "proxy_used"]
    assert (out["forecast_variance"] >= VARIANCE_FLOOR).all()
    assert out["model"].unique().tolist() == ["har_l"]


def test_harrv_window_too_small_raises(
    synthetic_series: tuple[pd.Series, pd.Series],
) -> None:
    rv, _ = synthetic_series
    with pytest.raises(ValueError, match="monthly lag"):
        HARRV().rolling_forecast(rv, window=10)

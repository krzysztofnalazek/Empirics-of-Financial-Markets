"""Tests for the rough-volatility forecaster."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from volatility_forecasting.models.rough._utils import kernel_weights, simulate_fbm
from volatility_forecasting.models.rough.hurst import estimate_hurst
from volatility_forecasting.models.rough.rough_forecaster import VARIANCE_FLOOR, RoughForecaster
from volatility_forecasting.models.rough.rough_forecaster_l import RoughForecasterL


def test_kernel_weights_sum_to_one_and_nonneg() -> None:
    for H in (0.05, 0.1, 0.3, 0.5, 0.7, 0.9):
        w = kernel_weights(K=200, H=H)
        assert np.isclose(w.sum(), 1.0), f"weights must sum to 1 (H={H})"
        assert (w >= 0).all(), f"weights must be non-negative (H={H})"


def test_kernel_weights_uniform_at_half() -> None:
    """At H=0.5 the integrated RL kernel reduces to uniform weights."""
    w = kernel_weights(K=100, H=0.5)
    assert np.allclose(w, 1.0 / 100)


def test_hurst_estimator_brownian_motion() -> None:
    """Brownian motion (cumsum of iid Gaussian) should yield H ~ 0.5."""
    rng = np.random.default_rng(42)
    n = 5000
    bm = np.cumsum(rng.standard_normal(n))
    est = estimate_hurst(bm, q=2, max_lag=30)
    assert 0.45 < est.H < 0.55, f"expected H~0.5 for BM; got {est.H:.4f}"
    assert est.r2 > 0.99, f"BM scaling should be near-deterministic; got R^2={est.r2:.4f}"


def test_hurst_estimator_rough_fbm() -> None:
    """fBM with H=0.1 should yield H estimate near 0.1."""
    rng = np.random.default_rng(0)
    fbm = simulate_fbm(n=1024, H=0.1, rng=rng)
    est = estimate_hurst(fbm, q=2, max_lag=30)
    assert 0.05 < est.H < 0.20, f"expected H~0.1 for fBM(0.1); got {est.H:.4f}"


@pytest.fixture(scope="module")
def synthetic_var_series() -> tuple[pd.Series, pd.Series]:
    rng = np.random.default_rng(11)
    n = 1500
    dates = pd.bdate_range("2010-01-01", periods=n)
    # Mean-reverting log-variance
    log_var = np.empty(n)
    log_var[0] = -8.0
    for t in range(1, n):
        log_var[t] = -8.0 + 0.95 * (log_var[t - 1] + 8.0) + rng.normal(0, 0.2)
    var = pd.Series(np.exp(log_var), index=dates, name="var")
    ret = pd.Series(rng.normal(0, np.sqrt(var.values)), index=dates, name="ret")
    return var, ret


def test_rough_forecaster_fit_and_forecast(
    synthetic_var_series: tuple[pd.Series, pd.Series],
) -> None:
    var, _ = synthetic_var_series
    model = RoughForecaster(K=100).fit(var)
    assert 0 < model.H_ < 1
    assert model.weights_.sum() == pytest.approx(1.0)
    pred = model.forecast(var)
    assert pred > 0 and np.isfinite(pred)


def test_rough_forecaster_rolling_forecast_schema(
    synthetic_var_series: tuple[pd.Series, pd.Series],
) -> None:
    var, ret = synthetic_var_series
    out = RoughForecaster(K=100).rolling_forecast(
        var, ret, window=300, proxy_used="test"
    )
    assert list(out.columns) == ["date", "model", "forecast_variance", "proxy_used"]
    assert len(out) == len(var) - 300
    assert (out["forecast_variance"] >= VARIANCE_FLOOR).all()
    assert np.isfinite(out["forecast_variance"]).all()
    assert out["model"].unique().tolist() == ["rough"]


def test_rough_forecaster_window_too_small(
    synthetic_var_series: tuple[pd.Series, pd.Series],
) -> None:
    var, _ = synthetic_var_series
    with pytest.raises(ValueError, match="truncation K"):
        RoughForecaster(K=100).rolling_forecast(var, window=50)


def test_rough_forecaster_rejects_nonpositive_variance() -> None:
    bad = pd.Series([0.1, -0.01, 0.05] * 200)
    with pytest.raises(ValueError, match="strictly positive"):
        RoughForecaster(K=10).fit(bad)


def test_rough_l_requires_returns(
    synthetic_var_series: tuple[pd.Series, pd.Series],
) -> None:
    var, _ = synthetic_var_series
    with pytest.raises(ValueError, match="returns"):
        RoughForecasterL(K=100).fit(var)


def test_rough_l_collapses_to_rough(
    synthetic_var_series: tuple[pd.Series, pd.Series],
) -> None:
    """RoughForecasterL with include_leverage=False should match RoughForecaster's coefs."""
    var, ret = synthetic_var_series
    rough = RoughForecaster(K=100).fit(var)
    rough_l = RoughForecasterL(K=100, include_leverage=False).fit(var, ret)
    pd.testing.assert_series_equal(rough.coef_, rough_l.coef_, check_names=False)


def test_rough_l_rolling_forecast_schema(
    synthetic_var_series: tuple[pd.Series, pd.Series],
) -> None:
    var, ret = synthetic_var_series
    out = RoughForecasterL(K=100).rolling_forecast(
        var, ret, window=300, proxy_used="test"
    )
    assert list(out.columns) == ["date", "model", "forecast_variance", "proxy_used"]
    assert len(out) == len(var) - 300
    assert (out["forecast_variance"] >= VARIANCE_FLOOR).all()
    assert np.isfinite(out["forecast_variance"]).all()
    assert out["model"].unique().tolist() == ["rough_l"]


def test_rough_l_uses_three_coefficients(
    synthetic_var_series: tuple[pd.Series, pd.Series],
) -> None:
    var, ret = synthetic_var_series
    model = RoughForecasterL(K=100).fit(var, ret)
    assert list(model.coef_.index) == ["const", "x_K", "L_K"]

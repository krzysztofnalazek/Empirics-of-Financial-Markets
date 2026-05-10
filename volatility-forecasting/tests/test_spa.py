"""Tests for bootstrap SPA utilities."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from volatility_forecasting.evaluation.spa import (
    loss_differential,
    spa_pvalue,
    stationary_bootstrap_indices,
)


def test_loss_differential_positive_when_candidate_better() -> None:
    baseline = pd.Series([3.0, 3.0, 3.0])
    candidate = pd.Series([1.0, 2.0, 1.5])

    diff = loss_differential(baseline, candidate)

    assert (diff > 0).all()


def test_stationary_bootstrap_indices_shape_and_bounds() -> None:
    rng = np.random.default_rng(1)

    idx = stationary_bootstrap_indices(
        50,
        block_probability=0.2,
        rng=rng,
    )

    assert len(idx) == 50
    assert idx.min() >= 0
    assert idx.max() < 50


def test_stationary_bootstrap_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError, match="positive"):
        stationary_bootstrap_indices(0)

    with pytest.raises(ValueError, match="block_probability"):
        stationary_bootstrap_indices(10, block_probability=0.0)


def test_spa_pvalue_small_when_candidate_strictly_better() -> None:
    rng = np.random.default_rng(7)
    diff = pd.Series(0.2 + rng.normal(0, 0.05, size=200))

    pval = spa_pvalue(
        diff,
        n_bootstrap=300,
        block_probability=0.2,
        seed=1,
    )

    assert 0 <= pval <= 1
    assert pval < 0.05


def test_spa_pvalue_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="empty"):
        spa_pvalue(pd.Series([np.nan, np.inf]))
    
"""Bootstrap tests for superior predictive ability."""
from __future__ import annotations

import numpy as np
import pandas as pd


def loss_differential(
    baseline_loss: pd.Series,
    candidate_loss: pd.Series,
) -> pd.Series:
    """Return d_t = L_baseline,t - L_candidate,t."""
    base = pd.Series(baseline_loss).astype(float)
    cand = pd.Series(candidate_loss).astype(float)

    df = pd.concat([base, cand], axis=1).dropna()
    df.columns = ["baseline", "candidate"]

    return df["baseline"] - df["candidate"]


def stationary_bootstrap_indices(
    n: int,
    *,
    block_probability: float = 0.1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate stationary-bootstrap indices.

    Politis-Romano stationary bootstrap: with probability p start a new block,
    otherwise continue the previous block circularly.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 < block_probability <= 1:
        raise ValueError("block_probability must be in (0, 1]")

    if rng is None:
        rng = np.random.default_rng()

    indices = np.empty(n, dtype=int)
    indices[0] = rng.integers(0, n)

    for t in range(1, n):
        if rng.random() < block_probability:
            indices[t] = rng.integers(0, n)
        else:
            indices[t] = (indices[t - 1] + 1) % n

    return indices


def spa_pvalue(
    loss_diff: pd.Series,
    *,
    n_bootstrap: int = 1000,
    block_probability: float = 0.1,
    seed: int = 123,
) -> float:
    """One-sided bootstrap p-value for superior predictive ability.

    Positive mean loss differential means the candidate has lower average loss
    than the baseline. The p-value is computed for H0: E[d_t] <= 0 against
    H1: E[d_t] > 0 using centered stationary bootstrap samples.
    """
    d = pd.Series(loss_diff).astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    if d.empty:
        raise ValueError("loss differential is empty after dropping NaN/inf")
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be positive")

    x = d.to_numpy()
    observed = np.sqrt(len(x)) * x.mean()

    centered = x - x.mean()
    rng = np.random.default_rng(seed)

    boot_stats = np.empty(n_bootstrap)

    for b in range(n_bootstrap):
        idx = stationary_bootstrap_indices(
            len(centered),
            block_probability=block_probability,
            rng=rng,
        )
        sample = centered[idx]
        boot_stats[b] = np.sqrt(len(sample)) * sample.mean()

    pvalue = np.mean(boot_stats >= observed)

    return float(pvalue)
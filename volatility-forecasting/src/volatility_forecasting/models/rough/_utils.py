"""Utilities for the rough-volatility forecaster.

`kernel_weights` is the production helper that produces normalized discretized
Riemann-Liouville fractional kernel weights for a given H.

`simulate_fbm` is a Cholesky-based fractional Brownian motion simulator used
only by the test suite (O(n^2) memory, O(n^3) flops).
"""
from __future__ import annotations

import numpy as np
import scipy.linalg

DEFAULT_TRUNCATION_K = 500


def kernel_weights(K: int, H: float) -> np.ndarray:
    """Normalized discretized Riemann-Liouville fractional kernel weights.

    Derived by integrating the RL kernel K(t) = t^(H-1/2) / Gamma(H+1/2)
    over unit intervals:

        w_k proportional to (k+1)^(H+1/2) - k^(H+1/2),  k = 0, ..., K-1

    normalized to sum to 1. Index 0 is the most-recent lag. For H = 0.5
    weights are uniform; for H < 0.5 (rough regime) recent observations
    dominate; for H > 0.5 older observations get heavier weight.
    """
    if K <= 0:
        raise ValueError("K must be positive")
    if H <= 0 or H >= 1:
        raise ValueError("H must be in (0, 1)")
    alpha = H + 0.5
    edges = np.arange(K + 1, dtype=float)
    integrated = edges[1:] ** alpha - edges[:-1] ** alpha
    return integrated / integrated.sum()


def simulate_fbm(n: int, H: float, rng: np.random.Generator) -> np.ndarray:
    """Cholesky-based fractional Brownian motion at unit times (length n).

    Builds the Toeplitz autocovariance of fractional Gaussian noise (fGn)
    with parameter H, draws fGn via Cholesky factorization, and accumulates
    to fBM. Test-suite helper only; for large n use Davies-Harte instead.
    """
    if H <= 0 or H >= 1:
        raise ValueError("H must be in (0, 1)")
    k = np.arange(n, dtype=float)
    gamma = 0.5 * (
        np.abs(k + 1.0) ** (2 * H)
        - 2.0 * np.abs(k) ** (2 * H)
        + np.abs(k - 1.0) ** (2 * H)
    )
    cov = scipy.linalg.toeplitz(gamma) + 1e-10 * np.eye(n)
    L = np.linalg.cholesky(cov)
    fgn = L @ rng.standard_normal(n)
    return np.cumsum(fgn)

"""Placeholder for the headline 3x2 asymmetry-grid analysis.

NO IMPLEMENTATION YET. This module documents the planned analysis so that the
structure is committed in code before the joint-evaluation work begins.
Implemented later, jointly with Benek, once all forecast parquets land.

================================================================================
PLANNED ANALYSIS
================================================================================

For each model family (GARCH, HAR, rough), compare a baseline specification
(no asymmetry) against an asymmetric variant on the same proxy and the same
out-of-sample window. Report the SPA p-value of the asymmetric variant
against the baseline as benchmark.

The grid (rows = families, columns = baseline / asymmetric variant):

                  baseline                          asymmetric
    GARCH         garch_n, garch_t                  gjr_garch, egarch
    HAR           har_rv                            har_l
    rough         rough                             rough_l   (stretch goal)

================================================================================
HEADLINE QUESTION (per row)
================================================================================

Does the asymmetric variant have superior predictive ability over the baseline
at the 5% level, using Hansen (2005) SPA with stationary bootstrap (1000
resamples; Politis & Romano 1994)?

    Yes on all three rows  -> Liu & Hung (2010) thesis generalizes across
                              families. Strong replication.
    Yes on some rows       -> Qualified finding. Magnitudes across families
                              tell us where asymmetry matters more (likely
                              shrinks as we move from GARCH to HAR to rough).
    No on the HAR row      -> Realized-variance proxy already encodes the
                              asymmetric information; HAR-L over HAR-RV is
                              not a free lunch.

================================================================================
LOSS FUNCTIONS
================================================================================

Primary: QLIKE (Patton 2011)
    L(sigma2_hat, sigma2_proxy) = sigma2_proxy / sigma2_hat
                                  - log(sigma2_proxy / sigma2_hat) - 1
    The only ranking-consistent loss under imperfect proxies (Patton 2011).
    Required when using YZ — which IS imperfect — as both target and proxy.

Secondary: MSE, MAE
    For cross-comparison with the Liu & Hung (2010) original tables.

================================================================================
SUBSAMPLES
================================================================================

Repeat the entire grid on:
    - Full out-of-sample window  (2008-12 to 2024-12)
    - Calm regime only           (mask: regime == 'calm')
    - Crisis regime only         (mask: regime == 'crisis')

The crisis-regime row is the regime-dependence test: does asymmetry matter
*more* in crises (consistent with leverage stories) or does the SPA edge
disappear when volatility is already very high?

================================================================================
OUTPUTS
================================================================================

A LaTeX-ready table of SPA p-values:
    rows:    family x subsample (3 x 3 = 9 rows)
    columns: per-proxy (yz / oxman if available)
    cells:   p-value of (asymmetric variant vs baseline benchmark)

This table IS the headline figure of the writeup.

================================================================================
DELEGATION
================================================================================

This module is jointly owned with Benek and depends on all six forecast
parquets being present. See `forecast_registry.py` for the schema Benek's
GARCH outputs must match.
"""

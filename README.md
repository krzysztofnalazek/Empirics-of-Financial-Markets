# Empirics-of-Financial-Markets

# Asymmetry in Volatility Forecasting: A Cross-Family Stress Test

## Overview

This project takes the central thesis of Liu & Hung (2010) — that **asymmetry
matters more than the choice of error distribution** for volatility forecast
accuracy — and stress-tests it beyond the setting in which it was originally
established. Liu & Hung demonstrated this within the GARCH family on the
S&P-100 (1997–2003), using intraday-based realized volatility as the proxy for
latent volatility.

We extend their hypothesis along three dimensions Liu & Hung did not explore:

1. **Across model families** — not only GARCH, but also HAR-family realized-
   volatility models and a rough-volatility forecaster.
2. **Under a different proxy regime** — Yang-Zhang range-based volatility
   (computed from freely available daily OHLC data) as the primary proxy, with
   archived Oxford-Man realized variance as a robustness check where coverage
   permits.
3. **Across volatility regimes** — a 2005–2024 sample that spans the GFC, the
   COVID shock, and the 2022 rate-hike period, allowing us to split into calm
   vs crisis subperiods.

## The asymmetry hypothesis, restated

For each of three model families, we pair a baseline specification (no
asymmetry) with an asymmetric variant. If Liu & Hung's thesis generalizes, the
asymmetric variant should outperform its baseline within every family:

| Family | Baseline (no asymmetry) | Asymmetric variant |
|---|---|---|
| GARCH | GARCH-N, GARCH-t | GJR-GARCH, EGARCH |
| HAR | HAR-RV (Corsi 2009) | HAR-L (HAR with leverage) |
| Rough | Rough-vol forecaster | Rough-vol + leverage *(stretch)* |

The *magnitude* of the improvement across families is itself the contribution.
If asymmetry uniformly dominates, Liu & Hung's thesis is reinforced. If the
gain shrinks as we move from GARCH to HAR (where the realized-vol proxy
already encodes some asymmetric information), the thesis is qualified rather
than refuted — a more nuanced finding.

## Evaluation Framework

- **Primary volatility proxy:** Yang-Zhang range-based estimator (Yang & Zhang
  2000), computed from daily OHLC data. This estimator is roughly 5–8× more
  efficient than squared returns and handles overnight gaps.
- **Robustness proxy:** Archived Oxford-Man realized variance for the years it
  covers (~2000–2022 on SPX), as a sanity check.
- **Loss functions:** MSE, MAE, and QLIKE (the latter is robust under noisy
  proxies, per Patton 2011).
- **Forecast horizon:** One-step-ahead, rolling-window estimation (window 1000
  days, matching Liu & Hung).
- **Statistical test:** Hansen (2005) Superior Predictive Ability test with
  stationary bootstrap (Politis & Romano 1994), 1000 resamples.
- **Subsample analysis:** Calm vs crisis splits to test regime-dependence.

## Why daily-only data is sufficient for our question

We are not estimating realized volatility for its own sake — we are using a
proxy to *rank* models. Yang-Zhang range-based volatility is a well-established,
well-understood proxy with known statistical properties (Molnár 2012). Crucially,
the SPA test framework is designed to work with imperfect proxies, and the
QLIKE loss function is provably ranking-consistent under such proxies.

Using a different proxy from Liu & Hung is therefore a *strength* of the
robustness story, not a limitation: if asymmetry remains dominant under a noisier
proxy, the original finding is more, not less, credible.

## Roles

The work is split along the natural model-family boundary so that each
contributor owns a coherent track, with shared responsibility for the common
evaluation pipeline and final write-up.

### Krzysiek — Data pipeline, HAR & Rough volatility track

- Source and clean S&P 500 daily OHLC data; document the data import layer so
  that both tracks consume a single, validated dataset.
- Implement the Yang-Zhang range-based volatility estimator and produce the
  canonical proxy series used across the project.
- Implement an Oxford-Man archived realized-variance loader for the
  robustness-check proxy.
- Implement HAR-RV (Corsi 2009) and HAR-L (HAR with a leverage component) —
  the latter is the central asymmetry test in the realized-vol setting.
- Implement a rough-volatility forecaster (rBergomi-inspired, adapted to the
  physical measure for forecasting). *Stretch:* extend with an asymmetric
  leverage term to complete the third row of the asymmetry grid.
- Lead the literature review on realized and rough volatility (Corsi 2009;
  Yang & Zhang 2000; Gatheral, Jaisson & Rosenbaum 2018; Bayer, Friz &
  Gatheral 2016; Bennedsen, Lunde & Pakkanen 2022).

### Benek — GARCH family track

- Implement the four GARCH-family specifications used in Liu & Hung: GARCH-N,
  GARCH-t, GJR-GARCH, EGARCH, using QMLE estimation.
- Replicate the in-sample diagnostic battery from the original paper: Ljung-Box
  on squared standardized residuals, Engle-Ng asymmetry test, and parameter
  significance tables.
- Produce one-step-ahead rolling-window forecasts on the project's canonical
  dataset, matching the output schema agreed with the HAR/rough track so that
  all model forecasts are directly comparable.
- Lead the literature review on GARCH-family modeling, including a critical
  reading of Liu & Hung (2010) and the asymmetry-vs-distribution debate
  (Awartani & Corradi 2005; Hansen & Lunde 2005; Wilhelmsson 2006).

### Joint work

- SPA test implementation and the loss-function module (MSE, MAE, QLIKE).
- Final cross-family asymmetry comparison (the 3×2 grid) and the calm-vs-
  crisis subsample analysis.
- Presentation slides and the written report.
- Discussion of limitations and directions for further work.

## Repository Structure

volatility-forecasting/
├── data/
│   ├── raw/                 # Yahoo Finance + Oxford-Man archive
│   └── processed/           # Cleaned returns, OHLC, and volatility proxies
├── src/
│   ├── data/                # Data import, OHLC, Yang-Zhang (Krzysiek)
│   ├── models/
│   │   ├── garch/           # GARCH family (Benek)
│   │   ├── har/             # HAR-RV, HAR-L (Krzysiek)
│   │   └── rough/           # Rough-volatility forecaster (Krzysiek)
│   └── evaluation/          # Loss functions, SPA test, subsample logic (joint)
├── notebooks/
├── results/
├── presentation/
└── report/

## References

Liu, H.-C., & Hung, J.-C. (2010). Forecasting S&P-100 stock index volatility.
*Expert Systems with Applications*, 37, 4928–4934.

Yang, D., & Zhang, Q. (2000). Drift-independent volatility estimation based on
high, low, open, and close prices. *Journal of Business*, 73(3), 477–491.

Molnár, P. (2012). Properties of range-based volatility estimators.
*International Review of Financial Analysis*, 23, 20–29.

Hansen, P. R. (2005). A test for superior predictive ability. *Journal of
Business and Economic Statistics*, 23(4), 365–380.

Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility
proxies. *Journal of Econometrics*, 160(1), 246–256.

Corsi, F. (2009). A simple approximate long-memory model of realized volatility.
*Journal of Financial Econometrics*, 7(2), 174–196.

Gatheral, J., Jaisson, T., & Rosenbaum, M. (2018). Volatility is rough.
*Quantitative Finance*, 18(6), 933–949.

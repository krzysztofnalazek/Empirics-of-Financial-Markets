"""Headline 3×2 asymmetry-grid analysis.

For each model family (GARCH, HAR, rough), tests whether the asymmetric variant
has superior predictive ability over the baseline using the Hansen (2005) SPA test
with stationary bootstrap (Politis & Romano 1994).

Loss functions
--------------
Primary : QLIKE (Patton 2011) — ranking-consistent under imperfect proxies.
Secondary: MSE, MAE — for cross-comparison with Liu & Hung (2010) tables.

Subsamples
----------
Full out-of-sample window, calm regime only, crisis regime only.

Output
------
DataFrame with columns:
    family, baseline, alternative, subsample, proxy,
    n_obs,
    qlike_bench, qlike_alt, spa_qlike,
    mse_bench,   mse_alt,   spa_mse,
    mae_bench,   mae_alt,   spa_mae

Interpretation: spa_qlike < 0.05 → asymmetric variant significantly better
at the 5% level under QLIKE loss.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from arch.bootstrap import StationaryBootstrap

from .forecast_registry import load_forecasts

logger = logging.getLogger(__name__)

# ── pairs: (baseline, asymmetric, family) ──────────────────────────────────
ASYMMETRY_PAIRS: list[tuple[str, str, str]] = [
    ("garch_n", "gjr_garch", "GARCH"),
    ("garch_n", "egarch",    "GARCH"),
    ("garch_t", "gjr_garch", "GARCH"),
    ("garch_t", "egarch",    "GARCH"),
    ("har_rv",  "har_l",     "HAR"),
    ("rough",   "rough_l",   "Rough"),
]

SUBSAMPLES: list[tuple[str, str | None]] = [
    ("full",   None),
    ("calm",   "calm"),
    ("crisis", "crisis"),
]

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ── loss functions ──────────────────────────────────────────────────────────

def qlike(f: np.ndarray, y: np.ndarray) -> np.ndarray:
    """QLIKE loss per Patton (2011): y/f - log(y/f) - 1."""
    ratio = y / f
    return ratio - np.log(ratio) - 1.0


def _mse(f: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (f - y) ** 2


def _mae(f: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.abs(f - y)


_LOSS_FNS: dict[str, object] = {"qlike": qlike, "mse": _mse, "mae": _mae}


# ── SPA test ────────────────────────────────────────────────────────────────

def spa_pvalue(
    loss_bench: np.ndarray,
    loss_alt: np.ndarray,
    *,
    n_boot: int = 1000,
    block_size: int | None = None,
    seed: int = 42,
) -> float:
    """Hansen (2005) SPA p-value for one alternative vs one benchmark.

    H0: alt does not outperform benchmark (E[loss_bench - loss_alt] <= 0).
    Small p → alt significantly beats benchmark.

    Uses stationary bootstrap (Politis & Romano 1994) with block_size = sqrt(n).
    """
    d = loss_bench - loss_alt  # positive means alt is better
    n = len(d)
    if block_size is None:
        block_size = max(1, int(np.sqrt(n)))

    d_bar = float(np.mean(d))

    bs = StationaryBootstrap(block_size, d, seed=seed)
    boot_means = np.array([
        float(np.mean(pos[0]))
        for pos, _ in bs.bootstrap(n_boot)
    ])

    # Consistent SPA: center bootstrap under H0 (max(d_bar, 0))
    # p-value = fraction of bootstrap samples where recentered stat >= observed
    center = max(d_bar, 0.0)
    omega = float(np.std(boot_means, ddof=0))
    if omega < 1e-15:
        return 0.0 if d_bar > 0 else 1.0

    t_obs = np.sqrt(n) * d_bar / omega
    t_boot = np.sqrt(n) * (boot_means - center) / omega
    return float(np.mean(t_boot >= t_obs))


# ── data loading ────────────────────────────────────────────────────────────

def _load_actuals(proxy: str = "yz") -> pd.DataFrame:
    """Return [date, actual_variance, regime] from the processed dataset."""
    parquet = _PROJECT_ROOT / "data" / "processed" / "sp500_volatility.parquet"
    df = pd.read_parquet(parquet)
    col = "yz_variance" if proxy == "yz" else "oxman_variance"
    return (
        df[[col, "regime"]]
        .rename(columns={col: "actual_variance"})
        .rename_axis("date")
        .reset_index()
    )


# ── main analysis ───────────────────────────────────────────────────────────

def run_asymmetry_grid(
    proxy: str = "yz",
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute the full 3-family × 3-subsample asymmetry grid.

    Returns a DataFrame with one row per (pair, subsample) containing
    mean losses and SPA p-values.
    """
    registry = load_forecasts()
    registry = registry[registry["proxy_used"] == proxy].copy()
    actuals = _load_actuals(proxy)

    merged = registry.merge(actuals, on="date", how="inner")

    y = merged["actual_variance"].values
    f = merged["forecast_variance"].values
    for loss_name, loss_fn in _LOSS_FNS.items():
        merged[f"{loss_name}_loss"] = loss_fn(f, y)

    rows: list[dict] = []

    for bench_name, alt_name, family in ASYMMETRY_PAIRS:
        bench_df = (
            merged[merged["model"] == bench_name]
            .set_index("date")[["qlike_loss", "mse_loss", "mae_loss", "regime"]]
        )
        alt_df = (
            merged[merged["model"] == alt_name]
            .set_index("date")[["qlike_loss", "mse_loss", "mae_loss"]]
        )

        paired = bench_df.join(alt_df, lsuffix="_b", rsuffix="_a", how="inner")

        for subsample_label, regime_val in SUBSAMPLES:
            sub = (
                paired
                if regime_val is None
                else paired[paired["regime"] == regime_val]
            )
            if len(sub) < 30:
                logger.warning(
                    "skipping %s vs %s | %s: only %d obs",
                    bench_name, alt_name, subsample_label, len(sub),
                )
                continue

            row: dict = {
                "family":      family,
                "baseline":    bench_name,
                "alternative": alt_name,
                "subsample":   subsample_label,
                "proxy":       proxy,
                "n_obs":       len(sub),
            }

            for loss_name in ("qlike", "mse", "mae"):
                l_b = sub[f"{loss_name}_loss_b"].values
                l_a = sub[f"{loss_name}_loss_a"].values
                row[f"{loss_name}_bench"] = float(np.mean(l_b))
                row[f"{loss_name}_alt"]   = float(np.mean(l_a))
                row[f"spa_{loss_name}"]   = spa_pvalue(
                    l_b, l_a, n_boot=n_boot, seed=seed
                )

            rows.append(row)
            logger.info(
                "%s | %s vs %s | %s | n=%d | QLIKE bench=%.6f alt=%.6f spa_p=%.3f",
                family, bench_name, alt_name, subsample_label,
                len(sub), row["qlike_bench"], row["qlike_alt"], row["spa_qlike"],
            )

    return pd.DataFrame(rows)


def print_grid(results: pd.DataFrame) -> None:
    """Print a formatted asymmetry-grid summary table."""
    print("\n=== Asymmetry Grid: SPA p-values (QLIKE) ===")
    print("  < 0.05 = asymmetric variant significantly better\n")
    pivot = results.pivot_table(
        index=["family", "baseline", "alternative"],
        columns="subsample",
        values="spa_qlike",
        aggfunc="first",
    )
    col_order = [c for c in ("full", "calm", "crisis") if c in pivot.columns]
    print(pivot[col_order].to_string(float_format=lambda x: f"{x:.3f}"))

    print("\n=== Mean QLIKE losses ===")
    for _, row in results[results["subsample"] == "full"].iterrows():
        delta = row["qlike_alt"] - row["qlike_bench"]
        direction = "better" if delta < 0 else "worse"
        print(
            f"  {row['baseline']:12s} vs {row['alternative']:12s}"
            f"  bench={row['qlike_bench']:.6f}  alt={row['qlike_alt']:.6f}"
            f"  d={delta:+.6f} ({direction})"
            f"  spa_p={row['spa_qlike']:.3f}"
        )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    results = run_asymmetry_grid(n_boot=1000)
    print_grid(results)

    out_path = _PROJECT_ROOT / "results" / "asymmetry_grid.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_path, index=False)
    logger.info("saved results to %s", out_path)

"""Forecast diagnostic utilities."""
from __future__ import annotations

import pandas as pd

VARIANCE_FLOOR = 1e-12


def summarize_forecast_diagnostics(
    registry: pd.DataFrame,
    *,
    extreme_threshold: float = 1e-2,
) -> pd.DataFrame:
    """Summarize forecast stability by model and proxy."""
    rows: list[dict] = []

    for (model, proxy), df in registry.groupby(["model", "proxy_used"]):
        fv = df["forecast_variance"]

        rows.append(
            {
                "model": model,
                "proxy_used": proxy,
                "n": len(df),
                "min": fv.min(),
                "p001": fv.quantile(0.001),
                "p01": fv.quantile(0.01),
                "median": fv.median(),
                "p99": fv.quantile(0.99),
                "p999": fv.quantile(0.999),
                "max": fv.max(),
                "floor_count": int((fv <= VARIANCE_FLOOR).sum()),
                "floor_share": float((fv <= VARIANCE_FLOOR).mean()),
                "extreme_high_count": int((fv >= extreme_threshold).sum()),
                "extreme_high_share": float((fv >= extreme_threshold).mean()),
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values(["proxy_used", "model"])
        .reset_index(drop=True)
    )
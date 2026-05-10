"""Asymmetry-grid evaluation utilities."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from volatility_forecasting.data.dataset import build_dataset
from volatility_forecasting.evaluation.forecast_registry import load_forecasts

from volatility_forecasting.evaluation.spa import (
    loss_differential,
    spa_pvalue,
)

VARIANCE_FLOOR = 1e-12


FAMILY_COMPARISONS: dict[str, list[tuple[str, str]]] = {
    "garch": [
        ("garch_n", "gjr_garch"),
        ("garch_n", "egarch"),
        ("garch_t", "gjr_garch"),
        ("garch_t", "egarch"),
    ],
    "har": [
        ("har_rv", "har_l"),
    ],
    "rough": [
        ("rough", "rough_l"),
    ],
}


def qlike_loss(
    realized_variance: pd.Series,
    forecast_variance: pd.Series,
) -> pd.Series:
    """Patton (2011) QLIKE loss."""
    realized = np.maximum(
        pd.Series(realized_variance).astype(float),
        VARIANCE_FLOOR,
    )

    forecast = np.maximum(
        pd.Series(forecast_variance).astype(float),
        VARIANCE_FLOOR,
    )

    ratio = realized / forecast

    return ratio - np.log(ratio) - 1.0


def squared_error_loss(
    realized_variance: pd.Series,
    forecast_variance: pd.Series,
) -> pd.Series:
    """Squared-error loss."""
    realized = pd.Series(realized_variance).astype(float)
    forecast = pd.Series(forecast_variance).astype(float)

    return (realized - forecast) ** 2


def absolute_error_loss(
    realized_variance: pd.Series,
    forecast_variance: pd.Series,
) -> pd.Series:
    """Absolute-error loss."""
    realized = pd.Series(realized_variance).astype(float)
    forecast = pd.Series(forecast_variance).astype(float)

    return np.abs(realized - forecast)


def merge_forecasts_with_realized(
    registry: pd.DataFrame,
    dataset: pd.DataFrame,
) -> pd.DataFrame:
    """Attach realized variance columns to forecast registry."""
    yz = (
        dataset[["yz_variance"]]
        .rename(columns={"yz_variance": "realized_yz"})
    )

    ox = (
        dataset[["oxman_variance"]]
        .rename(columns={"oxman_variance": "realized_oxman"})
    )

    regime = dataset[["regime"]]

    merged = registry.merge(
        yz,
        left_on="date",
        right_index=True,
        how="left",
    )

    merged = merged.merge(
        ox,
        left_on="date",
        right_index=True,
        how="left",
    )

    merged = merged.merge(
        regime,
        left_on="date",
        right_index=True,
        how="left",
    )

    merged["realized_variance"] = np.where(
        merged["proxy_used"] == "yz",
        merged["realized_yz"],
        merged["realized_oxman"],
    )

    return merged


def evaluate_losses(
    merged_registry: pd.DataFrame,
) -> pd.DataFrame:
    """Compute QLIKE/MSE/MAE for every forecast row."""
    out = merged_registry.copy()

    out["qlike"] = qlike_loss(
        out["realized_variance"],
        out["forecast_variance"],
    )

    out["mse"] = squared_error_loss(
        out["realized_variance"],
        out["forecast_variance"],
    )

    out["mae"] = absolute_error_loss(
        out["realized_variance"],
        out["forecast_variance"],
    )

    return out


def summarize_family_comparisons(
    evaluated_registry: pd.DataFrame,
) -> pd.DataFrame:
    """Average-loss comparison table for baseline vs asymmetric models."""
    rows: list[dict] = []

    for family, pairs in FAMILY_COMPARISONS.items():
        for baseline, asymmetric in pairs:
            base = evaluated_registry.loc[
                evaluated_registry["model"] == baseline
            ]

            asym = evaluated_registry.loc[
                evaluated_registry["model"] == asymmetric
            ]

            if base.empty or asym.empty:
                continue

            for proxy in sorted(base["proxy_used"].unique()):
                base_proxy = base.loc[base["proxy_used"] == proxy]
                asym_proxy = asym.loc[asym["proxy_used"] == proxy]

                rows.append(
                    {
                        "family": family,
                        "baseline_model": baseline,
                        "asymmetric_model": asymmetric,
                        "proxy_used": proxy,
                        "baseline_qlike": base_proxy["qlike"].mean(),
                        "asymmetric_qlike": asym_proxy["qlike"].mean(),
                        "baseline_mse": base_proxy["mse"].mean(),
                        "asymmetric_mse": asym_proxy["mse"].mean(),
                        "baseline_mae": base_proxy["mae"].mean(),
                        "asymmetric_mae": asym_proxy["mae"].mean(),
                    }
                )

    return pd.DataFrame(rows)


def build_evaluation_table(
    dataset_path: Path | str | None = None,
    forecast_dir: Path | str | None = None,
) -> pd.DataFrame:
    """Full evaluation pipeline."""
    registry = load_forecasts(forecast_dir)

    dataset = build_dataset(output_path=dataset_path)

    merged = merge_forecasts_with_realized(
        registry,
        dataset,
    )

    evaluated = evaluate_losses(merged)

    return summarize_family_comparisons(evaluated)

def build_spa_table(
    evaluated_registry: pd.DataFrame,
    *,
    loss_column: str = "qlike",
    n_bootstrap: int = 1000,
    block_probability: float = 0.1,
) -> pd.DataFrame:
    """Compute SPA p-values for all family comparisons."""
    rows: list[dict] = []

    for family, pairs in FAMILY_COMPARISONS.items():
        for baseline, asymmetric in pairs:

            base = evaluated_registry.loc[
                evaluated_registry["model"] == baseline
            ]

            asym = evaluated_registry.loc[
                evaluated_registry["model"] == asymmetric
            ]

            if base.empty or asym.empty:
                continue

            for proxy in sorted(base["proxy_used"].unique()):

                base_proxy = (
                    base.loc[base["proxy_used"] == proxy]
                    .sort_values("date")
                )

                asym_proxy = (
                    asym.loc[asym["proxy_used"] == proxy]
                    .sort_values("date")
                )

                merged = (
                    base_proxy[
                        ["date", loss_column]
                    ]
                    .rename(columns={loss_column: "baseline_loss"})
                    .merge(
                        asym_proxy[
                            ["date", loss_column]
                        ].rename(columns={loss_column: "candidate_loss"}),
                        on="date",
                        how="inner",
                    )
                )

                d = loss_differential(
                    merged["baseline_loss"],
                    merged["candidate_loss"],
                )

                pval = spa_pvalue(
                    d,
                    n_bootstrap=n_bootstrap,
                    block_probability=block_probability,
                )

                rows.append(
                    {
                        "family": family,
                        "baseline_model": baseline,
                        "asymmetric_model": asymmetric,
                        "proxy_used": proxy,
                        "loss": loss_column,
                        "mean_loss_diff": float(d.mean()),
                        "spa_pvalue": pval,
                    }
                )

    return (
        pd.DataFrame(rows)
        .sort_values(
            ["family", "proxy_used", "asymmetric_model"]
        )
        .reset_index(drop=True)
    )
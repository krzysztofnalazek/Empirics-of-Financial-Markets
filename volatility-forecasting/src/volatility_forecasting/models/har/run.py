"""HAR-family rolling-forecast orchestrator.

Loads the canonical project dataset, fits HAR-RV and HAR-L on each available
volatility proxy (Yang-Zhang always; Oxford-Man if present), and writes the
rolling-window forecasts to results/forecasts/{model}_{proxy}.parquet.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from .har_l import HARL
from .har_rv import HARRV

logger = logging.getLogger(__name__)


def run_har_pipeline(
    dataset_path: Path | str | None = None,
    output_dir: Path | str | None = None,
    window: int = 1000,
) -> dict[str, pd.DataFrame]:
    """Fit HAR-RV and HAR-L on each available proxy and save the forecasts."""
    project_root = Path(__file__).resolve().parents[3]
    if dataset_path is None:
        dataset_path = project_root / "data" / "processed" / "sp500_volatility.parquet"
    if output_dir is None:
        output_dir = project_root / "results" / "forecasts"

    dataset_path = Path(dataset_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(dataset_path)

    proxies: dict[str, str] = {"yz": "yz_variance"}
    if df["oxman_variance"].notna().any():
        proxies["oxman"] = "oxman_variance"
        logger.info("Oxford-Man proxy present; running both YZ and OxMan pipelines")
    else:
        logger.info("Oxford-Man proxy absent; running YZ pipeline only")

    outputs: dict[str, pd.DataFrame] = {}
    for proxy_label, proxy_col in proxies.items():
        proxy_var = df[proxy_col].dropna().astype(float)
        proxy_ret = df["log_return"].reindex(proxy_var.index).astype(float)
        logger.info(
            "proxy=%s: %d observations from %s to %s",
            proxy_label, len(proxy_var), proxy_var.index.min().date(), proxy_var.index.max().date(),
        )

        for model_cls in (HARRV, HARL):
            model = model_cls()
            forecasts = model.rolling_forecast(
                proxy_var, proxy_ret, window=window, proxy_used=proxy_label
            )
            out_path = output_dir / f"{model.name}_{proxy_label}.parquet"
            forecasts.to_parquet(out_path)
            logger.info("wrote %d forecasts to %s", len(forecasts), out_path)
            outputs[out_path.name] = forecasts

    return outputs


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_har_pipeline()

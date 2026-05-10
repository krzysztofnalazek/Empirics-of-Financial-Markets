"""GARCH-family rolling forecast orchestrator."""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from .egarch import EGARCH
from .garch_n import GARCHN
from .garch_t import GARCHT
from .gjr_garch import GJRGARCH

logger = logging.getLogger(__name__)


def run_garch_pipeline(
    dataset_path: Path | str | None = None,
    output_dir: Path | str | None = None,
    window: int = 1000,
) -> dict[str, pd.DataFrame]:
    """Fit all GARCH-family models and save rolling forecasts."""
    project_root = Path.cwd()

    if dataset_path is None:
        dataset_path = (
            project_root
            / "data"
            / "processed"
            / "sp500_volatility.parquet"
        )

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

    model_classes = (
        GARCHN,
        GARCHT,
        GJRGARCH,
        EGARCH,
    )

    outputs: dict[str, pd.DataFrame] = {}

    for proxy_label, proxy_col in proxies.items():
        proxy_var = df[proxy_col].dropna()

        returns = (
            df["log_return"]
            .reindex(proxy_var.index)
            .astype(float)
        )

        logger.info(
            "proxy=%s: %d observations from %s to %s",
            proxy_label,
            len(returns),
            returns.index.min().date(),
            returns.index.max().date(),
        )

        for model_cls in model_classes:
            model = model_cls()

            logger.info(
                "running %s on proxy=%s",
                model.name,
                proxy_label,
            )

            forecasts = model.rolling_forecast(
                returns,
                window=window,
                proxy_used=proxy_label,
            )

            out_path = output_dir / f"{model.name}_{proxy_label}.parquet"

            forecasts.to_parquet(out_path)

            logger.info(
                "wrote %d forecasts to %s",
                len(forecasts),
                out_path,
            )

            outputs[out_path.name] = forecasts

    return outputs


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    run_garch_pipeline()
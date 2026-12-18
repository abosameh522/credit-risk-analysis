"""Stream real multi-vintage LendingClub resolved loans into a clean local Parquet file."""

from __future__ import annotations

import argparse
import logging

from credit_risk.config import load_config
from credit_risk.data import stream_lendingclub_to_parquet
from credit_risk.logging_setup import configure_logging

LOGGER = logging.getLogger("credit_risk.fetch")


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    parser = argparse.ArgumentParser(
        description="Stream real LendingClub 2013-2018 resolved loans into Parquet"
    )
    parser.add_argument("--config", default="configs/training.yaml")
    parser.add_argument("--force", action="store_true", help="Re-download even if Parquet exists")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if cfg.dataset.parquet_path.exists() and not args.force:
        LOGGER.info(
            "Parquet already exists at %s (use --force to re-stream).",
            cfg.dataset.parquet_path,
        )
        return 0

    df = stream_lendingclub_to_parquet(
        source_url=cfg.dataset.source_url,
        output_path=cfg.dataset.parquet_path,
        target_rows=cfg.dataset.target_rows,
        min_year=cfg.dataset.min_year,
        max_year=cfg.dataset.max_year,
        random_seed=cfg.dataset.random_seed,
    )
    counts = df.groupby("issue_year")["default"].agg(["count", "mean"])
    LOGGER.info("Vintage summary:\n%s", counts.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

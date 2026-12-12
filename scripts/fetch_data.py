#!/usr/bin/env python3
"""Reproducible data acquisition script for the 50,000-loan credit origination dataset."""

from __future__ import annotations

import argparse

from credit_risk.config import load_config
from credit_risk.data import save_raw_dataset
from credit_risk.logging_setup import configure_logging


def main() -> int:
    configure_logging()
    parser = argparse.ArgumentParser(description="Generate or fetch raw credit origination dataset.")
    parser.add_argument("--config", default="configs/training.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = save_raw_dataset(cfg.dataset.raw_path, n_rows=cfg.dataset.n_rows, seed=cfg.dataset.random_seed)
    print(f"Dataset written to: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

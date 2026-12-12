"""CLI entrypoint for credit risk modeling."""

from __future__ import annotations

import argparse
import json

from credit_risk.config import load_config
from credit_risk.logging_setup import configure_logging
from credit_risk.train import run_training


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    parser = argparse.ArgumentParser(description="Credit Risk Scoring Pipeline CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    train_cmd = sub.add_parser("train", help="Train, validate, and evaluate credit risk models")
    train_cmd.add_argument("--config", default="configs/training.yaml")

    args = parser.parse_args(argv)
    if args.command == "train":
        summary = run_training(load_config(args.config))
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

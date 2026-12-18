"""CLI entrypoint for credit risk underwriting pipeline and API server."""

from __future__ import annotations

import argparse
import json

import uvicorn

from credit_risk.config import load_config
from credit_risk.logging_setup import configure_logging
from credit_risk.train import run_training


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    parser = argparse.ArgumentParser(description="Credit Risk Underwriting CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    train_cmd = sub.add_parser("train", help="Train, calibrate, and evaluate underwriting models")
    train_cmd.add_argument("--config", default="configs/training.yaml")
    train_cmd.add_argument("--fast", action="store_true", help="Use fast hyperparameters")

    serve_cmd = sub.add_parser("serve", help="Start FastAPI underwriting service")
    serve_cmd.add_argument("--host", default="0.0.0.0")
    serve_cmd.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    if args.command == "train":
        summary = run_training(load_config(args.config), fast_mode=args.fast)
        print(json.dumps(summary["sealed_test_metrics_2018"], indent=2))
        return 0
    if args.command == "serve":
        uvicorn.run("credit_risk.api:app", host=args.host, port=args.port, reload=False)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

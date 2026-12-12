"""Typed configuration loader for credit risk training and scoring."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DatasetConfig:
    n_rows: int
    random_seed: int
    raw_path: Path


@dataclass(frozen=True)
class SplitConfig:
    train_end_year: int
    val_year: int
    test_year: int


@dataclass(frozen=True)
class EconomicsConfig:
    avg_default_loss_usd: float
    avg_good_loan_profit_usd: float


@dataclass(frozen=True)
class PathsConfig:
    model_path: Path
    metrics_path: Path


@dataclass(frozen=True)
class TrainingConfig:
    dataset: DatasetConfig
    split: SplitConfig
    economics: EconomicsConfig
    paths: PathsConfig


def load_config(config_path: str | Path) -> TrainingConfig:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh)

    return TrainingConfig(
        dataset=DatasetConfig(
            n_rows=int(raw["dataset"]["n_rows"]),
            random_seed=int(raw["dataset"]["random_seed"]),
            raw_path=Path(raw["dataset"]["raw_path"]),
        ),
        split=SplitConfig(
            train_end_year=int(raw["split"]["train_end_year"]),
            val_year=int(raw["split"]["val_year"]),
            test_year=int(raw["split"]["test_year"]),
        ),
        economics=EconomicsConfig(
            avg_default_loss_usd=float(raw["economics"]["avg_default_loss_usd"]),
            avg_good_loan_profit_usd=float(raw["economics"]["avg_good_loan_profit_usd"]),
        ),
        paths=PathsConfig(
            model_path=Path(raw["paths"]["model_path"]),
            metrics_path=Path(raw["paths"]["metrics_path"]),
        ),
    )

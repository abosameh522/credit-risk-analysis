"""Typed configuration loader for credit risk underwriting pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DatasetConfig:
    source_url: str
    parquet_path: Path
    target_rows: int
    min_year: int
    max_year: int
    random_seed: int


@dataclass(frozen=True)
class SplitConfig:
    train_start_year: int
    train_end_year: int
    val_year: int
    test_year: int


@dataclass(frozen=True)
class EconomicsConfig:
    lgd: float
    ead_factor: float
    funding_cost_rate: float
    servicing_cost_rate: float
    prepayment_haircut: float


@dataclass(frozen=True)
class ModelingConfig:
    n_bootstrap: int
    calibration_method: str
    cv_folds: int


@dataclass(frozen=True)
class PathsConfig:
    model_path: Path
    metrics_path: Path
    figures_dir: Path


@dataclass(frozen=True)
class TrainingConfig:
    dataset: DatasetConfig
    split: SplitConfig
    economics: EconomicsConfig
    modeling: ModelingConfig
    paths: PathsConfig


def load_config(config_path: str | Path) -> TrainingConfig:
    """Load and validate YAML training configuration."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh)

    ds = raw["dataset"]
    sp = raw["split"]
    ec = raw["economics"]
    md = raw.get("modeling", {})
    pt = raw["paths"]

    return TrainingConfig(
        dataset=DatasetConfig(
            source_url=str(ds["source_url"]),
            parquet_path=Path(ds["parquet_path"]),
            target_rows=int(ds["target_rows"]),
            min_year=int(ds["min_year"]),
            max_year=int(ds["max_year"]),
            random_seed=int(ds["random_seed"]),
        ),
        split=SplitConfig(
            train_start_year=int(sp["train_start_year"]),
            train_end_year=int(sp["train_end_year"]),
            val_year=int(sp["val_year"]),
            test_year=int(sp["test_year"]),
        ),
        economics=EconomicsConfig(
            lgd=float(ec["lgd"]),
            ead_factor=float(ec["ead_factor"]),
            funding_cost_rate=float(ec["funding_cost_rate"]),
            servicing_cost_rate=float(ec["servicing_cost_rate"]),
            prepayment_haircut=float(ec["prepayment_haircut"]),
        ),
        modeling=ModelingConfig(
            n_bootstrap=int(md.get("n_bootstrap", 1000)),
            calibration_method=str(md.get("calibration_method", "isotonic")),
            cv_folds=int(md.get("cv_folds", 5)),
        ),
        paths=PathsConfig(
            model_path=Path(pt["model_path"]),
            metrics_path=Path(pt["metrics_path"]),
            figures_dir=Path(pt.get("figures_dir", "docs/images")),
        ),
    )

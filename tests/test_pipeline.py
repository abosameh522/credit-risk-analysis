"""End-to-end tests for temporal credit risk training and profit threshold optimization."""

from __future__ import annotations

from pathlib import Path

from credit_risk.config import (
    DatasetConfig,
    EconomicsConfig,
    PathsConfig,
    SplitConfig,
    TrainingConfig,
)
from credit_risk.train import run_training


def test_end_to_end_training_pipeline(tmp_path: Path) -> None:
    cfg = TrainingConfig(
        dataset=DatasetConfig(n_rows=2500, random_seed=11, raw_path=tmp_path / "loans.parquet"),
        split=SplitConfig(train_end_year=2022, val_year=2023, test_year=2024),
        economics=EconomicsConfig(avg_default_loss_usd=8500.0, avg_good_loan_profit_usd=1400.0),
        paths=PathsConfig(
            model_path=tmp_path / "model.joblib",
            metrics_path=tmp_path / "metrics.json",
        ),
    )
    summary = run_training(cfg)
    assert cfg.paths.model_path.exists()
    assert cfg.paths.metrics_path.exists()
    assert summary["sealed_test_metrics"]["roc_auc"] > 0.65
    assert summary["profit_lift_per_applicant_usd"] > 0.0

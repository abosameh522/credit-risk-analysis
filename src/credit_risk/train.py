"""Temporal training, model comparison, calibration, and profit-optimal threshold selection."""

from __future__ import annotations

import json
import logging
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline

from credit_risk.config import EconomicsConfig, TrainingConfig
from credit_risk.data import save_raw_dataset
from credit_risk.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_preprocessor,
    engineer_features,
)
from credit_risk.validate import validate_origination_data

logger = logging.getLogger("credit_risk.train")


def expected_profit_per_loan(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    econ: EconomicsConfig,
) -> float:
    """Compute average net expected profit per applicant for approving loans with P(default) < threshold."""
    approve = y_prob < threshold
    good_approved = np.sum(approve & (y_true == 0))
    bad_approved = np.sum(approve & (y_true == 1))
    net = good_approved * econ.avg_good_loan_profit_usd - bad_approved * econ.avg_default_loss_usd
    return float(net / max(len(y_true), 1))


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    econ: EconomicsConfig,
) -> tuple[float, float]:
    """Grid-search decision threshold on validation set to maximize expected profit per applicant."""
    grid = np.linspace(0.05, 0.50, 91)
    best_t = 0.15
    best_profit = -1e12
    for t in grid:
        profit = expected_profit_per_loan(y_true, y_prob, float(t), econ)
        if profit > best_profit:
            best_profit = profit
            best_t = float(t)
    return round(best_t, 4), round(best_profit, 2)


def _evaluate_split(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    econ: EconomicsConfig,
) -> dict[str, float]:
    approve_rate = float(np.mean(y_prob < threshold))
    approved_mask = y_prob < threshold
    approved_default_rate = (
        float(np.mean(y_true[approved_mask])) if np.any(approved_mask) else 0.0
    )
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "approval_rate": round(approve_rate, 4),
        "approved_default_rate": round(approved_default_rate, 4),
        "expected_profit_per_applicant_usd": round(
            expected_profit_per_loan(y_true, y_prob, threshold, econ), 2
        ),
    }


def run_training(config: TrainingConfig) -> dict[str, Any]:
    """Run full temporal train -> validation model selection -> sealed 2024 test evaluation."""
    if not config.dataset.raw_path.exists():
        save_raw_dataset(
            config.dataset.raw_path,
            n_rows=config.dataset.n_rows,
            seed=config.dataset.random_seed,
        )

    raw_df = pd.read_parquet(config.dataset.raw_path)
    df = validate_origination_data(raw_df)
    df = engineer_features(df)

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    train_df = df[df["issue_year"] <= config.split.train_end_year]
    val_df = df[df["issue_year"] == config.split.val_year]
    test_df = df[df["issue_year"] == config.split.test_year]

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("Temporal split produced an empty partition.")

    x_train, y_train = train_df[feature_cols], train_df["default"].to_numpy()
    x_val, y_val = val_df[feature_cols], val_df["default"].to_numpy()
    x_test, y_test = test_df[feature_cols], test_df["default"].to_numpy()

    candidates: dict[str, Pipeline] = {
        "logistic_regression": Pipeline(
            steps=[
                ("prep", build_preprocessor(scale_numeric=True)),
                ("clf", LogisticRegression(max_iter=1000, random_state=config.dataset.random_seed)),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("prep", build_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=120,
                        max_depth=10,
                        min_samples_leaf=25,
                        n_jobs=-1,
                        random_state=config.dataset.random_seed,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            steps=[
                ("prep", build_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_depth=5,
                        learning_rate=0.05,
                        max_iter=200,
                        min_samples_leaf=40,
                        random_state=config.dataset.random_seed,
                    ),
                ),
            ]
        ),
    }

    val_results: dict[str, dict[str, Any]] = {}
    fitted_models: dict[str, Pipeline] = {}

    for name, pipe in candidates.items():
        pipe.fit(x_train, y_train)
        val_prob = pipe.predict_proba(x_val)[:, 1]
        opt_thresh, _ = find_optimal_threshold(y_val, val_prob, config.economics)
        metrics = _evaluate_split(y_val, val_prob, opt_thresh, config.economics)
        metrics["optimal_threshold"] = opt_thresh
        val_results[name] = metrics
        fitted_models[name] = pipe
        logger.info(
            "Validation [%s]: ROC-AUC=%.4f PR-AUC=%.4f Brier=%.4f Profit=$%.2f/app @ t=%.3f",
            name,
            metrics["roc_auc"],
            metrics["pr_auc"],
            metrics["brier_score"],
            metrics["expected_profit_per_applicant_usd"],
            opt_thresh,
        )

    best_name = max(val_results, key=lambda k: val_results[k]["roc_auc"])
    best_model = fitted_models[best_name]
    best_threshold = float(val_results[best_name]["optimal_threshold"])

    test_prob = best_model.predict_proba(x_test)[:, 1]
    test_metrics = _evaluate_split(y_test, test_prob, best_threshold, config.economics)
    approve_all_profit = expected_profit_per_loan(y_test, np.zeros_like(test_prob), 1.0, config.economics)

    config.paths.model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model_name": best_name, "threshold": best_threshold, "pipeline": best_model},
        config.paths.model_path,
    )

    summary = {
        "dataset": {
            "total_rows": len(df),
            "train_rows": len(train_df),
            "val_rows": len(val_df),
            "test_rows": len(test_df),
            "overall_default_rate": round(float(df["default"].mean()), 4),
            "test_default_rate": round(float(y_test.mean()), 4),
        },
        "validation_comparison": val_results,
        "selected_model": best_name,
        "decision_threshold": best_threshold,
        "sealed_test_metrics": test_metrics,
        "baseline_approve_all_profit_usd": round(approve_all_profit, 2),
        "profit_lift_per_applicant_usd": round(
            test_metrics["expected_profit_per_applicant_usd"] - approve_all_profit, 2
        ),
    }

    config.paths.metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with config.paths.metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    logger.info(
        "Sealed 2024 test [%s]: ROC-AUC=%.4f PR-AUC=%.4f Profit=$%.2f/app (lift +$%.2f)",
        best_name,
        test_metrics["roc_auc"],
        test_metrics["pr_auc"],
        test_metrics["expected_profit_per_applicant_usd"],
        summary["profit_lift_per_applicant_usd"],
    )
    return summary

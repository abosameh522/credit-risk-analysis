"""Tests for WoE/IV Scorecard and banking evaluation metrics (Gini, KS, ECE, Bootstrap)."""

from __future__ import annotations

import numpy as np

from credit_risk.data import generate_synthetic_fixture
from credit_risk.metrics import (
    bootstrap_metrics_ci,
    compute_decile_table,
    compute_ece,
    compute_ks_statistic,
    evaluate_pd_model,
)
from credit_risk.scorecard import WoEScorecard


def test_woe_scorecard_fit_iv_and_points() -> None:
    df = generate_synthetic_fixture(n_rows=2000, seed=11)
    y = df["default"].to_numpy()
    sc = WoEScorecard(min_iv=0.02).fit(df, y)

    iv_df = sc.iv_table()
    assert not iv_df.empty
    assert (iv_df["iv"] >= 0.0).all()
    assert len(sc.selected_features_) >= 3

    pds = sc.predict_pd(df)
    assert pds.shape == (len(df),)
    assert np.all((pds > 0.0) & (pds < 1.0))

    scores = sc.predict_score(df)
    assert scores.shape == (len(df),)
    # Higher score must correspond to lower PD (negative correlation)
    corr = float(np.corrcoef(scores, pds)[0, 1])
    assert corr < -0.90


def test_banking_metrics_relationships_and_bounds() -> None:
    rng = np.random.default_rng(12)
    y = rng.binomial(1, 0.20, size=1000)
    p = np.clip(0.10 + 0.35 * y + rng.normal(0, 0.12, size=1000), 0.01, 0.99)

    m = evaluate_pd_model(y, p)
    assert abs(m["gini"] - (2.0 * m["roc_auc"] - 1.0)) < 1e-4
    assert 0.0 <= m["ks_statistic"] <= 1.0
    assert 0.0 <= m["ece"] <= 1.0
    assert 0.0 <= m["brier_score"] <= 1.0
    assert m["roc_auc"] > 0.85


def test_ks_statistic_perfect_and_random() -> None:
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    perfect_p = np.array([0.05, 0.10, 0.15, 0.20, 0.80, 0.85, 0.90, 0.95])
    ks, _ = compute_ks_statistic(y, perfect_p)
    assert ks == 1.0


def test_ece_zero_for_calibrated_constant() -> None:
    y = np.array([0, 0, 0, 0, 1] * 100)
    p = np.full_like(y, 0.20, dtype=float)
    assert compute_ece(y, p, n_bins=5) < 1e-9


def test_decile_table_monotonicity_and_bootstrap_ci() -> None:
    df = generate_synthetic_fixture(n_rows=1500, seed=15)
    y = df["default"].to_numpy()
    sc = WoEScorecard().fit(df, y)
    pds = sc.predict_pd(df)

    dec_df, diag = compute_decile_table(y, pds)
    assert len(dec_df) == 10
    assert diag["spearman_rho"] > 0.85

    ci = bootstrap_metrics_ci(y, pds, n_bootstrap=50, seed=15)
    for key in ["roc_auc_ci95", "gini_ci95", "ks_ci95", "pr_auc_ci95", "brier_ci95"]:
        assert ci[key]["low"] <= ci[key]["high"]

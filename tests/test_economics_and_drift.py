"""Tests for loan-level EL = PD*LGD*EAD economics and PSI/CSI vintage drift."""

from __future__ import annotations

import numpy as np

from credit_risk.config import EconomicsConfig
from credit_risk.data import generate_synthetic_fixture
from credit_risk.drift import compute_csi_report, compute_psi, drift_status
from credit_risk.economics import (
    assign_risk_grade,
    compute_expected_interest_margin,
    compute_expected_loss,
    compute_loan_expected_profit,
    evaluate_underwriting_economics,
    optimize_underwriting_policy,
)

ECON = EconomicsConfig(
    lgd=0.65,
    ead_factor=0.78,
    funding_cost_rate=0.045,
    servicing_cost_rate=0.010,
    prepayment_haircut=0.80,
)


def test_expected_loss_formula_exact() -> None:
    el = compute_expected_loss(pd_hat=0.20, loan_amnt=10_000.0, econ=ECON)
    expected = 0.20 * 0.65 * (10_000.0 * 0.78)
    assert np.isclose(el, expected)


def test_expected_profit_decreases_with_pd() -> None:
    p_low = compute_loan_expected_profit(0.05, 15_000.0, 14.0, 36, ECON)
    p_high = compute_loan_expected_profit(0.45, 15_000.0, 14.0, 36, ECON)
    assert p_low > 0.0
    assert p_high < 0.0
    assert p_low > p_high


def test_interest_margin_increases_with_rate_and_term() -> None:
    m_low = compute_expected_interest_margin(10_000.0, 8.0, 36, ECON)
    m_high = compute_expected_interest_margin(10_000.0, 18.0, 36, ECON)
    m_60 = compute_expected_interest_margin(10_000.0, 18.0, 60, ECON)
    assert m_high > m_low > 0.0
    assert m_60 > m_high


def test_risk_grade_mapping() -> None:
    assert assign_risk_grade(0.03) == "A"
    assert assign_risk_grade(0.08) == "B"
    assert assign_risk_grade(0.14) == "C"
    assert assign_risk_grade(0.20) == "D"
    assert assign_risk_grade(0.28) == "E"
    assert assign_risk_grade(0.38) == "F"
    assert assign_risk_grade(0.55) == "G"


def test_underwriting_policy_and_frontier() -> None:
    df = generate_synthetic_fixture(n_rows=1200, seed=21)
    y = df["default"].to_numpy()
    # Oracle-ish noisy PD
    rng = np.random.default_rng(21)
    pds = np.clip(0.08 + 0.35 * y + rng.normal(0, 0.08, size=len(y)), 0.01, 0.95)

    policy = optimize_underwriting_policy(y, pds, df, ECON)
    report = evaluate_underwriting_economics(
        y_test=y,
        pd_test=pds,
        test_df=df,
        econ=ECON,
        profit_hurdle_usd=policy["optimal_expected_profit_hurdle_usd"],
        pd_threshold=policy["optimal_pd_threshold"],
    )
    assert len(report["efficient_frontier"]) == 19
    assert report["expected_profit_policy"]["realized_profit_usd"] >= report["approve_all"]["realized_profit_usd"]


def test_psi_identical_and_shifted_distributions() -> None:
    rng = np.random.default_rng(31)
    base = rng.normal(0.2, 0.05, size=5000)
    same = rng.normal(0.2, 0.05, size=5000)
    shifted = rng.normal(0.45, 0.08, size=5000)

    psi_same = compute_psi(base, same)
    psi_shift = compute_psi(base, shifted)

    assert psi_same < 0.05
    assert drift_status(psi_same) == "GREEN"
    assert psi_shift > 0.25
    assert drift_status(psi_shift) == "RED"


def test_csi_report_structure() -> None:
    df_ref = generate_synthetic_fixture(n_rows=800, seed=41)
    df_tgt = generate_synthetic_fixture(n_rows=800, seed=42)
    csi = compute_csi_report(df_ref, df_tgt)
    assert "fico_mid" in csi
    assert "dti" in csi
    assert csi["fico_mid"]["status"] in {"GREEN", "AMBER", "RED"}

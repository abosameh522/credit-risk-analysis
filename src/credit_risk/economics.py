"""Loan-level credit underwriting economics: EL = PD * LGD * EAD and profit frontier."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from credit_risk.config import EconomicsConfig


def compute_expected_interest_margin(
    loan_amnt: np.ndarray | float,
    int_rate: np.ndarray | float,
    term_months: np.ndarray | float,
    econ: EconomicsConfig,
) -> np.ndarray:
    """Compute net interest margin (USD) on a fully-paid amortized loan.

    Uses exact fixed-rate amortization for gross interest, applies a prepayment haircut
    (borrowers frequently refinance/prepay early), and subtracts funding + servicing costs
    over average outstanding principal (~55% of original principal).
    """
    principal = np.asarray(loan_amnt, dtype=float)
    rate_annual = np.asarray(int_rate, dtype=float) / 100.0
    n_months = np.asarray(term_months, dtype=float)
    r_month = rate_annual / 12.0

    # Exact amortized monthly payment
    factor = np.power(1.0 + r_month, n_months)
    monthly_pmt = principal * (r_month * factor) / np.maximum(factor - 1.0, 1e-9)
    gross_interest = np.maximum(monthly_pmt * n_months - principal, 0.0)

    # Funding + servicing cost over average outstanding balance (~0.55 * principal)
    years = n_months / 12.0
    carry_cost = (
        0.55 * principal * (econ.funding_cost_rate + econ.servicing_cost_rate) * years
    )
    net_margin = gross_interest * econ.prepayment_haircut - carry_cost
    return np.maximum(net_margin, 0.0)


def compute_expected_loss(
    pd_hat: np.ndarray | float,
    loan_amnt: np.ndarray | float,
    econ: EconomicsConfig,
) -> np.ndarray:
    """Compute loan-level Expected Loss: EL = PD * LGD * EAD."""
    p = np.clip(np.asarray(pd_hat, dtype=float), 0.0, 1.0)
    ead = np.asarray(loan_amnt, dtype=float) * econ.ead_factor
    return p * econ.lgd * ead


def compute_loan_expected_profit(
    pd_hat: np.ndarray | float,
    loan_amnt: np.ndarray | float,
    int_rate: np.ndarray | float,
    term_months: np.ndarray | float,
    econ: EconomicsConfig,
) -> np.ndarray:
    """Compute loan-level Expected Profit: (1 - PD) * InterestMargin - PD * LGD * EAD."""
    p = np.clip(np.asarray(pd_hat, dtype=float), 0.0, 1.0)
    margin = compute_expected_interest_margin(loan_amnt, int_rate, term_months, econ)
    el = compute_expected_loss(p, loan_amnt, econ)
    return (1.0 - p) * margin - el


def compute_realized_profit(
    y_true: np.ndarray,
    approved_mask: np.ndarray,
    loan_amnt: np.ndarray,
    int_rate: np.ndarray,
    term_months: np.ndarray,
    econ: EconomicsConfig,
) -> float:
    """Compute realized portfolio profit (USD) on resolved outcomes for approved loans."""
    y = np.asarray(y_true, dtype=int)
    mask = np.asarray(approved_mask, dtype=bool)
    if not np.any(mask):
        return 0.0

    margin = compute_expected_interest_margin(loan_amnt[mask], int_rate[mask], term_months[mask], econ)
    lgd_ead = np.asarray(loan_amnt[mask], dtype=float) * econ.ead_factor * econ.lgd
    realized = np.where(y[mask] == 0, margin, -lgd_ead)
    return float(realized.sum())


def optimize_underwriting_policy(
    y_val: np.ndarray,
    pd_val: np.ndarray,
    val_df: pd.DataFrame,
    econ: EconomicsConfig,
) -> dict[str, Any]:
    """Find optimal PD cutoff and expected-profit hurdle on Validation vintage."""
    loan_amnt = val_df["loan_amnt"].to_numpy(dtype=float)
    int_rate = val_df["int_rate"].to_numpy(dtype=float)
    term_months = val_df["term_months"].to_numpy(dtype=float)

    exp_profit = compute_loan_expected_profit(pd_val, loan_amnt, int_rate, term_months, econ)

    # Sweep expected-profit hurdle (in USD per loan) to find profit-maximizing cutoff
    hurdles = np.linspace(-500.0, 1500.0, 81)
    best_hurdle = 0.0
    best_profit = -np.inf
    best_approval = 0.0

    for h in hurdles:
        mask = exp_profit >= h
        if mask.mean() < 0.05:
            continue
        prof = compute_realized_profit(y_val, mask, loan_amnt, int_rate, term_months, econ)
        if prof > best_profit:
            best_profit = prof
            best_hurdle = float(h)
            best_approval = float(mask.mean())

    # Also find best pure PD threshold for interpretability & API risk-grade comparison
    pd_grid = np.linspace(0.05, 0.50, 91)
    best_pd_thresh = 0.25
    best_pd_profit = -np.inf
    for t in pd_grid:
        mask = pd_val <= t
        if mask.mean() < 0.05:
            continue
        prof = compute_realized_profit(y_val, mask, loan_amnt, int_rate, term_months, econ)
        if prof > best_pd_profit:
            best_pd_profit = prof
            best_pd_thresh = float(t)

    return {
        "optimal_expected_profit_hurdle_usd": round(best_hurdle, 2),
        "val_profit_at_hurdle_usd": round(best_profit, 2),
        "val_approval_rate_at_hurdle": round(best_approval, 4),
        "optimal_pd_threshold": round(best_pd_thresh, 4),
        "val_profit_at_pd_threshold_usd": round(best_pd_profit, 2),
    }


def evaluate_underwriting_economics(
    y_test: np.ndarray,
    pd_test: np.ndarray,
    test_df: pd.DataFrame,
    econ: EconomicsConfig,
    profit_hurdle_usd: float,
    pd_threshold: float,
) -> dict[str, Any]:
    """Evaluate realized underwriting economics on Sealed Test vintage vs baselines."""
    loan_amnt = test_df["loan_amnt"].to_numpy(dtype=float)
    int_rate = test_df["int_rate"].to_numpy(dtype=float)
    term_months = test_df["term_months"].to_numpy(dtype=float)
    y = np.asarray(y_test, dtype=int)

    exp_profit = compute_loan_expected_profit(pd_test, loan_amnt, int_rate, term_months, econ)

    # 1. Approve-All baseline
    all_mask = np.ones(len(y), dtype=bool)
    all_profit = compute_realized_profit(y, all_mask, loan_amnt, int_rate, term_months, econ)

    # 2. Grade A-C heuristic baseline
    grade_ac_mask = test_df["grade"].isin(["A", "B", "C"]).to_numpy()
    grade_ac_profit = compute_realized_profit(y, grade_ac_mask, loan_amnt, int_rate, term_months, econ)

    # 3. Loan-level Expected Profit policy (EL = PD * LGD * EAD)
    ep_mask = exp_profit >= profit_hurdle_usd
    ep_profit = compute_realized_profit(y, ep_mask, loan_amnt, int_rate, term_months, econ)

    # 4. Pure PD threshold policy
    pd_mask = pd_test <= pd_threshold
    pd_profit = compute_realized_profit(y, pd_mask, loan_amnt, int_rate, term_months, econ)

    # Frontier across approval rates 10% -> 100% ranked by expected profit per dollar of EAD
    rank_score = exp_profit / np.maximum(loan_amnt * econ.ead_factor, 1.0)
    order = np.argsort(-rank_score)
    frontier: list[dict[str, float]] = []
    for pct in np.linspace(0.10, 1.00, 19):
        k = max(1, int(round(pct * len(y))))
        mask = np.zeros(len(y), dtype=bool)
        mask[order[:k]] = True
        prof = compute_realized_profit(y, mask, loan_amnt, int_rate, term_months, econ)
        frontier.append(
            {
                "approval_rate": round(float(k / len(y)), 4),
                "realized_profit_usd": round(prof, 2),
                "profit_per_approved_loan_usd": round(prof / k, 2),
                "approved_default_rate": round(float(y[mask].mean()), 5),
                "mean_approved_pd": round(float(pd_test[mask].mean()), 5),
            }
        )

    return {
        "n_test_loans": int(len(y)),
        "approve_all": {
            "approval_rate": 1.0,
            "realized_profit_usd": round(all_profit, 2),
            "default_rate": round(float(y.mean()), 5),
        },
        "grade_ac_heuristic": {
            "approval_rate": round(float(grade_ac_mask.mean()), 4),
            "realized_profit_usd": round(grade_ac_profit, 2),
            "default_rate": round(float(y[grade_ac_mask].mean()) if grade_ac_mask.any() else 0.0, 5),
        },
        "expected_profit_policy": {
            "hurdle_usd": round(profit_hurdle_usd, 2),
            "approval_rate": round(float(ep_mask.mean()), 4),
            "realized_profit_usd": round(ep_profit, 2),
            "profit_lift_vs_approve_all_usd": round(ep_profit - all_profit, 2),
            "profit_lift_vs_grade_ac_usd": round(ep_profit - grade_ac_profit, 2),
            "default_rate": round(float(y[ep_mask].mean()) if ep_mask.any() else 0.0, 5),
        },
        "pd_threshold_policy": {
            "pd_threshold": round(pd_threshold, 4),
            "approval_rate": round(float(pd_mask.mean()), 4),
            "realized_profit_usd": round(pd_profit, 2),
            "profit_lift_vs_approve_all_usd": round(pd_profit - all_profit, 2),
            "default_rate": round(float(y[pd_mask].mean()) if pd_mask.any() else 0.0, 5),
        },
        "efficient_frontier": frontier,
    }


def assign_risk_grade(pd_hat: float) -> str:
    """Map calibrated PD to internal banking risk grade A-G."""
    if pd_hat < 0.06:
        return "A"
    if pd_hat < 0.11:
        return "B"
    if pd_hat < 0.17:
        return "C"
    if pd_hat < 0.24:
        return "D"
    if pd_hat < 0.33:
        return "E"
    if pd_hat < 0.43:
        return "F"
    return "G"

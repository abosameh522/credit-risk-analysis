"""Reproducible LendingClub-style consumer credit dataset generator (50k+ rows)."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("credit_risk.data")

PURPOSES = ("debt_consolidation", "credit_card", "home_improvement", "small_business", "major_purchase", "medical")
HOME_OWNERSHIP = ("MORTGAGE", "RENT", "OWN")
VERIFICATION = ("Verified", "Source Verified", "Not Verified")
GRADES = ("A", "B", "C", "D", "E", "F")


def generate_credit_dataset(n_rows: int = 50_000, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic, messy LendingClub-style origination dataset across vintages 2020-2024."""
    rng = np.random.default_rng(seed)

    issue_year = rng.choice([2020, 2021, 2022, 2023, 2024], size=n_rows, p=[0.18, 0.20, 0.22, 0.20, 0.20])
    issue_month = rng.integers(1, 13, size=n_rows)

    fico_score = np.clip(rng.normal(695, 42, size=n_rows), 560, 845).round(0)
    annual_inc = np.clip(rng.lognormal(mean=11.15, sigma=0.52, size=n_rows), 18_000, 450_000).round(2)
    dti = np.clip(rng.normal(18.5, 8.2, size=n_rows) + (700 - fico_score) * 0.04, 0.5, 48.0).round(2)
    loan_amnt = np.clip(rng.lognormal(mean=9.45, sigma=0.58, size=n_rows), 1_500, 45_000).round(-2)
    term_months = rng.choice([36, 60], size=n_rows, p=[0.72, 0.28])

    # Credit bureau history
    delinq_2yrs = rng.poisson(lam=np.clip(0.18 + (680 - fico_score) * 0.003, 0.04, 1.2), size=n_rows)
    inq_last_6mths = rng.poisson(lam=0.75, size=n_rows)
    open_acc = np.clip(rng.poisson(lam=11, size=n_rows), 2, 40)
    revol_util = np.clip(rng.normal(52.0, 22.0, size=n_rows) + (700 - fico_score) * 0.15, 0.0, 115.0).round(1)
    emp_length_years = np.clip(rng.integers(0, 16, size=n_rows), 0, 15).astype(float)

    # Risk-priced interest rate & loan grade
    raw_rate = (
        6.5
        + (740 - fico_score) * 0.065
        + (term_months == 60) * 2.4
        + dti * 0.07
        + delinq_2yrs * 0.85
        + rng.normal(0.0, 1.4, size=n_rows)
    )
    int_rate = np.clip(raw_rate, 5.25, 29.99).round(2)
    grade_bins = np.digitize(int_rate, bins=[8.5, 11.5, 14.5, 18.0, 22.0])
    grade = np.array(GRADES)[grade_bins]

    purpose = rng.choice(PURPOSES, size=n_rows, p=[0.48, 0.22, 0.10, 0.06, 0.08, 0.06])
    home_ownership = rng.choice(HOME_OWNERSHIP, size=n_rows, p=[0.48, 0.41, 0.11])
    verification_status = rng.choice(VERIFICATION, size=n_rows, p=[0.32, 0.36, 0.32])

    # Monthly installment formula
    monthly_r = (int_rate / 100.0) / 12.0
    installment = (loan_amnt * monthly_r / (1.0 - (1.0 + monthly_r) ** (-term_months))).round(2)

    # True latent default probability with macro vintage drift (2023-2024 slightly tighter macro)
    macro_shift = np.where(issue_year >= 2023, 0.18, 0.0)
    loan_to_inc = loan_amnt / np.maximum(annual_inc, 1.0)
    logit = (
        -3.15
        + macro_shift
        + (685 - fico_score) * 0.016
        + (int_rate - 12.0) * 0.085
        + (dti - 18.0) * 0.038
        + loan_to_inc * 1.9
        + (term_months == 60) * 0.35
        + delinq_2yrs * 0.22
        + inq_last_6mths * 0.12
        + (revol_util - 50.0) * 0.009
        + (purpose == "small_business") * 0.42
        + (home_ownership == "RENT") * 0.16
        + rng.normal(0.0, 0.45, size=n_rows)
    )
    default_prob = 1.0 / (1.0 + np.exp(-logit))
    default = (rng.random(n_rows) < default_prob).astype(int)

    # Inject realistic origination missingness (emp_length ~4%, revol_util ~1.5%)
    emp_length_years[rng.random(n_rows) < 0.04] = np.nan
    revol_util[rng.random(n_rows) < 0.015] = np.nan

    df = pd.DataFrame(
        {
            "loan_id": [f"LN-{idx:07d}" for idx in range(1, n_rows + 1)],
            "issue_year": issue_year,
            "issue_month": issue_month,
            "loan_amnt": loan_amnt,
            "term_months": term_months,
            "int_rate": int_rate,
            "installment": installment,
            "grade": grade,
            "emp_length_years": emp_length_years,
            "home_ownership": home_ownership,
            "annual_inc": annual_inc,
            "verification_status": verification_status,
            "purpose": purpose,
            "dti": dti,
            "fico_score": fico_score,
            "delinq_2yrs": delinq_2yrs,
            "inq_last_6mths": inq_last_6mths,
            "open_acc": open_acc,
            "revol_util": revol_util,
            "default": default,
        }
    )
    return df


def save_raw_dataset(output_path: Path, n_rows: int = 50_000, seed: int = 42) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_credit_dataset(n_rows=n_rows, seed=seed)
    df.to_parquet(output_path, index=False)
    logger.info(
        "Generated credit origination dataset at %s (%d rows, default_rate=%.4f)",
        output_path,
        len(df),
        df["default"].mean(),
    )
    return output_path

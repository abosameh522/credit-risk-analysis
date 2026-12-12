"""Data quality and target-leakage validation gates for credit origination data."""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger("credit_risk.validate")

REQUIRED_COLUMNS: tuple[str, ...] = (
    "loan_id",
    "issue_year",
    "issue_month",
    "loan_amnt",
    "term_months",
    "int_rate",
    "installment",
    "grade",
    "emp_length_years",
    "home_ownership",
    "annual_inc",
    "verification_status",
    "purpose",
    "dti",
    "fico_score",
    "delinq_2yrs",
    "inq_last_6mths",
    "open_acc",
    "revol_util",
    "default",
)

# Post-origination fields that must NEVER enter underwriting features
FORBIDDEN_LEAKAGE_COLUMNS: frozenset[str] = frozenset(
    {
        "total_pymnt",
        "recoveries",
        "collection_recovery_fee",
        "last_pymnt_amnt",
        "out_prncp",
        "loan_status_post",
    }
)


class ValidationError(ValueError):
    """Raised when schema, bounds, or leakage contracts fail."""


def validate_origination_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate schema, reject post-origination leakage columns, and enforce domain bounds."""
    leakage_found = sorted(FORBIDDEN_LEAKAGE_COLUMNS.intersection(df.columns))
    if leakage_found:
        raise ValidationError(f"Post-origination leakage columns detected: {leakage_found}")

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValidationError(f"Missing required columns: {missing}")

    if df.empty:
        raise ValidationError("Dataset is empty.")

    if df["loan_id"].duplicated().any():
        raise ValidationError("Duplicate loan_id values detected.")

    if not set(df["default"].dropna().unique()).issubset({0, 1}):
        raise ValidationError("Target column 'default' must be binary {0, 1}.")

    if (df["loan_amnt"] <= 0).any() or (df["annual_inc"] <= 0).any():
        raise ValidationError("loan_amnt and annual_inc must be strictly positive.")

    if not df["fico_score"].between(300, 850).all():
        raise ValidationError("fico_score contains out-of-range values outside [300, 850].")

    logger.info("Validation passed for %d credit origination records.", len(df))
    return df

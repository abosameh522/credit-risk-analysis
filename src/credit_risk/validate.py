"""Origination-only data quality gates and anti-leakage validation."""

from __future__ import annotations

import pandas as pd

# Post-origination columns that MUST NEVER enter feature matrices or training data.
# Including any of these creates severe target leakage (knowing payment/recovery outcomes).
FORBIDDEN_LEAKAGE_COLUMNS: frozenset[str] = frozenset(
    {
        "out_prncp",
        "out_prncp_inv",
        "total_pymnt",
        "total_pymnt_inv",
        "total_rec_prncp",
        "total_rec_int",
        "total_rec_late_fee",
        "recoveries",
        "collection_recovery_fee",
        "last_pymnt_d",
        "last_pymnt_amnt",
        "next_pymnt_d",
        "last_credit_pull_d",
        "last_fico_range_high",
        "last_fico_range_low",
        "pymnt_plan",
        "hardship_flag",
        "hardship_type",
        "hardship_reason",
        "hardship_status",
        "deferral_term",
        "hardship_amount",
        "hardship_start_date",
        "hardship_end_date",
        "payment_plan_start_date",
        "hardship_length",
        "hardship_dpd",
        "hardship_loan_status",
        "orig_projected_additional_accrued_interest",
        "hardship_payoff_balance_amount",
        "hardship_last_payment_amount",
        "debt_settlement_flag",
        "debt_settlement_flag_date",
        "settlement_status",
        "settlement_date",
        "settlement_amount",
        "settlement_percentage",
        "settlement_term",
        "funded_amnt",
        "funded_amnt_inv",
    }
)

REQUIRED_ORIGINATION_COLUMNS: frozenset[str] = frozenset(
    {
        "issue_year",
        "default",
        "loan_amnt",
        "term_months",
        "int_rate",
        "installment",
        "grade",
        "sub_grade",
        "emp_length_years",
        "home_ownership",
        "annual_inc",
        "verification_status",
        "purpose",
        "dti",
        "fico_mid",
        "delinq_2yrs",
        "inq_last_6mths",
        "open_acc",
        "pub_rec",
        "revol_bal",
        "revol_util",
        "total_acc",
        "credit_history_months",
    }
)


def assert_no_leakage_columns(columns: list[str] | pd.Index) -> None:
    """Raise ValueError if any post-origination leakage column is present."""
    present = sorted(FORBIDDEN_LEAKAGE_COLUMNS.intersection(set(columns)))
    if present:
        raise ValueError(
            f"Origination leakage guard triggered! Forbidden post-origination columns detected: {present}"
        )


def validate_loan_dataset(df: pd.DataFrame) -> None:
    """Run strict origination-only schema, target, and range checks."""
    if df.empty:
        raise ValueError("Loan dataset is empty.")

    assert_no_leakage_columns(df.columns)

    missing = sorted(REQUIRED_ORIGINATION_COLUMNS - set(df.columns))
    if missing:
        raise ValueError(f"Missing required origination columns: {missing}")

    if not set(df["default"].dropna().unique()).issubset({0, 1}):
        raise ValueError("Target column 'default' must be binary {0, 1}.")

    if df["default"].isna().any():
        raise ValueError("Target column 'default' contains nulls.")

    if (df["loan_amnt"] <= 0).any():
        raise ValueError("loan_amnt must be strictly positive.")

    if (df["int_rate"] <= 0).any() or (df["int_rate"] > 45.0).any():
        raise ValueError("int_rate must be within (0, 45].")

    if not set(df["term_months"].dropna().unique()).issubset({36, 60}):
        raise ValueError("term_months must be 36 or 60.")


def validate_temporal_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    """Verify strict out-of-time separation: max(train) < min(val) <= max(val) < min(test)."""
    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("Temporal splits must all be non-empty.")

    train_max = int(train_df["issue_year"].max())
    val_min = int(val_df["issue_year"].min())
    val_max = int(val_df["issue_year"].max())
    test_min = int(test_df["issue_year"].min())

    if not (train_max < val_min and val_max < test_min):
        raise ValueError(
            f"Temporal split violation: train_max={train_max}, "
            f"val=[{val_min}, {val_max}], test_min={test_min}"
        )

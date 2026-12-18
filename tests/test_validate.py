"""Tests for origination-only leakage guard, schema validation, and temporal splits."""

from __future__ import annotations

import pandas as pd
import pytest

from credit_risk.config import SplitConfig
from credit_risk.data import clean_lendingclub_chunk, generate_synthetic_fixture, temporal_split
from credit_risk.validate import (
    FORBIDDEN_LEAKAGE_COLUMNS,
    assert_no_leakage_columns,
    validate_loan_dataset,
    validate_temporal_splits,
)


@pytest.mark.parametrize(
    "leak_col",
    ["total_pymnt", "recoveries", "last_pymnt_amnt", "out_prncp", "last_fico_range_high"],
)
def test_leakage_guard_rejects_post_origination_columns(leak_col: str) -> None:
    df = generate_synthetic_fixture(n_rows=300, seed=1)
    df[leak_col] = 123.45
    assert leak_col in FORBIDDEN_LEAKAGE_COLUMNS
    with pytest.raises(ValueError, match="Origination leakage guard triggered"):
        validate_loan_dataset(df)


def test_assert_no_leakage_passes_on_clean_columns() -> None:
    df = generate_synthetic_fixture(n_rows=200, seed=2)
    assert_no_leakage_columns(df.columns)
    validate_loan_dataset(df)


def test_validate_rejects_non_binary_target() -> None:
    df = generate_synthetic_fixture(n_rows=200, seed=3)
    df.loc[0, "default"] = 2
    with pytest.raises(ValueError, match="binary"):
        validate_loan_dataset(df)


def test_validate_rejects_invalid_loan_amount_and_term() -> None:
    df = generate_synthetic_fixture(n_rows=200, seed=4)
    df.loc[0, "loan_amnt"] = -500.0
    with pytest.raises(ValueError, match="loan_amnt"):
        validate_loan_dataset(df)

    df2 = generate_synthetic_fixture(n_rows=200, seed=5)
    df2.loc[0, "term_months"] = 48
    with pytest.raises(ValueError, match="term_months"):
        validate_loan_dataset(df2)


def test_temporal_split_strict_out_of_time() -> None:
    df = generate_synthetic_fixture(n_rows=1000, seed=6)
    split_cfg = SplitConfig(train_start_year=2013, train_end_year=2016, val_year=2017, test_year=2018)
    train_df, val_df, test_df = temporal_split(df, split_cfg)

    assert int(train_df["issue_year"].max()) <= 2016
    assert set(val_df["issue_year"].unique()) == {2017}
    assert set(test_df["issue_year"].unique()) == {2018}


def test_temporal_split_rejects_overlapping_vintages() -> None:
    df = generate_synthetic_fixture(n_rows=600, seed=7)
    bad_train = df[df["issue_year"] <= 2017]
    val_df = df[df["issue_year"] == 2017]
    test_df = df[df["issue_year"] == 2018]
    with pytest.raises(ValueError, match="Temporal split violation"):
        validate_temporal_splits(bad_train, val_df, test_df)


def test_clean_lendingclub_chunk_filters_unresolved_and_parses_fields() -> None:
    raw = pd.DataFrame(
        {
            "id": ["1", "2", "3"],
            "issue_d": ["Jan-2016", "Mar-2017", "Jun-2018"],
            "loan_status": ["Fully Paid", "Charged Off", "Current"],
            "loan_amnt": [10000.0, 20000.0, 15000.0],
            "term": [" 36 months", " 60 months", " 36 months"],
            "int_rate": [11.5, 19.99, 13.0],
            "installment": [329.76, 529.80, 505.41],
            "grade": ["B", "D", "C"],
            "sub_grade": ["B3", "D4", "C1"],
            "emp_length": ["10+ years", "< 1 year", "5 years"],
            "home_ownership": ["MORTGAGE", "RENT", "ANY"],
            "annual_inc": [75000.0, 48000.0, 60000.0],
            "verification_status": ["Verified", "Not Verified", "Source Verified"],
            "purpose": ["debt_consolidation", "credit_card", "other"],
            "addr_state": ["CA", "TX", "NY"],
            "application_type": ["Individual", "Individual", "Individual"],
            "dti": [14.2, 27.5, 19.0],
            "delinq_2yrs": [0.0, 1.0, 0.0],
            "earliest_cr_line": ["Jan-2006", "Mar-2010", "Jun-2008"],
            "fico_range_low": [710.0, 660.0, 690.0],
            "fico_range_high": [714.0, 664.0, 694.0],
            "inq_last_6mths": [0.0, 2.0, 1.0],
            "open_acc": [8.0, 12.0, 9.0],
            "pub_rec": [0.0, 1.0, 0.0],
            "revol_bal": [8000.0, 14000.0, 9000.0],
            "revol_util": [35.0, 78.0, 45.0],
            "total_acc": [18.0, 22.0, 15.0],
            "mort_acc": [2.0, 0.0, 1.0],
            "pub_rec_bankruptcies": [0.0, 1.0, 0.0],
            "acc_open_past_24mths": [2.0, 6.0, 3.0],
            "bc_util": [40.0, 82.0, 50.0],
            "percent_bc_gt_75": [0.0, 66.7, 25.0],
            "tot_cur_bal": [180000.0, 25000.0, 90000.0],
            "total_rev_hi_lim": [25000.0, 18000.0, 20000.0],
            "num_actv_rev_tl": [4.0, 7.0, 5.0],
            "mo_sin_old_rev_tl_op": [120.0, 84.0, 110.0],
            "mths_since_recent_inq": [8.0, 1.0, 4.0],
        }
    )
    cleaned = clean_lendingclub_chunk(raw, min_year=2013, max_year=2018)
    assert len(cleaned) == 2  # 'Current' row dropped
    assert list(cleaned["default"]) == [0, 1]
    assert list(cleaned["term_months"]) == [36, 60]
    assert list(cleaned["fico_mid"]) == [712.0, 662.0]
    assert list(cleaned["emp_length_years"]) == [10.0, 0.0]
    validate_loan_dataset(cleaned)

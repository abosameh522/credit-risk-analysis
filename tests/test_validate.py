"""Tests for credit origination validation gates and leakage rejection."""

from __future__ import annotations

import pytest

from credit_risk.data import generate_credit_dataset
from credit_risk.validate import ValidationError, validate_origination_data


def test_valid_dataset_passes() -> None:
    df = generate_credit_dataset(n_rows=200, seed=1)
    validated = validate_origination_data(df)
    assert len(validated) == 200


def test_leakage_column_rejected() -> None:
    df = generate_credit_dataset(n_rows=50, seed=2)
    df["recoveries"] = 0.0
    with pytest.raises(ValidationError, match="leakage"):
        validate_origination_data(df)


def test_duplicate_loan_id_rejected() -> None:
    df = generate_credit_dataset(n_rows=50, seed=3)
    df.loc[1, "loan_id"] = df.loc[0, "loan_id"]
    with pytest.raises(ValidationError, match="Duplicate loan_id"):
        validate_origination_data(df)


def test_invalid_fico_rejected() -> None:
    df = generate_credit_dataset(n_rows=50, seed=4)
    df.loc[0, "fico_score"] = 999
    with pytest.raises(ValidationError, match="fico_score"):
        validate_origination_data(df)

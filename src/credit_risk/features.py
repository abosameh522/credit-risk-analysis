"""Domain feature engineering and leakage-safe scikit-learn preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES: list[str] = [
    "loan_amnt",
    "term_months",
    "int_rate",
    "installment",
    "emp_length_years",
    "annual_inc",
    "dti",
    "fico_score",
    "delinq_2yrs",
    "inq_last_6mths",
    "open_acc",
    "revol_util",
    "loan_to_income",
    "payment_to_income",
    "log_annual_inc",
    "has_delinquency",
]

CATEGORICAL_FEATURES: list[str] = [
    "grade",
    "home_ownership",
    "verification_status",
    "purpose",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create deterministic, origination-time ratio and risk features."""
    out = df.copy()
    out["loan_to_income"] = (out["loan_amnt"] / np.maximum(out["annual_inc"], 1.0)).round(5)
    out["payment_to_income"] = ((out["installment"] * 12.0) / np.maximum(out["annual_inc"], 1.0)).round(5)
    out["log_annual_inc"] = np.log1p(out["annual_inc"])
    out["has_delinquency"] = (out["delinq_2yrs"] > 0).astype(int)
    return out


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Construct leakage-safe ColumnTransformer fitted strictly inside training splits."""
    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

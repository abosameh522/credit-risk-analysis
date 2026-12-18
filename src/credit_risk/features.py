"""Origination-only feature engineering and monotonic constraint specification."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from credit_risk.data import parse_sub_grade_to_num
from credit_risk.validate import assert_no_leakage_columns

# Monotonic constraints for bank-grade regulatory soundness:
# +1 => higher value NEVER decreases predicted default probability (PD)
# -1 => higher value NEVER increases predicted default probability (PD)
#  0 => unconstrained
MONOTONIC_CONSTRAINT_MAP: dict[str, int] = {
    "fico_mid": -1,
    "int_rate": 1,
    "dti": 1,
    "sub_grade_num": 1,
    "term_months": 1,
    "loan_to_income": 1,
    "installment_to_income": 1,
    "inq_last_6mths": 1,
    "delinq_2yrs": 1,
    "acc_open_past_24mths": 1,
    "log_annual_inc": -1,
    "credit_history_months": -1,
    "mort_acc": -1,
    "pub_rec_bankruptcies": 1,
    "percent_bc_gt_75": 1,
}

NUMERIC_FEATURES: list[str] = [
    "loan_amnt",
    "term_months",
    "int_rate",
    "installment",
    "sub_grade_num",
    "fico_mid",
    "dti",
    "log_annual_inc",
    "emp_length_years",
    "credit_history_months",
    "loan_to_income",
    "installment_to_income",
    "revol_bal_to_inc",
    "log_revol_bal",
    "revol_util",
    "bc_util",
    "percent_bc_gt_75",
    "delinq_2yrs",
    "inq_last_6mths",
    "open_acc",
    "total_acc",
    "open_acc_ratio",
    "pub_rec",
    "pub_rec_bankruptcies",
    "mort_acc",
    "acc_open_past_24mths",
    "tot_cur_bal",
    "total_rev_hi_lim",
    "num_actv_rev_tl",
    "mo_sin_old_rev_tl_op",
    "mths_since_recent_inq",
]

CATEGORICAL_FEATURES: list[str] = [
    "home_ownership",
    "verification_status",
    "purpose",
    "application_type",
]


def engineer_origination_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create origination-only credit risk features without touching target or future data."""
    assert_no_leakage_columns(df.columns)
    out = df.copy()

    inc = np.maximum(pd.to_numeric(out["annual_inc"], errors="coerce").fillna(50_000.0), 1_000.0)
    loan = pd.to_numeric(out["loan_amnt"], errors="coerce").fillna(10_000.0)
    inst = pd.to_numeric(out["installment"], errors="coerce").fillna(loan / 36.0)
    revol = np.maximum(pd.to_numeric(out["revol_bal"], errors="coerce").fillna(0.0), 0.0)
    tot_acc = np.maximum(pd.to_numeric(out["total_acc"], errors="coerce").fillna(1.0), 1.0)
    op_acc = pd.to_numeric(out["open_acc"], errors="coerce").fillna(0.0)

    out["sub_grade_num"] = out["sub_grade"].map(parse_sub_grade_to_num).astype("float32")
    out["log_annual_inc"] = np.log1p(inc).astype("float32")
    out["log_revol_bal"] = np.log1p(revol).astype("float32")
    out["loan_to_income"] = (loan / inc).clip(0.0, 5.0).astype("float32")
    out["installment_to_income"] = ((inst * 12.0) / inc).clip(0.0, 2.0).astype("float32")
    out["revol_bal_to_inc"] = (revol / inc).clip(0.0, 5.0).astype("float32")
    out["open_acc_ratio"] = (op_acc / tot_acc).clip(0.0, 1.0).astype("float32")

    return out


@dataclass
class OriginationFeatureTransformer:
    """Leak-free origination feature preprocessor with aligned monotonic constraint vector.

    Fits median imputers and regularized target-encoding / one-hot mappings ONLY on the
    training vintage, then transforms any validation, test, or live API payload consistently.
    """

    medians_: dict[str, float] = field(default_factory=dict)
    ohe_categories_: dict[str, list[str]] = field(default_factory=dict)
    feature_names_: list[str] = field(default_factory=list)
    monotonic_constraints_: list[int] = field(default_factory=list)

    def fit(self, df: pd.DataFrame) -> OriginationFeatureTransformer:
        eng = engineer_origination_features(df)

        self.medians_ = {}
        for col in NUMERIC_FEATURES:
            if col in eng.columns:
                med = float(pd.to_numeric(eng[col], errors="coerce").median())
                self.medians_[col] = 0.0 if np.isnan(med) else med
            else:
                self.medians_[col] = 0.0

        self.ohe_categories_ = {}
        ohe_names: list[str] = []
        for col in CATEGORICAL_FEATURES:
            if col in eng.columns:
                cats = sorted(eng[col].astype(str).fillna("UNKNOWN").unique().tolist())
            else:
                cats = ["UNKNOWN"]
            self.ohe_categories_[col] = cats
            for cat in cats:
                ohe_names.append(f"{col}__{cat}")

        self.feature_names_ = list(NUMERIC_FEATURES) + ohe_names
        self.monotonic_constraints_ = [
            MONOTONIC_CONSTRAINT_MAP.get(name, 0) for name in self.feature_names_
        ]
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.feature_names_:
            raise RuntimeError("OriginationFeatureTransformer must be fit before transform.")

        eng = engineer_origination_features(df)
        cols_data: dict[str, np.ndarray] = {}

        for col in NUMERIC_FEATURES:
            med = self.medians_[col]
            if col in eng.columns:
                vals = pd.to_numeric(eng[col], errors="coerce").fillna(med).to_numpy(dtype=np.float32)
            else:
                vals = np.full(len(eng), med, dtype=np.float32)
            cols_data[col] = vals

        for col in CATEGORICAL_FEATURES:
            series = (
                eng[col].astype(str).fillna("UNKNOWN")
                if col in eng.columns
                else pd.Series(["UNKNOWN"] * len(eng), index=eng.index)
            )
            arr = series.to_numpy()
            for cat in self.ohe_categories_[col]:
                cols_data[f"{col}__{cat}"] = (arr == cat).astype(np.float32)

        return pd.DataFrame(cols_data, index=eng.index)[self.feature_names_]

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

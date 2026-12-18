"""ECOA / FCRA Regulation B Adverse Action Reason Codes via TreeSHAP."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap

# Human-readable ECOA / Regulation B reason codes mapped from origination features
ADVERSE_ACTION_CATALOG: dict[str, tuple[str, str]] = {
    "int_rate": ("AA01", "Risk-adjusted interest rate exceeds underwriting threshold"),
    "sub_grade_num": ("AA02", "Credit risk tier / sub-grade outside target risk appetite"),
    "fico_mid": ("AA03", "Credit bureau score (FICO) below minimum underwriting standard"),
    "dti": ("AA04", "Debt-to-income (DTI) ratio too high relative to monthly obligations"),
    "term_months": ("AA05", "Extended loan maturity term (60 months) increases default exposure"),
    "loan_to_income": ("AA06", "Requested loan amount excessive relative to verified annual income"),
    "installment_to_income": ("AA07", "Proposed monthly installment burden too high relative to income"),
    "log_annual_inc": ("AA08", "Insufficient annual income to support requested credit facility"),
    "revol_util": ("AA09", "High revolving credit line utilization"),
    "bc_util": ("AA10", "High bankcard credit utilization"),
    "percent_bc_gt_75": ("AA11", "Too many bankcard accounts exceeding 75% utilization"),
    "inq_last_6mths": ("AA12", "Excessive recent credit bureau inquiries in past 6 months"),
    "delinq_2yrs": ("AA13", "Recent delinquency history within past 24 months"),
    "acc_open_past_24mths": ("AA14", "Too many new credit accounts opened in past 24 months"),
    "credit_history_months": ("AA15", "Length of established credit history is insufficient"),
    "mort_acc": ("AA16", "Limited real-estate / mortgage credit history"),
    "pub_rec": ("AA17", "Derogatory public record(s) on credit report"),
    "pub_rec_bankruptcies": ("AA18", "Prior bankruptcy filing on credit bureau report"),
    "loan_amnt": ("AA19", "Requested principal exposure exceeds policy limit for risk profile"),
    "installment": ("AA20", "Monthly scheduled payment amount too high"),
    "revol_bal_to_inc": ("AA21", "Revolving debt balance high relative to annual income"),
    "tot_cur_bal": ("AA22", "Total current balance across active accounts is elevated"),
    "total_rev_hi_lim": ("AA23", "Limited total revolving credit limit capacity"),
    "num_actv_rev_tl": ("AA24", "Number of active revolving tradelines with balances is high"),
    "mths_since_recent_inq": ("AA25", "Very recent credit inquiry activity"),
    "emp_length_years": ("AA26", "Short employment tenure"),
    "home_ownership__RENT": ("AA27", "Housing status (renting) indicates higher liquidity risk"),
    "verification_status__Verified": ("AA28", "Income verification tier associated with elevated risk"),
    "purpose__small_business": ("AA29", "Loan purpose (small business) carries elevated default risk"),
    "purpose__debt_consolidation": ("AA30", "Debt consolidation purpose indicates existing leverage strain"),
}


def feature_to_adverse_action(feature_name: str) -> tuple[str, str]:
    """Map an engineered feature name to a compliant ECOA reason code and description."""
    if feature_name in ADVERSE_ACTION_CATALOG:
        return ADVERSE_ACTION_CATALOG[feature_name]
    if feature_name.startswith("home_ownership__"):
        return ("AA27", "Housing tenure profile associated with elevated credit risk")
    if feature_name.startswith("purpose__"):
        return ("AA31", "Requested loan purpose carries elevated historical default risk")
    if feature_name.startswith("verification_status__"):
        return ("AA28", "Income verification profile associated with elevated risk")
    return ("AA99", f"Credit bureau characteristic ({feature_name}) increased estimated default risk")


class AdverseActionExplainer:
    """Computes TreeSHAP values and extracts top-4 ECOA/FCRA adverse-action reason codes."""

    def __init__(self, tree_model: Any, feature_names: list[str]) -> None:
        self.tree_model = tree_model
        self.feature_names = list(feature_names)
        self._explainer = shap.TreeExplainer(tree_model)

    def shap_values(self, x_df: pd.DataFrame) -> np.ndarray:
        """Compute binary-class positive-class SHAP log-odds contributions."""
        raw = self._explainer.shap_values(x_df)
        if isinstance(raw, list):
            arr = np.asarray(raw[1], dtype=float)
        else:
            arr = np.asarray(raw, dtype=float)
            if arr.ndim == 3:
                arr = arr[:, :, 1]
        return arr

    def global_importance(self, x_df: pd.DataFrame, top_k: int = 12) -> list[dict[str, Any]]:
        """Compute global mean(|SHAP|) importance across a sample."""
        vals = self.shap_values(x_df)
        mean_abs = np.abs(vals).mean(axis=0)
        order = np.argsort(-mean_abs)[:top_k]
        return [
            {
                "feature": self.feature_names[i],
                "mean_abs_shap": round(float(mean_abs[i]), 5),
                "reason_code": feature_to_adverse_action(self.feature_names[i])[0],
            }
            for i in order
        ]

    def adverse_action_reasons(
        self,
        x_row: pd.DataFrame,
        top_k: int = 4,
    ) -> list[dict[str, Any]]:
        """Extract top-k risk-increasing (positive SHAP) ECOA reason codes for one application."""
        vals = self.shap_values(x_row)[0]
        pos_indices = [i for i in np.argsort(-vals) if vals[i] > 0.0]

        reasons: list[dict[str, Any]] = []
        seen_codes: set[str] = set()
        for idx in pos_indices:
            feat = self.feature_names[idx]
            code, desc = feature_to_adverse_action(feat)
            if code in seen_codes:
                continue
            seen_codes.add(code)
            reasons.append(
                {
                    "code": code,
                    "feature": feat,
                    "reason": desc,
                    "shap_log_odds_impact": round(float(vals[idx]), 5),
                }
            )
            if len(reasons) >= top_k:
                break
        return reasons

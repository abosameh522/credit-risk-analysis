"""Population Stability Index (PSI) and Characteristic Stability Index (CSI) drift monitor."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from credit_risk.features import engineer_origination_features


def drift_status(psi_value: float) -> str:
    """Standard banking traffic-light thresholds for PSI / CSI."""
    if psi_value < 0.10:
        return "GREEN"
    if psi_value < 0.25:
        return "AMBER"
    return "RED"


def compute_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    n_bins: int = 10,
    eps: float = 1e-4,
) -> float:
    """Compute Population Stability Index (PSI) using quantile bins fit on the expected array."""
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp = exp[~np.isnan(exp)]
    act = act[~np.isnan(act)]
    if len(exp) == 0 or len(act) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    edges = np.unique(np.quantile(exp, quantiles))
    if len(edges) == 0:
        return 0.0

    exp_bins = np.digitize(exp, edges, right=True)
    act_bins = np.digitize(act, edges, right=True)
    n_buckets = len(edges) + 1

    exp_counts = np.bincount(exp_bins, minlength=n_buckets).astype(float)
    act_counts = np.bincount(act_bins, minlength=n_buckets).astype(float)

    exp_pct = np.clip(exp_counts / exp_counts.sum(), eps, 1.0)
    act_pct = np.clip(act_counts / act_counts.sum(), eps, 1.0)

    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(max(psi, 0.0), 5)


def compute_csi_report(
    reference_df: pd.DataFrame,
    target_df: pd.DataFrame,
    features: list[str] | None = None,
    n_bins: int = 10,
) -> dict[str, dict[str, Any]]:
    """Compute Characteristic Stability Index (CSI) across key origination features."""
    ref_eng = engineer_origination_features(reference_df)
    tgt_eng = engineer_origination_features(target_df)

    cols = features or [
        "fico_mid",
        "int_rate",
        "dti",
        "loan_amnt",
        "log_annual_inc",
        "revol_util",
        "sub_grade_num",
        "credit_history_months",
    ]

    report: dict[str, dict[str, Any]] = {}
    for col in cols:
        if col not in ref_eng.columns or col not in tgt_eng.columns:
            continue
        val = compute_psi(
            pd.to_numeric(ref_eng[col], errors="coerce").to_numpy(),
            pd.to_numeric(tgt_eng[col], errors="coerce").to_numpy(),
            n_bins=n_bins,
        )
        report[col] = {"csi": val, "status": drift_status(val)}
    return report


def compute_vintage_drift_report(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    pd_train: np.ndarray,
    pd_val: np.ndarray,
    pd_test: np.ndarray,
) -> dict[str, Any]:
    """Compute full PSI (score) and CSI (features) drift report across Train -> Val -> Test."""
    psi_train_val = compute_psi(pd_train, pd_val)
    psi_train_test = compute_psi(pd_train, pd_test)
    psi_val_test = compute_psi(pd_val, pd_test)

    return {
        "score_psi": {
            "train_to_val": {"psi": psi_train_val, "status": drift_status(psi_train_val)},
            "train_to_test": {"psi": psi_train_test, "status": drift_status(psi_train_test)},
            "val_to_test": {"psi": psi_val_test, "status": drift_status(psi_val_test)},
        },
        "feature_csi_train_to_val": compute_csi_report(train_df, val_df),
        "feature_csi_train_to_test": compute_csi_report(train_df, test_df),
    }

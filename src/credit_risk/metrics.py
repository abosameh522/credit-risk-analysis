"""Banking credit risk evaluation metrics: ROC-AUC, Gini, KS, PR-AUC, Brier, ECE, Bootstrap CIs."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve


def compute_ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    """Compute Kolmogorov-Smirnov (KS) separation statistic and optimal separation threshold."""
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    diff = tpr - fpr
    best_idx = int(np.argmax(diff))
    return float(diff[best_idx]), float(thresholds[best_idx])


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) using quantile-spaced reliability bins."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    edges = np.quantile(y_prob, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0] = -1e-9
    edges[-1] = 1.0 + 1e-9
    bin_ids = np.digitize(y_prob, edges[1:-1], right=True)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        mask = bin_ids == b
        if not np.any(mask):
            continue
        weight = mask.sum() / n
        ece += weight * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def compute_decile_table(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute 10-decile risk ranking table and monotonicity diagnostics."""
    df = pd.DataFrame({"y": np.asarray(y_true, dtype=int), "pd": np.asarray(y_prob, dtype=float)})
    df["decile"] = pd.qcut(df["pd"].rank(method="first"), q=10, labels=range(1, 11)).astype(int)
    agg = (
        df.groupby("decile", observed=False)
        .agg(
            n_loans=("y", "count"),
            n_defaults=("y", "sum"),
            actual_default_rate=("y", "mean"),
            mean_predicted_pd=("pd", "mean"),
        )
        .reset_index()
    )
    rates = agg["actual_default_rate"].to_numpy()
    violations = int(np.sum(np.diff(rates) < 0))
    spearman_rho = float(spearmanr(agg["decile"].to_numpy(), rates).statistic)
    diag = {
        "spearman_rho": round(spearman_rho, 4),
        "monotonic_violations": violations,
        "is_strictly_monotonic": violations == 0,
        "top_to_bottom_decile_lift": round(float(rates[-1] / max(rates[0], 1e-6)), 2),
    }
    return agg, diag


def evaluate_pd_model(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    """Compute full suite of banking credit risk discrimination & calibration metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)

    roc_auc = float(roc_auc_score(y_true, y_prob))
    gini = 2.0 * roc_auc - 1.0
    ks_stat, ks_thresh = compute_ks_statistic(y_true, y_prob)
    pr_auc = float(average_precision_score(y_true, y_prob))
    brier = float(brier_score_loss(y_true, y_prob))
    ece = compute_ece(y_true, y_prob, n_bins=10)
    _, decile_diag = compute_decile_table(y_true, y_prob)

    return {
        "roc_auc": round(roc_auc, 5),
        "gini": round(gini, 5),
        "ks_statistic": round(ks_stat, 5),
        "ks_threshold": round(ks_thresh, 5),
        "pr_auc": round(pr_auc, 5),
        "brier_score": round(brier, 5),
        "ece": round(ece, 5),
        "mean_predicted_pd": round(float(y_prob.mean()), 5),
        "actual_default_rate": round(float(y_true.mean()), 5),
        "decile_monotonicity": decile_diag,
    }


def bootstrap_metrics_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Compute 95% percentile bootstrap confidence intervals for key banking metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    rng = np.random.default_rng(seed)
    n = len(y_true)

    aucs = np.empty(n_bootstrap, dtype=float)
    ginis = np.empty(n_bootstrap, dtype=float)
    kss = np.empty(n_bootstrap, dtype=float)
    prs = np.empty(n_bootstrap, dtype=float)
    briers = np.empty(n_bootstrap, dtype=float)

    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_prob[idx]
        if yt.sum() == 0 or yt.sum() == n:
            continue
        auc = float(roc_auc_score(yt, yp))
        aucs[i] = auc
        ginis[i] = 2.0 * auc - 1.0
        kss[i], _ = compute_ks_statistic(yt, yp)
        prs[i] = float(average_precision_score(yt, yp))
        briers[i] = float(brier_score_loss(yt, yp))

    def _ci(arr: np.ndarray) -> dict[str, float]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return {"low": round(float(lo), 5), "high": round(float(hi), 5)}

    return {
        "roc_auc_ci95": _ci(aucs),
        "gini_ci95": _ci(ginis),
        "ks_ci95": _ci(kss),
        "pr_auc_ci95": _ci(prs),
        "brier_ci95": _ci(briers),
    }

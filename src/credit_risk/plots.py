"""Publication-grade banking visualizations for credit risk underwriting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Clean institutional palette
PALETTE = {
    "navy": "#1B365D",
    "teal": "#008080",
    "amber": "#D97706",
    "crimson": "#B91C1C",
    "slate": "#475569",
    "emerald": "#047857",
    "grid": "#E2E8F0",
    "bg": "#FFFFFF",
}


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(PALETTE["bg"])
    ax.grid(True, color=PALETTE["grid"], linestyle="--", linewidth=0.7, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_roc_ks_comparison(
    y_test: np.ndarray,
    model_preds: dict[str, np.ndarray],
    champion_name: str,
    output_path: Path,
) -> None:
    """2-panel chart: ROC curves (all models) + KS cumulative separation curve (champion)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=160)

    colors = [
        PALETTE["slate"],
        PALETTE["teal"],
        PALETTE["amber"],
        "#6366F1",
        PALETTE["navy"],
    ]
    for (name, probs), color in zip(model_preds.items(), colors, strict=False):
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc = roc_auc_score(y_test, probs)
        gini = 2.0 * auc - 1.0
        lw = 2.6 if name == champion_name else 1.5
        alpha = 1.0 if name == champion_name else 0.78
        label = f"{name} (AUC={auc:.4f}, Gini={gini:.4f})"
        ax1.plot(fpr, tpr, label=label, color=color, linewidth=lw, alpha=alpha)

    ax1.plot([0, 1], [0, 1], color="#94A3B8", linestyle=":", linewidth=1.2, label="Random (AUC=0.50)")
    ax1.set_title("Sealed Out-of-Time ROC Comparison (2018 Vintage)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("False Positive Rate (Non-Defaults Flagged)")
    ax1.set_ylabel("True Positive Rate (Defaults Captured)")
    ax1.legend(loc="lower right", fontsize=8.3, frameon=True, facecolor="white")
    _style_ax(ax1)

    # Panel 2: KS separation curve for champion
    champ_pd = model_preds[champion_name]
    fpr, tpr, thresholds = roc_curve(y_test, champ_pd)
    ks_idx = int(np.argmax(tpr - fpr))
    ks_val = float(tpr[ks_idx] - fpr[ks_idx])
    ks_thresh = float(thresholds[ks_idx])

    # Sort by descending risk (ascending threshold) for cumulative capture plot
    order = np.argsort(champ_pd)
    sorted_y = np.asarray(y_test)[order]
    cum_bad = np.cumsum(sorted_y) / max(sorted_y.sum(), 1)
    cum_good = np.cumsum(1 - sorted_y) / max((1 - sorted_y).sum(), 1)
    pct_pop = np.linspace(0.0, 1.0, len(sorted_y))

    diff = np.abs(cum_good - cum_bad)
    max_i = int(np.argmax(diff))

    ax2.plot(pct_pop * 100, cum_good * 100, label="Cumulative Good (Fully Paid)", color=PALETTE["emerald"], lw=2.2)
    ax2.plot(pct_pop * 100, cum_bad * 100, label="Cumulative Bad (Charged Off)", color=PALETTE["crimson"], lw=2.2)
    ax2.vlines(
        pct_pop[max_i] * 100,
        cum_bad[max_i] * 100,
        cum_good[max_i] * 100,
        colors=PALETTE["navy"],
        linestyles="--",
        linewidth=2.0,
        label=f"Max KS = {ks_val:.4f} (PD={ks_thresh:.3f})",
    )
    ax2.set_title(f"KS Separation Curve — {champion_name}", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Population Percentile (Sorted Low → High PD)")
    ax2.set_ylabel("Cumulative Distribution (%)")
    ax2.legend(loc="upper left", fontsize=8.8, frameon=True, facecolor="white")
    _style_ax(ax2)

    fig.tight_layout(pad=1.8)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_vintage_calibration_drift(
    y_test: np.ndarray,
    uncalibrated_pd: np.ndarray,
    calibrated_pd: np.ndarray,
    drift_report: dict[str, Any],
    output_path: Path,
) -> None:
    """2-panel chart: Reliability calibration curve + PSI/CSI vintage drift bar chart."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=160)

    def _bin_points(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> tuple[np.ndarray, np.ndarray]:
        edges = np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1))
        edges[0] -= 1e-6
        edges[-1] += 1e-6
        bids = np.digitize(p, edges[1:-1], right=True)
        xs, ys = [], []
        for b in range(n_bins):
            m = bids == b
            if np.any(m):
                xs.append(float(p[m].mean()))
                ys.append(float(y[m].mean()))
        return np.array(xs), np.array(ys)

    ux, uy = _bin_points(y_test, uncalibrated_pd)
    cx, cy = _bin_points(y_test, calibrated_pd)

    max_v = max(float(ux.max()), float(uy.max()), float(cx.max()), float(cy.max()), 0.55)
    ax1.plot([0, max_v], [0, max_v], linestyle="--", color="#94A3B8", lw=1.4, label="Perfect Calibration")
    ax1.plot(ux, uy, marker="o", color=PALETTE["amber"], lw=2.0, label="Uncalibrated Stack (Train 2013-16)")
    ax1.plot(cx, cy, marker="s", color=PALETTE["navy"], lw=2.4, label="Recalibrated Stack (Val 2017 -> Test 2018)")
    ax1.set_title("Out-of-Time Reliability Curve (2018 Sealed Test)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Mean Predicted PD (Decile Bin)")
    ax1.set_ylabel("Observed Default Rate")
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white")
    _style_ax(ax1)

    # Panel 2: PSI & CSI Drift bars (Train 2013-16 -> Test 2018)
    items: list[tuple[str, float]] = [
        ("Score PD (PSI)", float(drift_report["score_psi"]["train_to_test"]["psi"])),
    ]
    for feat, info in drift_report["feature_csi_train_to_test"].items():
        items.append((feat, float(info["csi"])))
    items.sort(key=lambda kv: kv[1])

    labels = [k for k, _ in items]
    vals = [v for _, v in items]
    bar_colors = [
        PALETTE["emerald"] if v < 0.10 else PALETTE["amber"] if v < 0.25 else PALETTE["crimson"]
        for v in vals
    ]

    ax2.barh(labels, vals, color=bar_colors, edgecolor="white", height=0.68)
    ax2.axvline(0.10, color=PALETTE["amber"], linestyle="--", lw=1.5, label="Monitor Threshold (0.10)")
    ax2.axvline(0.25, color=PALETTE["crimson"], linestyle="--", lw=1.5, label="Recalibrate Threshold (0.25)")
    for i, v in enumerate(vals):
        ax2.text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=8.5, color="#1E293B")

    ax2.set_title("Vintage Drift: PSI & CSI (Train 2013–16 → Test 2018)", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Stability Index Value")
    ax2.legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="white")
    _style_ax(ax2)

    fig.tight_layout(pad=1.8)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_underwriting_profit_frontier(
    economics_report: dict[str, Any],
    output_path: Path,
) -> None:
    """Dual-axis Expected Profit & Portfolio Default Rate vs Approval-Rate Efficient Frontier."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frontier = economics_report["efficient_frontier"]
    approval_pct = np.array([row["approval_rate"] * 100.0 for row in frontier])
    profit_m = np.array([row["realized_profit_usd"] / 1e6 for row in frontier])
    default_pct = np.array([row["approved_default_rate"] * 100.0 for row in frontier])

    fig, ax1 = plt.subplots(figsize=(10.5, 5.4), dpi=160)

    ln1 = ax1.plot(
        approval_pct,
        profit_m,
        marker="o",
        color=PALETTE["navy"],
        linewidth=2.5,
        label="Realized Portfolio Profit ($M)",
    )
    ax1.axhline(0.0, color="#94A3B8", linestyle=":", linewidth=1.2)

    # Highlight optimized policy point
    ep = economics_report["expected_profit_policy"]
    ax1.scatter(
        [ep["approval_rate"] * 100.0],
        [ep["realized_profit_usd"] / 1e6],
        color=PALETTE["emerald"],
        s=120,
        zorder=5,
        label=f"Optimal EL Policy ({ep['approval_rate']*100:.1f}% Appr, ${ep['realized_profit_usd']/1e6:.2f}M)",
    )

    ax1.set_xlabel("Loan Approval Rate (%)", fontsize=10.5)
    ax1.set_ylabel("Realized Portfolio Profit ($ Millions, USD)", color=PALETTE["navy"], fontsize=10.5)
    ax1.tick_params(axis="y", labelcolor=PALETTE["navy"])
    _style_ax(ax1)

    ax2 = ax1.twinx()
    ln2 = ax2.plot(
        approval_pct,
        default_pct,
        marker="s",
        linestyle="--",
        color=PALETTE["crimson"],
        linewidth=2.0,
        label="Approved Portfolio Default Rate (%)",
    )
    ax2.set_ylabel("Approved Portfolio Default Rate (%)", color=PALETTE["crimson"], fontsize=10.5)
    ax2.tick_params(axis="y", labelcolor=PALETTE["crimson"])
    ax2.spines["top"].set_visible(False)

    # Combined legend
    lines = ln1 + ln2 + [ax1.collections[0]]
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="upper left", fontsize=8.8, frameon=True, facecolor="white")

    ax1.set_title(
        "Underwriting Efficient Frontier: Realized Profit & Default Rate vs Approval Rate (2018 Sealed Test)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_shap_adverse_action(
    global_importance: list[dict[str, Any]],
    example_case: dict[str, Any],
    output_path: Path,
) -> None:
    """2-panel chart: Global mean(|SHAP|) importance + example declined loan ECOA Adverse Action codes."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.5), dpi=160)

    # Panel 1: Global SHAP
    top = list(reversed(global_importance[:10]))
    feats = [row["feature"] for row in top]
    vals = [row["mean_abs_shap"] for row in top]
    ax1.barh(feats, vals, color=PALETTE["navy"], height=0.68)
    for i, v in enumerate(vals):
        ax1.text(v + max(vals) * 0.015, i, f"{v:.4f}", va="center", fontsize=8.5)
    ax1.set_title("Global Risk Drivers — Mean |SHAP| (Monotonic LightGBM)", fontsize=11.2, fontweight="bold")
    ax1.set_xlabel("Mean |SHAP Value| (Log-Odds Impact)")
    _style_ax(ax1)

    # Panel 2: Example Declined Application ECOA Reason Codes
    reasons = list(reversed(example_case["adverse_action_codes"]))
    r_labels = [f"{r['code']}: {r['feature']}" for r in reasons]
    r_vals = [r["shap_log_odds_impact"] for r in reasons]

    ax2.barh(r_labels, r_vals, color=PALETTE["crimson"], height=0.55)
    for i, (_r, v) in enumerate(zip(reasons, r_vals, strict=False)):
        ax2.text(v + max(r_vals) * 0.02, i, f"+{v:.3f}", va="center", fontsize=8.8, fontweight="bold")

    subtitle = (
        f"Declined Example: PD={example_case['calibrated_pd']*100:.1f}% "
        f"(Grade {example_case['risk_grade']}) | "
        f"Loan=${example_case['loan_amnt']:,.0f}, FICO={example_case['fico_mid']:.0f}, "
        f"DTI={example_case['dti']:.1f}%"
    )
    ax2.set_title(f"ECOA / FCRA Adverse Action Breakdown\n{subtitle}", fontsize=10.2, fontweight="bold")
    ax2.set_xlabel("Risk-Increasing SHAP Contribution (+Log-Odds)")
    _style_ax(ax2)

    fig.tight_layout(pad=1.8)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)

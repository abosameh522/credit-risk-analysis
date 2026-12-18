"""Regulatory Weight-of-Evidence (WoE) + Information Value (IV) Logistic Scorecard."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from credit_risk.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    engineer_origination_features,
)


@dataclass
class BinSpec:
    feature: str
    is_numeric: bool
    edges: list[float] = field(default_factory=list)
    woe_map: dict[str, float] = field(default_factory=dict)
    default_woe: float = 0.0
    iv: float = 0.0


def _compute_woe_iv_from_bins(
    bin_labels: pd.Series,
    y: np.ndarray,
    eps: float = 0.5,
) -> tuple[dict[str, float], float]:
    """Compute Laplace-smoothed WoE per bin and total Information Value (IV)."""
    tmp = pd.DataFrame({"bin": bin_labels.astype(str), "y": y.astype(int)})
    grouped = tmp.groupby("bin", observed=False)["y"].agg(["count", "sum"])
    total_bad = float(y.sum())
    total_good = float(len(y) - total_bad)

    woe_map: dict[str, float] = {}
    iv = 0.0
    for label, row in grouped.iterrows():
        bad = float(row["sum"])
        good = float(row["count"] - bad)
        dist_good = (good + eps) / (total_good + eps * len(grouped))
        dist_bad = (bad + eps) / (total_bad + eps * len(grouped))
        woe = float(np.log(dist_good / dist_bad))
        woe_map[str(label)] = woe
        iv += (dist_good - dist_bad) * woe

    return woe_map, float(iv)


def _monotonic_quantile_edges(
    values: pd.Series,
    y: np.ndarray,
    max_bins: int = 8,
    min_bins: int = 2,
) -> list[float]:
    """Find quantile bin edges that produce a monotonic default rate across bins."""
    valid_mask = values.notna().to_numpy()
    x_valid = values[valid_mask].to_numpy(dtype=float)
    y_valid = y[valid_mask]
    if len(np.unique(x_valid)) <= 2:
        med = float(np.nanmedian(x_valid)) if len(x_valid) else 0.0
        return [-np.inf, med, np.inf]

    for n_bins in range(max_bins, min_bins - 1, -1):
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
        interior = np.unique(np.quantile(x_valid, quantiles))
        if len(interior) == 0:
            continue
        edges = [-np.inf, *interior.tolist(), np.inf]
        codes = np.digitize(x_valid, interior, right=True)
        rates = []
        for b in range(len(interior) + 1):
            m = codes == b
            if m.sum() == 0:
                continue
            rates.append(float(y_valid[m].mean()))
        if len(rates) >= 2:
            diffs = np.diff(rates)
            if np.all(diffs >= -1e-4) or np.all(diffs <= 1e-4):
                return edges

    med = float(np.nanmedian(x_valid))
    return [-np.inf, med, np.inf]


class WoEScorecard:
    """Interpretable banking WoE + IV Logistic Regression Scorecard.

    Computes monotonic Weight-of-Evidence binning, filters features by Information Value (IV),
    fits a regularized logistic regression on WoE features, and scales log-odds to credit score
    points (PDO = 20, Base Score = 600 at 50:1 Good:Bad odds).
    """

    def __init__(
        self,
        min_iv: float = 0.02,
        max_bins: int = 8,
        c_reg: float = 0.5,
        pdo: float = 20.0,
        base_score: float = 600.0,
        base_odds: float = 50.0,
    ) -> None:
        self.min_iv = min_iv
        self.max_bins = max_bins
        self.c_reg = c_reg
        self.pdo = pdo
        self.base_score = base_score
        self.base_odds = base_odds

        self.bin_specs_: dict[str, BinSpec] = {}
        self.selected_features_: list[str] = []
        self.model_: LogisticRegression | None = None

    def _bin_series(self, series: pd.Series, spec: BinSpec) -> pd.Series:
        if spec.is_numeric:
            num = pd.to_numeric(series, errors="coerce")
            interior = spec.edges[1:-1]
            labels = pd.Series("MISSING", index=series.index, dtype="object")
            valid = num.notna()
            if valid.any():
                idx = np.digitize(num[valid].to_numpy(dtype=float), interior, right=True)
                labels.loc[valid] = [f"B{i}" for i in idx]
            return labels
        return series.astype(str).fillna("MISSING")

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> WoEScorecard:
        eng = engineer_origination_features(df)
        y_arr = np.asarray(y, dtype=int)
        self.bin_specs_ = {}

        for col in NUMERIC_FEATURES:
            if col not in eng.columns:
                continue
            s = pd.to_numeric(eng[col], errors="coerce")
            edges = _monotonic_quantile_edges(s, y_arr, max_bins=self.max_bins)
            spec = BinSpec(feature=col, is_numeric=True, edges=edges)
            bins = self._bin_series(s, spec)
            woe_map, iv = _compute_woe_iv_from_bins(bins, y_arr)
            spec.woe_map = woe_map
            spec.iv = iv
            spec.default_woe = 0.0
            self.bin_specs_[col] = spec

        for col in CATEGORICAL_FEATURES:
            if col not in eng.columns:
                continue
            s = eng[col].astype(str).fillna("MISSING")
            spec = BinSpec(feature=col, is_numeric=False)
            woe_map, iv = _compute_woe_iv_from_bins(s, y_arr)
            spec.woe_map = woe_map
            spec.iv = iv
            spec.default_woe = 0.0
            self.bin_specs_[col] = spec

        self.selected_features_ = [
            f
            for f, spec in sorted(
                self.bin_specs_.items(), key=lambda kv: kv[1].iv, reverse=True
            )
            if spec.iv >= self.min_iv
        ]
        if not self.selected_features_:
            # Fallback to top 5 features by IV if dataset is tiny
            self.selected_features_ = [
                f
                for f, _ in sorted(
                    self.bin_specs_.items(), key=lambda kv: kv[1].iv, reverse=True
                )[:5]
            ]

        x_woe = self.transform_woe(df)
        self.model_ = LogisticRegression(C=self.c_reg, max_iter=1000, solver="lbfgs")
        self.model_.fit(x_woe, y_arr)
        return self

    def transform_woe(self, df: pd.DataFrame) -> np.ndarray:
        if not self.selected_features_:
            raise RuntimeError("WoEScorecard must be fit before transform_woe.")
        eng = engineer_origination_features(df)
        cols = []
        for feat in self.selected_features_:
            spec = self.bin_specs_[feat]
            if feat in eng.columns:
                bins = self._bin_series(eng[feat], spec)
                vals = bins.map(spec.woe_map).fillna(spec.default_woe).to_numpy(dtype=np.float64)
            else:
                vals = np.full(len(eng), spec.default_woe, dtype=np.float64)
            cols.append(vals)
        return np.column_stack(cols)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("WoEScorecard must be fit before predict_proba.")
        x_woe = self.transform_woe(df)
        return self.model_.predict_proba(x_woe)

    def predict_pd(self, df: pd.DataFrame) -> np.ndarray:
        return self.predict_proba(df)[:, 1]

    def predict_score(self, df: pd.DataFrame) -> np.ndarray:
        """Convert predicted PD into standard credit score points (higher = lower risk)."""
        pd_hat = np.clip(self.predict_pd(df), 1e-6, 1.0 - 1e-6)
        good_bad_odds = (1.0 - pd_hat) / pd_hat
        factor = self.pdo / np.log(2.0)
        offset = self.base_score - factor * np.log(self.base_odds)
        return np.round(offset + factor * np.log(good_bad_odds), 1)

    def iv_table(self) -> pd.DataFrame:
        """Return sorted Information Value (IV) summary table."""
        rows = [
            {
                "feature": feat,
                "iv": round(spec.iv, 5),
                "strength": (
                    "Strong"
                    if spec.iv >= 0.30
                    else "Medium"
                    if spec.iv >= 0.10
                    else "Weak"
                    if spec.iv >= 0.02
                    else "Unpredictive"
                ),
                "selected": feat in self.selected_features_,
            }
            for feat, spec in self.bin_specs_.items()
        ]
        return pd.DataFrame(rows).sort_values("iv", ascending=False).reset_index(drop=True)

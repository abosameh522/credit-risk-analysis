"""End-to-end bank-grade multi-vintage credit risk underwriting training pipeline."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.special import logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from credit_risk.config import EconomicsConfig, TrainingConfig
from credit_risk.data import load_loan_dataset, temporal_split
from credit_risk.drift import compute_vintage_drift_report
from credit_risk.economics import (
    assign_risk_grade,
    compute_expected_loss,
    compute_loan_expected_profit,
    evaluate_underwriting_economics,
    optimize_underwriting_policy,
)
from credit_risk.explain import AdverseActionExplainer
from credit_risk.features import OriginationFeatureTransformer
from credit_risk.metrics import bootstrap_metrics_ci, evaluate_pd_model
from credit_risk.plots import (
    plot_roc_ks_comparison,
    plot_shap_adverse_action,
    plot_underwriting_profit_frontier,
    plot_vintage_calibration_drift,
)
from credit_risk.scorecard import WoEScorecard

LOGGER = logging.getLogger("credit_risk.train")


def _safe_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=float), 1e-5, 1.0 - 1e-5))


@dataclass
class UnderwritingBundle:
    """Serialized production underwriting artifact containing models, calibrator, and policy."""

    transformer: OriginationFeatureTransformer
    scorecard: WoEScorecard
    lgbm: lgb.LGBMClassifier
    xgb_model: xgb.XGBClassifier
    catboost: CatBoostClassifier
    stack_meta: LogisticRegression
    calibrator: IsotonicRegression | LogisticRegression
    calibration_method: str
    economics: EconomicsConfig
    profit_hurdle_usd: float
    pd_threshold: float
    metadata: dict[str, Any]

    def _base_predictions(self, raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
        x_mat = self.transformer.transform(raw_df)
        preds = {
            "woe_scorecard": self.scorecard.predict_pd(raw_df),
            "lightgbm_monotonic": self.lgbm.predict_proba(x_mat)[:, 1],
            "xgboost_monotonic": self.xgb_model.predict_proba(x_mat)[:, 1],
            "catboost": self.catboost.predict_proba(x_mat)[:, 1],
        }
        return x_mat, preds

    def predict_uncalibrated_stack(self, raw_df: pd.DataFrame) -> np.ndarray:
        _, preds = self._base_predictions(raw_df)
        stack_x = np.column_stack(
            [
                _safe_logit(preds["woe_scorecard"]),
                _safe_logit(preds["lightgbm_monotonic"]),
                _safe_logit(preds["xgboost_monotonic"]),
                _safe_logit(preds["catboost"]),
            ]
        )
        return self.stack_meta.predict_proba(stack_x)[:, 1]

    def calibrate_probs(self, raw_probs: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(raw_probs, dtype=float), 1e-5, 1.0 - 1e-5)
        if self.calibration_method == "isotonic" and isinstance(self.calibrator, IsotonicRegression):
            cal = self.calibrator.predict(p)
        else:
            cal = self.calibrator.predict_proba(_safe_logit(p).reshape(-1, 1))[:, 1]
        return np.clip(np.asarray(cal, dtype=float), 1e-4, 0.999)

    def predict_pd(self, raw_df: pd.DataFrame) -> np.ndarray:
        uncal = self.predict_uncalibrated_stack(raw_df)
        return self.calibrate_probs(uncal)

    def underwrite(self, raw_df: pd.DataFrame, include_explanations: bool = True) -> list[dict[str, Any]]:
        """Score, price, decide, and generate ECOA adverse-action codes for loan applications."""
        x_mat = self.transformer.transform(raw_df)
        cal_pd = self.predict_pd(raw_df)
        score_pts = self.scorecard.predict_score(raw_df)

        loan_amnt = raw_df["loan_amnt"].to_numpy(dtype=float)
        int_rate = raw_df["int_rate"].to_numpy(dtype=float)
        term_months = raw_df["term_months"].to_numpy(dtype=float)

        exp_loss = compute_expected_loss(cal_pd, loan_amnt, self.economics)
        exp_profit = compute_loan_expected_profit(cal_pd, loan_amnt, int_rate, term_months, self.economics)

        explainer = (
            AdverseActionExplainer(self.lgbm, self.transformer.feature_names_)
            if include_explanations
            else None
        )

        decisions: list[dict[str, Any]] = []
        for i in range(len(raw_df)):
            pd_i = float(cal_pd[i])
            ep_i = float(exp_profit[i])
            el_i = float(exp_loss[i])
            approved = ep_i >= self.profit_hurdle_usd
            reasons = (
                explainer.adverse_action_reasons(x_mat.iloc[[i]], top_k=4)
                if explainer is not None
                else []
            )
            decisions.append(
                {
                    "calibrated_pd": round(pd_i, 5),
                    "scorecard_points": float(score_pts[i]),
                    "risk_grade": assign_risk_grade(pd_i),
                    "decision": "APPROVE" if approved else "DECLINE",
                    "expected_profit_usd": round(ep_i, 2),
                    "expected_loss_usd": round(el_i, 2),
                    "adverse_action_codes": reasons,
                }
            )
        return decisions


def _build_lgbm(monotonic_constraints: list[int], seed: int, fast: bool = False) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        n_estimators=120 if fast else 550,
        learning_rate=0.05 if fast else 0.035,
        num_leaves=31 if fast else 47,
        subsample_for_bin=100_000,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        min_child_samples=40 if fast else 120,
        reg_alpha=1.0,
        reg_lambda=5.0,
        monotone_constraints=monotonic_constraints,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )


def _build_xgb(monotonic_constraints: list[int], seed: int, fast: bool = False) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        n_estimators=120 if fast else 500,
        learning_rate=0.05 if fast else 0.035,
        max_depth=5 if fast else 6,
        min_child_weight=20 if fast else 80,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        tree_method="hist",
        monotone_constraints=tuple(monotonic_constraints),
        eval_metric="logloss",
        random_state=seed,
        n_jobs=-1,
    )


def _build_catboost(seed: int, fast: bool = False) -> CatBoostClassifier:
    return CatBoostClassifier(
        iterations=120 if fast else 550,
        learning_rate=0.06 if fast else 0.045,
        depth=5 if fast else 6,
        l2_leaf_reg=6.0,
        random_seed=seed,
        thread_count=-1,
        verbose=False,
    )


def run_training(
    cfg: TrainingConfig,
    df_override: pd.DataFrame | None = None,
    fast_mode: bool = False,
    generate_plots: bool = True,
) -> dict[str, Any]:
    """Execute full bank-grade multi-vintage underwriting training and evaluation."""
    df = df_override.copy() if df_override is not None else load_loan_dataset(cfg.dataset.parquet_path)
    train_df, val_df, test_df = temporal_split(df, cfg.split)

    y_train = train_df["default"].to_numpy(dtype=int)
    y_val = val_df["default"].to_numpy(dtype=int)
    y_test = test_df["default"].to_numpy(dtype=int)

    LOGGER.info(
        "Temporal splits ready: train=%d (%.2f%% default) | val=%d (%.2f%%) | test=%d (%.2f%%)",
        len(train_df),
        y_train.mean() * 100,
        len(val_df),
        y_val.mean() * 100,
        len(test_df),
        y_test.mean() * 100,
    )

    # 1. Fit leak-free feature transformer ONLY on Train vintage
    transformer = OriginationFeatureTransformer().fit(train_df)
    x_train = transformer.transform(train_df)
    x_val = transformer.transform(val_df)
    x_test = transformer.transform(test_df)
    mono = transformer.monotonic_constraints_

    # 2. Generate OOF base-model predictions on Train for leak-free stacking
    n_folds = 3 if fast_mode else cfg.modeling.cv_folds
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=cfg.dataset.random_seed)
    oof_preds = np.zeros((len(train_df), 4), dtype=float)

    LOGGER.info("Computing %d-fold OOF predictions for stacking ensemble...", n_folds)
    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(x_train, y_train), start=1):
        tr_raw = train_df.iloc[tr_idx]
        va_raw = train_df.iloc[va_idx]
        x_tr, y_tr = x_train.iloc[tr_idx], y_train[tr_idx]
        x_va = x_train.iloc[va_idx]

        sc_f = WoEScorecard().fit(tr_raw, y_tr)
        oof_preds[va_idx, 0] = sc_f.predict_pd(va_raw)

        lgb_f = _build_lgbm(mono, cfg.dataset.random_seed + fold_idx, fast=fast_mode)
        lgb_f.fit(x_tr, y_tr)
        oof_preds[va_idx, 1] = lgb_f.predict_proba(x_va)[:, 1]

        xgb_f = _build_xgb(mono, cfg.dataset.random_seed + fold_idx, fast=fast_mode)
        xgb_f.fit(x_tr, y_tr)
        oof_preds[va_idx, 2] = xgb_f.predict_proba(x_va)[:, 1]

        cat_f = _build_catboost(cfg.dataset.random_seed + fold_idx, fast=fast_mode)
        cat_f.fit(x_tr, y_tr)
        oof_preds[va_idx, 3] = cat_f.predict_proba(x_va)[:, 1]

    # 3. Fit full base models on Train vintage (2013-2016)
    LOGGER.info("Fitting full base models on Train vintage...")
    scorecard = WoEScorecard().fit(train_df, y_train)
    lgbm_model = _build_lgbm(mono, cfg.dataset.random_seed, fast=fast_mode).fit(x_train, y_train)
    xgb_model = _build_xgb(mono, cfg.dataset.random_seed, fast=fast_mode).fit(x_train, y_train)
    cat_model = _build_catboost(cfg.dataset.random_seed, fast=fast_mode).fit(x_train, y_train)

    # 4. Fit OOF Logistic Stacker
    oof_logits = np.column_stack([_safe_logit(oof_preds[:, j]) for j in range(4)])
    stack_meta = LogisticRegression(C=0.5, max_iter=1000)
    stack_meta.fit(oof_logits, y_train)

    def _stack_predict(raw_part: pd.DataFrame, x_part: pd.DataFrame) -> tuple[dict[str, np.ndarray], np.ndarray]:
        base = {
            "woe_scorecard": scorecard.predict_pd(raw_part),
            "lightgbm_monotonic": lgbm_model.predict_proba(x_part)[:, 1],
            "xgboost_monotonic": xgb_model.predict_proba(x_part)[:, 1],
            "catboost": cat_model.predict_proba(x_part)[:, 1],
        }
        logits = np.column_stack(
            [
                _safe_logit(base["woe_scorecard"]),
                _safe_logit(base["lightgbm_monotonic"]),
                _safe_logit(base["xgboost_monotonic"]),
                _safe_logit(base["catboost"]),
            ]
        )
        return base, stack_meta.predict_proba(logits)[:, 1]

    _, stack_train_uncal = _stack_predict(train_df, x_train)
    val_base_preds, stack_val_uncal = _stack_predict(val_df, x_val)
    test_base_preds, stack_test_uncal = _stack_predict(test_df, x_test)

    # 5. Vintage recalibration on Validation vintage (2017) to correct macro base-rate shift
    cal_method = cfg.modeling.calibration_method
    if cal_method == "isotonic":
        calibrator: IsotonicRegression | LogisticRegression = IsotonicRegression(
            y_min=1e-4, y_max=0.999, out_of_bounds="clip"
        )
        calibrator.fit(stack_val_uncal, y_val)
        stack_train_cal = np.clip(calibrator.predict(stack_train_uncal), 1e-4, 0.999)
        stack_val_cal = np.clip(calibrator.predict(stack_val_uncal), 1e-4, 0.999)
        stack_test_cal = np.clip(calibrator.predict(stack_test_uncal), 1e-4, 0.999)
    else:
        calibrator = LogisticRegression(C=10.0, max_iter=500)
        calibrator.fit(_safe_logit(stack_val_uncal).reshape(-1, 1), y_val)
        stack_train_cal = calibrator.predict_proba(_safe_logit(stack_train_uncal).reshape(-1, 1))[:, 1]
        stack_val_cal = calibrator.predict_proba(_safe_logit(stack_val_uncal).reshape(-1, 1))[:, 1]
        stack_test_cal = calibrator.predict_proba(_safe_logit(stack_test_uncal).reshape(-1, 1))[:, 1]

    # 6. Evaluate all models on Sealed Test (2018)
    test_model_preds = {
        **test_base_preds,
        "calibrated_stack": stack_test_cal,
    }
    val_model_preds = {
        **val_base_preds,
        "calibrated_stack": stack_val_cal,
    }

    test_metrics = {name: evaluate_pd_model(y_test, preds) for name, preds in test_model_preds.items()}
    val_metrics = {name: evaluate_pd_model(y_val, preds) for name, preds in val_model_preds.items()}
    uncal_test_metrics = evaluate_pd_model(y_test, stack_test_uncal)

    n_boot = 100 if fast_mode else cfg.modeling.n_bootstrap
    LOGGER.info("Computing %d-bootstrap 95%% CIs on Sealed Test vintage...", n_boot)
    champion_ci = bootstrap_metrics_ci(
        y_test, stack_test_cal, n_bootstrap=n_boot, seed=cfg.dataset.random_seed
    )

    # 7. Loan-level underwriting economics (optimize on Val 2017, evaluate on Test 2018)
    policy = optimize_underwriting_policy(y_val, stack_val_cal, val_df, cfg.economics)
    econ_test = evaluate_underwriting_economics(
        y_test=y_test,
        pd_test=stack_test_cal,
        test_df=test_df,
        econ=cfg.economics,
        profit_hurdle_usd=policy["optimal_expected_profit_hurdle_usd"],
        pd_threshold=policy["optimal_pd_threshold"],
    )

    # 8. PSI / CSI Vintage Drift Report
    drift_report = compute_vintage_drift_report(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        pd_train=stack_train_cal,
        pd_val=stack_val_cal,
        pd_test=stack_test_cal,
    )

    # 9. TreeSHAP Global Importance + Example Declined Loan ECOA Adverse Action Codes
    explainer = AdverseActionExplainer(lgbm_model, transformer.feature_names_)
    shap_sample_n = min(1500 if not fast_mode else 200, len(x_test))
    rng = np.random.default_rng(cfg.dataset.random_seed)
    sample_idx = rng.choice(len(x_test), size=shap_sample_n, replace=False)
    global_shap = explainer.global_importance(x_test.iloc[sample_idx], top_k=12)

    # Pick a representative high-risk declined loan from Sealed Test
    declined_candidates = np.where(stack_test_cal >= 0.32)[0]
    ex_pos = int(declined_candidates[0]) if len(declined_candidates) else int(np.argmax(stack_test_cal))
    ex_row_raw = test_df.iloc[ex_pos]
    ex_reasons = explainer.adverse_action_reasons(x_test.iloc[[ex_pos]], top_k=4)
    example_adverse_action = {
        "calibrated_pd": round(float(stack_test_cal[ex_pos]), 5),
        "risk_grade": assign_risk_grade(float(stack_test_cal[ex_pos])),
        "actual_default": int(y_test[ex_pos]),
        "loan_amnt": float(ex_row_raw["loan_amnt"]),
        "int_rate": float(ex_row_raw["int_rate"]),
        "fico_mid": float(ex_row_raw["fico_mid"]),
        "dti": float(ex_row_raw["dti"]),
        "adverse_action_codes": ex_reasons,
    }

    # 10. Save serialized underwriting bundle
    bundle = UnderwritingBundle(
        transformer=transformer,
        scorecard=scorecard,
        lgbm=lgbm_model,
        xgb_model=xgb_model,
        catboost=cat_model,
        stack_meta=stack_meta,
        calibrator=calibrator,
        calibration_method=cal_method,
        economics=cfg.economics,
        profit_hurdle_usd=policy["optimal_expected_profit_hurdle_usd"],
        pd_threshold=policy["optimal_pd_threshold"],
        metadata={
            "model_version": "3.0.0",
            "train_vintages": f"{cfg.split.train_start_year}-{cfg.split.train_end_year}",
            "val_vintage": str(cfg.split.val_year),
            "test_vintage": str(cfg.split.test_year),
            "n_features": len(transformer.feature_names_),
            "monotonic_features": [
                f for f, c in zip(transformer.feature_names_, mono, strict=True) if c != 0
            ],
        },
    )
    cfg.paths.model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, cfg.paths.model_path)

    # 11. Build full evaluation summary JSON
    vintage_breakdown = {
        str(int(yr)): {
            "n_loans": int(len(grp)),
            "default_rate": round(float(grp["default"].mean()), 5),
            "mean_loan_amnt": round(float(grp["loan_amnt"].mean()), 2),
            "mean_int_rate": round(float(grp["int_rate"].mean()), 2),
        }
        for yr, grp in df.groupby("issue_year", sort=True)
    }

    summary: dict[str, Any] = {
        "dataset": {
            "total_loans": int(len(df)),
            "overall_default_rate": round(float(df["default"].mean()), 5),
            "train_loans": int(len(train_df)),
            "train_default_rate": round(float(y_train.mean()), 5),
            "val_loans": int(len(val_df)),
            "val_default_rate": round(float(y_val.mean()), 5),
            "test_loans": int(len(test_df)),
            "test_default_rate": round(float(y_test.mean()), 5),
            "vintage_breakdown": vintage_breakdown,
        },
        "scorecard_top_iv": scorecard.iv_table().head(12).to_dict(orient="records"),
        "stacking_weights": {
            name: round(float(w), 4)
            for name, w in zip(
                ["woe_scorecard", "lightgbm_monotonic", "xgboost_monotonic", "catboost"],
                stack_meta.coef_[0],
                strict=True,
            )
        },
        "validation_metrics_2017": val_metrics,
        "sealed_test_metrics_2018": test_metrics,
        "calibration_impact_2018": {
            "uncalibrated_stack": {
                "brier_score": uncal_test_metrics["brier_score"],
                "ece": uncal_test_metrics["ece"],
                "mean_predicted_pd": uncal_test_metrics["mean_predicted_pd"],
                "actual_default_rate": uncal_test_metrics["actual_default_rate"],
            },
            "calibrated_stack": {
                "brier_score": test_metrics["calibrated_stack"]["brier_score"],
                "ece": test_metrics["calibrated_stack"]["ece"],
                "mean_predicted_pd": test_metrics["calibrated_stack"]["mean_predicted_pd"],
                "actual_default_rate": test_metrics["calibrated_stack"]["actual_default_rate"],
            },
        },
        "champion_bootstrap_ci95": champion_ci,
        "underwriting_policy_val_2017": policy,
        "underwriting_economics_test_2018": econ_test,
        "vintage_drift": drift_report,
        "global_shap_importance": global_shap,
        "example_adverse_action": example_adverse_action,
    }

    cfg.paths.metrics_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.paths.metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 12. Generate publication-grade PNG charts
    if generate_plots:
        fig_dir = Path(cfg.paths.figures_dir)
        fig_dir.mkdir(parents=True, exist_ok=True)
        plot_roc_ks_comparison(
            y_test=y_test,
            model_preds=test_model_preds,
            champion_name="calibrated_stack",
            output_path=fig_dir / "roc_ks_comparison.png",
        )
        plot_vintage_calibration_drift(
            y_test=y_test,
            uncalibrated_pd=stack_test_uncal,
            calibrated_pd=stack_test_cal,
            drift_report=drift_report,
            output_path=fig_dir / "vintage_calibration_drift.png",
        )
        plot_underwriting_profit_frontier(
            economics_report=econ_test,
            output_path=fig_dir / "underwriting_profit_frontier.png",
        )
        plot_shap_adverse_action(
            global_importance=global_shap,
            example_case=example_adverse_action,
            output_path=fig_dir / "shap_adverse_action.png",
        )
        LOGGER.info("Saved 4 publication charts to %s", fig_dir)

    return summary

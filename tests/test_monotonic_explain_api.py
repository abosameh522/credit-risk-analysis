"""Tests for monotonic constraints, ECOA SHAP adverse-action codes, E2E pipeline, and FastAPI."""

from __future__ import annotations

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from credit_risk.api import create_app
from credit_risk.config import (
    DatasetConfig,
    EconomicsConfig,
    ModelingConfig,
    PathsConfig,
    SplitConfig,
    TrainingConfig,
)
from credit_risk.data import generate_synthetic_fixture
from credit_risk.explain import AdverseActionExplainer
from credit_risk.train import UnderwritingBundle, run_training


@pytest.fixture(scope="module")
def trained_artifacts(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict, UnderwritingBundle]:
    tmp = tmp_path_factory.mktemp("credit_risk_e2e")
    df = generate_synthetic_fixture(n_rows=2400, seed=99)
    cfg = TrainingConfig(
        dataset=DatasetConfig(
            source_url="unused",
            parquet_path=tmp / "unused.parquet",
            target_rows=2400,
            min_year=2013,
            max_year=2018,
            random_seed=99,
        ),
        split=SplitConfig(train_start_year=2013, train_end_year=2016, val_year=2017, test_year=2018),
        economics=EconomicsConfig(
            lgd=0.65,
            ead_factor=0.78,
            funding_cost_rate=0.045,
            servicing_cost_rate=0.010,
            prepayment_haircut=0.80,
        ),
        modeling=ModelingConfig(n_bootstrap=40, calibration_method="isotonic", cv_folds=3),
        paths=PathsConfig(
            model_path=tmp / "bundle.joblib",
            metrics_path=tmp / "summary.json",
            figures_dir=tmp / "figures",
        ),
    )
    summary = run_training(cfg, df_override=df, fast_mode=True, generate_plots=True)
    bundle: UnderwritingBundle = joblib.load(cfg.paths.model_path)
    return summary, bundle


def test_end_to_end_training_outputs_and_charts(
    trained_artifacts: tuple[dict, UnderwritingBundle],
) -> None:
    summary, bundle = trained_artifacts
    assert set(summary["sealed_test_metrics_2018"].keys()) == {
        "woe_scorecard",
        "lightgbm_monotonic",
        "xgboost_monotonic",
        "catboost",
        "calibrated_stack",
    }
    assert summary["sealed_test_metrics_2018"]["calibrated_stack"]["roc_auc"] > 0.70
    assert len(summary["global_shap_importance"]) >= 5
    assert bundle.metadata["model_version"] == "3.0.0"


def test_monotonic_constraints_fico_and_dti(
    trained_artifacts: tuple[dict, UnderwritingBundle],
) -> None:
    _, bundle = trained_artifacts
    sample = generate_synthetic_fixture(n_rows=25, seed=101)
    x_base = bundle.transformer.transform(sample)

    # Higher FICO must NEVER increase predicted PD for monotonic LightGBM & XGBoost
    x_high_fico = x_base.copy()
    x_high_fico["fico_mid"] = x_base["fico_mid"] + 60.0
    assert np.all(
        bundle.lgbm.predict_proba(x_high_fico)[:, 1] <= bundle.lgbm.predict_proba(x_base)[:, 1] + 1e-6
    )
    assert np.all(
        bundle.xgb_model.predict_proba(x_high_fico)[:, 1]
        <= bundle.xgb_model.predict_proba(x_base)[:, 1] + 1e-6
    )

    # Higher DTI must NEVER decrease predicted PD for monotonic LightGBM & XGBoost
    x_high_dti = x_base.copy()
    x_high_dti["dti"] = x_base["dti"] + 15.0
    assert np.all(
        bundle.lgbm.predict_proba(x_high_dti)[:, 1] >= bundle.lgbm.predict_proba(x_base)[:, 1] - 1e-6
    )
    assert np.all(
        bundle.xgb_model.predict_proba(x_high_dti)[:, 1]
        >= bundle.xgb_model.predict_proba(x_base)[:, 1] - 1e-6
    )


def test_ecoa_adverse_action_codes_top4(
    trained_artifacts: tuple[dict, UnderwritingBundle],
) -> None:
    _, bundle = trained_artifacts
    risky = generate_synthetic_fixture(n_rows=5, seed=102)
    risky.loc[0, "fico_mid"] = 625.0
    risky.loc[0, "dti"] = 38.0
    risky.loc[0, "int_rate"] = 24.5
    risky.loc[0, "term_months"] = 60

    x_mat = bundle.transformer.transform(risky.iloc[[0]])
    explainer = AdverseActionExplainer(bundle.lgbm, bundle.transformer.feature_names_)
    reasons = explainer.adverse_action_reasons(x_mat, top_k=4)

    assert 1 <= len(reasons) <= 4
    for r in reasons:
        assert r["code"].startswith("AA")
        assert r["shap_log_odds_impact"] > 0.0
        assert len(r["reason"]) > 10


def test_fastapi_health_underwrite_and_batch(
    trained_artifacts: tuple[dict, UnderwritingBundle],
) -> None:
    _, bundle = trained_artifacts
    app = create_app(bundle=bundle)
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    payload = {
        "loan_amnt": 18000.0,
        "term_months": 36,
        "int_rate": 13.5,
        "grade": "C",
        "sub_grade": "C2",
        "annual_inc": 75000.0,
        "dti": 19.2,
        "fico_mid": 695.0,
    }
    r_one = client.post("/underwrite", json=payload)
    assert r_one.status_code == 200
    body = r_one.json()
    assert 0.0 < body["calibrated_pd"] < 1.0
    assert body["risk_grade"] in {"A", "B", "C", "D", "E", "F", "G"}
    assert body["decision"] in {"APPROVE", "DECLINE"}
    assert isinstance(body["adverse_action_codes"], list)

    r_batch = client.post("/underwrite/batch", json={"applications": [payload, payload]})
    assert r_batch.status_code == 200
    assert r_batch.json()["count"] == 2
    assert len(r_batch.json()["decisions"]) == 2

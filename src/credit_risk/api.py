"""FastAPI Real-Time Credit Underwriting Service with ECOA Adverse-Action Codes."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from credit_risk.train import UnderwritingBundle


class LoanApplication(BaseModel):
    """Origination-only loan application payload."""

    loan_amnt: float = Field(..., gt=0, le=100_000, examples=[15000.0])
    term_months: int = Field(36, description="Loan term in months (36 or 60)", examples=[36])
    int_rate: float = Field(..., gt=0, le=45.0, examples=[13.56])
    installment: float | None = Field(default=None, gt=0)
    grade: str = Field("C", examples=["C"])
    sub_grade: str = Field("C2", examples=["C2"])
    emp_length_years: float = Field(5.0, ge=0, le=40)
    home_ownership: str = Field("MORTGAGE", examples=["MORTGAGE"])
    annual_inc: float = Field(..., ge=1000, examples=[72000.0])
    verification_status: str = Field("Source Verified", examples=["Source Verified"])
    purpose: str = Field("debt_consolidation", examples=["debt_consolidation"])
    addr_state: str = Field("CA", examples=["CA"])
    application_type: str = Field("Individual", examples=["Individual"])
    dti: float = Field(..., ge=0, le=100, examples=[18.4])
    fico_mid: float = Field(..., ge=500, le=850, examples=[692.0])
    delinq_2yrs: float = Field(0.0, ge=0)
    inq_last_6mths: float = Field(1.0, ge=0)
    open_acc: float = Field(10.0, ge=0)
    pub_rec: float = Field(0.0, ge=0)
    revol_bal: float = Field(12000.0, ge=0)
    revol_util: float = Field(48.5, ge=0, le=150)
    total_acc: float = Field(22.0, ge=1)
    credit_history_months: float = Field(180.0, ge=0)
    mort_acc: float = Field(1.0, ge=0)
    pub_rec_bankruptcies: float = Field(0.0, ge=0)
    acc_open_past_24mths: float = Field(4.0, ge=0)
    bc_util: float = Field(52.0, ge=0, le=150)
    percent_bc_gt_75: float = Field(33.3, ge=0, le=100)
    tot_cur_bal: float = Field(95000.0, ge=0)
    total_rev_hi_lim: float = Field(28000.0, ge=0)
    num_actv_rev_tl: float = Field(5.0, ge=0)
    mo_sin_old_rev_tl_op: float = Field(160.0, ge=0)
    mths_since_recent_inq: float = Field(6.0, ge=0)

    def to_record(self) -> dict[str, Any]:
        rec = self.model_dump()
        if rec["installment"] is None:
            r = (rec["int_rate"] / 100.0) / 12.0
            n = rec["term_months"]
            rec["installment"] = round(
                rec["loan_amnt"] * (r * (1 + r) ** n) / max((1 + r) ** n - 1, 1e-9), 2
            )
        return rec


class AdverseActionReason(BaseModel):
    code: str
    feature: str
    reason: str
    shap_log_odds_impact: float


class UnderwritingDecision(BaseModel):
    calibrated_pd: float
    scorecard_points: float
    risk_grade: str
    decision: str
    expected_profit_usd: float
    expected_loss_usd: float
    adverse_action_codes: list[AdverseActionReason]


class BatchUnderwriteRequest(BaseModel):
    applications: list[LoanApplication] = Field(..., min_length=1, max_length=500)


class BatchUnderwriteResponse(BaseModel):
    count: int
    decisions: list[UnderwritingDecision]


def _default_model_path() -> Path:
    return Path(os.getenv("CREDIT_MODEL_PATH", "models/underwriting_bundle.joblib"))


@lru_cache(maxsize=1)
def load_bundle(model_path: str | None = None) -> UnderwritingBundle:
    path = Path(model_path) if model_path else _default_model_path()
    if not path.exists():
        raise FileNotFoundError(
            f"Underwriting bundle not found at {path}. Run `credit-risk train` first."
        )
    return joblib.load(path)


def create_app(bundle: UnderwritingBundle | None = None) -> FastAPI:
    """Create FastAPI underwriting application (accepts injected bundle for testing)."""
    app = FastAPI(
        title="Credit Risk Underwriting API",
        version="3.0.0",
        description=(
            "Bank-grade credit underwriting service returning calibrated PD, risk grade (A-G), "
            "loan-level expected profit (EL = PD * LGD * EAD), and ECOA adverse-action reason codes."
        ),
    )
    app.state.bundle = bundle

    def _get_bundle() -> UnderwritingBundle:
        if app.state.bundle is not None:
            return app.state.bundle
        try:
            app.state.bundle = load_bundle()
            return app.state.bundle
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/health")
    def health() -> dict[str, Any]:
        b = _get_bundle()
        return {
            "status": "ok",
            "model_version": b.metadata.get("model_version", "3.0.0"),
            "train_vintages": b.metadata.get("train_vintages"),
            "val_vintage": b.metadata.get("val_vintage"),
            "test_vintage": b.metadata.get("test_vintage"),
            "profit_hurdle_usd": b.profit_hurdle_usd,
            "pd_threshold": b.pd_threshold,
        }

    @app.post("/underwrite", response_model=UnderwritingDecision)
    def underwrite_single(application: LoanApplication) -> dict[str, Any]:
        b = _get_bundle()
        df = pd.DataFrame([application.to_record()])
        return b.underwrite(df, include_explanations=True)[0]

    @app.post("/underwrite/batch", response_model=BatchUnderwriteResponse)
    def underwrite_batch(payload: BatchUnderwriteRequest) -> dict[str, Any]:
        b = _get_bundle()
        df = pd.DataFrame([app_item.to_record() for app_item in payload.applications])
        results = b.underwrite(df, include_explanations=True)
        return {"count": len(results), "decisions": results}

    return app


app = create_app()

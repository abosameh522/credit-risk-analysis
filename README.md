# Credit Risk Underwriting & Default Probability Engine

[![CI](https://github.com/abosameh522/credit-risk-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/abosameh522/credit-risk-analysis/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Bank-grade, multi-vintage consumer credit risk underwriting pipeline trained and validated on **300,000 real LendingClub resolved loans (2013–2018)** with strict out-of-time temporal splits, origination-only anti-leakage gates, Weight-of-Evidence (WoE/IV) regulatory scorecard, monotonic-constrained GBDTs, calibrated out-of-fold stacking, loan-level `EL = PD × LGD × EAD` underwriting economics, ECOA/FCRA TreeSHAP adverse-action reason codes, PSI/CSI vintage drift monitoring, and a containerized FastAPI serving layer.

---

## System Architecture

```mermaid
flowchart LR
    A["LendingClub Stream<br/>(300k Resolved Loans 2013–2018)"] --> B["Origination Leakage Guard<br/>(Rejects 40 Post-Origination Cols)"]
    B --> C["Strict Out-of-Time Split<br/>Train 2013–16 | Val 2017 | Test 2018"]
    C --> D["Feature Pipeline &<br/>Monotonic Constraints"]
    D --> E1["WoE + IV Logistic Scorecard"]
    D --> E2["Monotonic LightGBM"]
    D --> E3["Monotonic XGBoost"]
    D --> E4["CatBoost"]
    E1 & E2 & E3 & E4 --> F["5-Fold OOF Logistic Stacker<br/>+ 2017 Isotonic Recalibration"]
    F --> G["Loan-Level Economics<br/>EL = PD × LGD × EAD"]
    F --> H["PSI / CSI Vintage Drift"]
    E2 --> I["TreeSHAP ECOA<br/>Adverse-Action Codes"]
    G & I --> J["FastAPI Underwriting Service<br/>/health | /underwrite | /underwrite/batch"]
```

---

## Real Multi-Vintage Dataset & Anti-Leakage Guard

Data is streamed directly over HTTP from HuggingFace (`codesignal/lending-club-loan-accepted`, `accepted_2007_to_2018Q4.csv`, 2.26M raw rows → 1.25M resolved 2013–2018 loans → stratified 300,000 resolved loans) using chunked parsing (<1 GB RAM, no multi-GB raw CSV persisted to disk).

- **Strict Origination-Only Schema:** `FORBIDDEN_LEAKAGE_COLUMNS` explicitly rejects 40 post-origination columns (`total_pymnt`, `recoveries`, `last_pymnt_amnt`, `out_prncp`, `last_fico_range_high`, `hardship_*`, `settlement_*`, etc.) at ingestion and feature engineering time.
- **Resolved Loans Only:** Target `default = 1` (`Charged Off`) vs `0` (`Fully Paid`); active `Current` loans are excluded.

| Split | Origination Vintages | Loans | Observed Default Rate | Mean Loan Amount | Mean Interest Rate |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Train** | 2013–2016 | 209,356 | 20.16% | $14,592 | 13.14% |
| **Validation** | 2017 | 34,488 | 23.03% | $14,333 | 13.90% |
| **Sealed Test** | 2018 | 56,156 | 15.75% | $14,872 | 13.42% |
| **Total** | **2013–2018** | **300,000** | **19.66%** | **$14,615** | **13.28%** |

---

## Sealed Out-of-Time Model Benchmarks (2018 Vintage, n = 56,156)

All models are trained strictly on `2013–2016`, tuned/calibrated on `2017`, and evaluated once on the sealed `2018` vintage. Monotonic constraints enforce banking domain soundness (e.g., higher `fico_mid`, `log_annual_inc`, or `credit_history_months` never increase PD; higher `dti`, `int_rate`, `sub_grade_num`, or `inq_last_6mths` never decrease PD).

| Model | ROC-AUC | Gini (`2·AUC-1`) | KS Stat | PR-AUC | Brier | ECE | Decile ρ | Violations |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `woe_scorecard` *(Regulatory Baseline)* | 0.6943 | 0.3886 | 0.2877 | 0.2824 | 0.1260 | 0.0269 | 1.000 | 0 |
| `xgboost_monotonic` | 0.7123 | 0.4245 | 0.3143 | 0.3033 | 0.1254 | 0.0351 | 1.000 | 0 |
| `lightgbm_monotonic` | 0.7137 | 0.4273 | 0.3186 | 0.3036 | 0.1255 | 0.0359 | 1.000 | 0 |
| `catboost` | 0.7138 | 0.4277 | 0.3170 | 0.3056 | 0.1245 | 0.0341 | 1.000 | 0 |
| **`calibrated_stack` (Champion)** | **0.7152** | **0.4303** | **0.3200** | **0.3006** | **0.1267** | **0.0578** | **1.000** | **0** |

**Champion 1,000-Bootstrap 95% Confidence Intervals (2018 Sealed Test):**
- **ROC-AUC:** `0.7152` `[0.7098, 0.7205]`
- **Gini:** `0.4303` `[0.4197, 0.4410]`
- **KS Statistic:** `0.3200` `[0.3101, 0.3301]`
- **PR-AUC:** `0.3006` `[0.2919, 0.3087]`
- **Brier Score:** `0.1267` `[0.1251, 0.1282]`

![ROC and KS Separation Comparison](docs/images/roc_ks_comparison.png)

---

## Loan-Level Underwriting Economics (`EL = PD × LGD × EAD`)

Rather than flat dollar constants, each application is underwritten via loan-level Expected Profit:

$$\text{ExpectedProfit}_i = (1 - \widehat{\text{PD}}_i) \cdot \text{NetInterestMargin}(\text{LoanAmount}_i, r_i, T_i) - \widehat{\text{PD}}_i \cdot \text{LGD} \cdot \text{EAD}_i$$

with unsecured consumer `LGD = 0.65`, `EAD = 0.78 × loan_amnt`, funding + servicing carry `5.5%/yr`, and an `80%` prepayment haircut on contractual amortized interest.

| Underwriting Policy (Evaluated on 56,156 Sealed 2018 Loans) | Approval Rate | Approved Default Rate | Realized Profit (USD) | Lift vs Approve-All |
| :--- | ---: | ---: | ---: | ---: |
| Approve-All Baseline | 100.00% | 15.75% | $5,945,814 | — |
| Grade A–C Heuristic | 76.05% | 12.15% | -$7,344,591 | -$13,290,405 |
| **Model-Optimized Expected-Profit Policy** *(Val-2017 Hurdle)* | **27.76%** | **12.05%** | **$16,962,913** | **+$11,017,099** |
| Efficient Frontier Peak *(55% Approval)* | 55.00% | 11.30% | $19,289,009 | +$13,343,195 |

![Underwriting Profit and Default Rate Efficient Frontier](docs/images/underwriting_profit_frontier.png)

---

## Calibration & Vintage Drift Monitoring (PSI / CSI)

- **Macro Base-Rate Shift & Right-Censoring:** The 2017 Validation vintage exhibits a `23.03%` default rate vs `20.16%` in 2013–2016 and `15.75%` among early-resolved 2018 loans (right-censoring in the 2018Q4 snapshot). Recalibrating on 2017 drives 2017 ECE to `0.0000`, while revealing conservative over-prediction (`21.54%` mean PD vs `15.75%` realized) on early-resolved 2018 loans.
- **Score PSI vs Feature CSI:** Overall score PSI remains **`GREEN` (`0.0183`)** from Train → Test, while feature-level CSI surfaces genuine 2018 credit-policy tightening: `revol_util` CSI = **`0.3343` (`RED`)**, `fico_mid` CSI = **`0.1757` (`AMBER`)**, and `int_rate` CSI = **`0.1510` (`AMBER`)**.

![Vintage Calibration Reliability and PSI/CSI Drift](docs/images/vintage_calibration_drift.png)

---

## Regulatory Explainability (ECOA / FCRA Adverse-Action Codes)

Every scored application is accompanied by up to **4 risk-increasing ECOA / Regulation B adverse-action reason codes** extracted via `TreeSHAP` from the monotonic LightGBM model (e.g., `AA02: Credit risk tier / sub-grade outside target risk appetite`, `AA05: Extended loan maturity term (60 months)`, `AA14: Too many new credit accounts opened in past 24 months`).

![Global SHAP Importance and ECOA Adverse-Action Breakdown](docs/images/shap_adverse_action.png)

---

## FastAPI Underwriting Service

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/health` | `GET` | Model version, training vintages, active profit hurdle & PD threshold |
| `/underwrite` | `POST` | Real-time single loan underwriting: calibrated PD, scorecard points, risk grade (`A`–`G`), `APPROVE`/`DECLINE`, expected profit & loss, and top-4 ECOA reason codes |
| `/underwrite/batch` | `POST` | Batch underwriting for up to 500 loan applications |

```bash
# Start API locally
credit-risk serve --host 0.0.0.0 --port 8000

# Example request
curl -X POST http://localhost:8000/underwrite \
  -H "Content-Type: application/json" \
  -d '{
    "loan_amnt": 18000, "term_months": 36, "int_rate": 13.56,
    "grade": "C", "sub_grade": "C2", "annual_inc": 75000,
    "dti": 19.2, "fico_mid": 695
  }'
```

---

## Quickstart & Verification

```bash
# 1. Create virtual environment & install dependencies
make install

# 2. Stream 300,000 real LendingClub 2013–2018 resolved loans into local Parquet
make fetch

# 3. Train models, calibrate, evaluate economics/drift, and generate charts
make train

# 4. Run linter and full test suite with coverage (27 tests)
make lint
make test

# 5. Build and run containerized underwriting API (run after step 3 so ./models/ exists)
docker build -t credit-risk-underwriting .
docker run -p 8000:8000 -v $(pwd)/models:/app/models credit-risk-underwriting
```

---

## Project Structure

```text
├── configs/training.yaml              # Streaming, vintage splits, LGD/EAD & monotonic settings
├── docs/images/                       # Committed ROC/KS, calibration/PSI, profit & SHAP charts
├── reports/evaluation_summary.json    # Committed full 300k-loan evaluation & drift metrics
├── scripts/fetch_data.py              # Streaming HuggingFace LendingClub Parquet builder
├── src/credit_risk/
│   ├── api.py                         # FastAPI service (/health, /underwrite, /underwrite/batch)
│   ├── cli.py                         # CLI (fetch, train, serve)
│   ├── config.py                      # Typed YAML configuration models
│   ├── data.py                        # Vintage splitting, cleaning & CI synthetic fixture
│   ├── drift.py                       # Score PSI & feature CSI vintage drift monitor
│   ├── economics.py                   # Loan-level PD × LGD × EAD underwriting frontier
│   ├── explain.py                     # TreeSHAP global drivers & top-4 ECOA AA* reason codes
│   ├── features.py                    # Origination feature engineering & monotonic mapping
│   ├── metrics.py                     # ROC-AUC, Gini, KS, PR-AUC, Brier, ECE, Bootstrap CIs
│   ├── plots.py                       # Publication-grade Matplotlib chart suite
│   ├── scorecard.py                   # Monotonic WoE binning, IV & regulatory scorecard
│   ├── train.py                       # 5-model training + OOF stacking + 2017 recalibration
│   └── validate.py                    # Schema & 40-column post-origination leakage guard
├── tests/                             # 27 unit & integration tests (87% coverage)
├── Dockerfile
├── Makefile
└── pyproject.toml
```

Full machine-readable evaluation results are committed in [`reports/evaluation_summary.json`](reports/evaluation_summary.json).

## License

MIT License — see [LICENSE](LICENSE).

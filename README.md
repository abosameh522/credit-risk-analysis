# Credit Risk Scoring Pipeline

A modular consumer credit default-risk modeling pipeline featuring strict origination-time leakage guards, temporal vintage validation (`2020-2024`), probability calibration diagnostics, and expected-loss threshold optimization.

## Problem Statement

Consumer lenders face asymmetric costs: approving a loan that defaults loses principal (modeled at $8,500), whereas rejecting a performing borrower foregoes interest margin ($1,400). Naive random splits also leak macro-economic regime information across vintages. This pipeline trains and compares default-probability models strictly on historical vintages (`2020-2022`), selects model and profit-optimal underwriting thresholds on `2023`, and evaluates once on a sealed `2024` vintage.

## Architecture

```mermaid
flowchart LR
    A[scripts/fetch_data.py<br/>50k Origination Loans] --> B[validate.py<br/>Schema + Leakage Guard]
    B --> C[features.py<br/>Ratios + ColumnTransformer]
    C --> D[train.py<br/>Temporal Split 2020-2022 / 2023 / 2024]
    D --> E[Profit-Optimal Threshold<br/>& Sealed 2024 Evaluation]
```

- **Ingestion (`src/credit_risk/data.py` & `scripts/fetch_data.py`):** Reproducibly generates a 50,000-row LendingClub-style consumer credit dataset across 2020–2024 with realistic missingness (`emp_length_years`, `revol_util`), correlated bureau attributes, and 2023–2024 macro default drift. Raw Parquet is gitignored.
- **Validation (`src/credit_risk/validate.py`):** Enforces schema, positive amount/income bounds, FICO `[300, 850]` range, primary key uniqueness, and explicitly rejects post-origination leakage columns (`recoveries`, `total_pymnt`, `out_prncp`, etc.).
- **Modeling (`src/credit_risk/train.py`):** Fits imputation, scaling, and one-hot encoding strictly inside each `scikit-learn` pipeline. Compares `LogisticRegression`, `RandomForestClassifier`, and `HistGradientBoostingClassifier` on 2023 validation and grid-searches the approval threshold `P(default) < t` to maximize expected profit per applicant.

## Dataset Source & Scale

- **Source:** Realistic **synthetic** LendingClub-style consumer credit origination dataset generated deterministically via `scripts/fetch_data.py` (modeled with correlated FICO/DTI/rate distributions, realistic missingness, and 2023–2024 macro default drift). Not real borrower records.
- **Scale:** 50,000 synthetic consumer loans across 5 annual vintages (`2020-2024`), 20 origination attributes, overall default rate `13.25%` (`14.83%` in 2024 test vintage).
- **Split:** Train (`2020-2022`, 29,847 rows) | Validation (`2023`, 10,211 rows) | Sealed Test (`2024`, 9,942 rows).

## Tech Stack

- **Language:** Python 3.11+
- **ML & Data:** scikit-learn, pandas, NumPy, PyArrow / Parquet, joblib
- **Config & Quality:** PyYAML, structured JSON logging, pytest, Ruff, GitHub Actions

## Quickstart

```bash
# 1. Install dependencies
make install

# 2. Generate 50,000-row raw dataset (data/raw/credit_loans.parquet)
make fetch

# 3. Run temporal training, threshold optimization, and sealed test evaluation
make train

# 4. Run automated tests and linter
make test
make lint
```

## Verified Results

### Validation Comparison (2023 Vintage, n = 10,211)

| Model | ROC-AUC | PR-AUC | Brier | Optimal Threshold | Approval Rate | Expected Profit / Applicant |
|---|---:|---:|---:|---:|---:|---:|
| `logistic_regression` | **0.7937** | **0.4332** | **0.1020** | 0.140 | 69.69% | **$521.91** |
| `hist_gradient_boosting` | 0.7867 | 0.4173 | 0.1034 | 0.130 | 67.20% | $510.35 |
| `random_forest` | 0.7862 | 0.4120 | 0.1041 | 0.120 | 62.13% | $512.05 |

### Sealed Test Evaluation (2024 Vintage, n = 9,942)

- **Selected Model:** `logistic_regression` @ `P(default) < 0.14`
- **ROC-AUC:** `0.7811` | **PR-AUC:** `0.4140` | **Brier Score:** `0.1070`
- **Approval Rate:** `69.73%` (reduces default rate in approved book from `14.83%` to `7.41%`)
- **Expected Profit / Applicant:** `+$464.45` vs approve-all baseline `-$67.77` (**+$532.22 lift/applicant**)
- **Verification:** `pytest` (5 passed), `ruff check` (0 errors)

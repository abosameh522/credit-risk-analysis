"""Real LendingClub multi-vintage data ingestion, cleaning, and CI fixture generation."""

from __future__ import annotations

import logging
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from credit_risk.config import SplitConfig
from credit_risk.validate import (
    assert_no_leakage_columns,
    validate_loan_dataset,
    validate_temporal_splits,
)

LOGGER = logging.getLogger("credit_risk.data")

# Strict whitelist of LendingClub origination-only raw columns
ORIGINATION_RAW_COLUMNS: list[str] = [
    "id",
    "issue_d",
    "loan_status",
    "loan_amnt",
    "term",
    "int_rate",
    "installment",
    "grade",
    "sub_grade",
    "emp_length",
    "home_ownership",
    "annual_inc",
    "verification_status",
    "purpose",
    "addr_state",
    "dti",
    "delinq_2yrs",
    "earliest_cr_line",
    "fico_range_low",
    "fico_range_high",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "mort_acc",
    "pub_rec_bankruptcies",
    "acc_open_past_24mths",
    "bc_util",
    "percent_bc_gt_75",
    "tot_cur_bal",
    "total_rev_hi_lim",
    "num_actv_rev_tl",
    "mo_sin_old_rev_tl_op",
    "mths_since_recent_inq",
    "application_type",
]

# Guard at import time that our raw whitelist never contains a leakage column
assert_no_leakage_columns(ORIGINATION_RAW_COLUMNS)

_MONTH_MAP: dict[str, int] = {
    "Jan": 1,
    "Feb": 2,
    "Mar": 3,
    "Apr": 4,
    "May": 5,
    "Jun": 6,
    "Jul": 7,
    "Aug": 8,
    "Sep": 9,
    "Oct": 10,
    "Nov": 11,
    "Dec": 12,
}


def _parse_mon_year(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Fast vectorized parser for LendingClub 'Mon-YYYY' strings."""
    s = series.astype("string").str.strip()
    parts = s.str.split("-", n=1, expand=True)
    if parts.shape[1] < 2:
        empty = pd.Series(np.nan, index=series.index, dtype="float64")
        return empty, empty
    month = parts[0].map(_MONTH_MAP).astype("float64")
    year = pd.to_numeric(parts[1], errors="coerce").astype("float64")
    return year, month


def _parse_emp_length(series: pd.Series) -> pd.Series:
    """Parse LendingClub emp_length strings ('10+ years', '< 1 year', '3 years') to float years."""
    s = series.astype("string").str.strip()
    out = pd.Series(np.nan, index=series.index, dtype="float64")
    out[s.str.startswith("<", na=False)] = 0.0
    out[s.str.startswith("10+", na=False)] = 10.0
    extracted = s.str.extract(r"^(\d+)", expand=False)
    numeric = pd.to_numeric(extracted, errors="coerce")
    mask = out.isna() & numeric.notna()
    out[mask] = numeric[mask]
    return out


def clean_lendingclub_chunk(
    chunk: pd.DataFrame,
    min_year: int = 2013,
    max_year: int = 2018,
) -> pd.DataFrame:
    """Filter a raw LendingClub chunk to resolved origination-only loans in [min_year, max_year]."""
    assert_no_leakage_columns(chunk.columns)

    resolved = chunk[chunk["loan_status"].isin(["Fully Paid", "Charged Off"])].copy()
    if resolved.empty:
        return pd.DataFrame()

    issue_year, issue_month = _parse_mon_year(resolved["issue_d"])
    resolved["issue_year"] = issue_year
    resolved["issue_month"] = issue_month
    resolved = resolved[
        resolved["issue_year"].notna()
        & (resolved["issue_year"] >= min_year)
        & (resolved["issue_year"] <= max_year)
    ].copy()
    if resolved.empty:
        return pd.DataFrame()

    resolved["issue_year"] = resolved["issue_year"].astype("int16")
    resolved["issue_month"] = resolved["issue_month"].astype("int8")
    resolved["default"] = (resolved["loan_status"] == "Charged Off").astype("int8")

    # Parse term (' 36 months' / ' 60 months')
    term_num = resolved["term"].astype("string").str.extract(r"(\d+)", expand=False)
    resolved["term_months"] = pd.to_numeric(term_num, errors="coerce")
    resolved = resolved[resolved["term_months"].isin([36, 60])].copy()
    if resolved.empty:
        return pd.DataFrame()
    resolved["term_months"] = resolved["term_months"].astype("int16")

    # Numeric coercion
    numeric_cols = [
        "loan_amnt",
        "int_rate",
        "installment",
        "annual_inc",
        "dti",
        "delinq_2yrs",
        "fico_range_low",
        "fico_range_high",
        "inq_last_6mths",
        "open_acc",
        "pub_rec",
        "revol_bal",
        "revol_util",
        "total_acc",
        "mort_acc",
        "pub_rec_bankruptcies",
        "acc_open_past_24mths",
        "bc_util",
        "percent_bc_gt_75",
        "tot_cur_bal",
        "total_rev_hi_lim",
        "num_actv_rev_tl",
        "mo_sin_old_rev_tl_op",
        "mths_since_recent_inq",
    ]
    for col in numeric_cols:
        if col in resolved.columns:
            resolved[col] = pd.to_numeric(resolved[col], errors="coerce").astype("float32")

    # Derived origination bureau fields
    resolved["fico_mid"] = (
        0.5 * (resolved["fico_range_low"] + resolved["fico_range_high"])
    ).astype("float32")
    resolved["emp_length_years"] = _parse_emp_length(resolved["emp_length"]).astype("float32")

    cr_year, cr_month = _parse_mon_year(resolved["earliest_cr_line"])
    cr_months = (resolved["issue_year"] - cr_year) * 12.0 + (resolved["issue_month"] - cr_month)
    resolved["credit_history_months"] = cr_months.clip(lower=0.0, upper=900.0).astype("float32")

    # Sanity filters & outlier clipping
    resolved = resolved[
        resolved["loan_amnt"].notna()
        & (resolved["loan_amnt"] > 0)
        & resolved["int_rate"].notna()
        & (resolved["int_rate"] > 0)
        & (resolved["int_rate"] <= 45.0)
        & resolved["annual_inc"].notna()
        & (resolved["annual_inc"] >= 1000.0)
        & resolved["fico_mid"].notna()
        & (resolved["fico_mid"] >= 500.0)
    ].copy()
    if resolved.empty:
        return pd.DataFrame()

    resolved["dti"] = resolved["dti"].clip(lower=0.0, upper=100.0)
    resolved["revol_util"] = resolved["revol_util"].clip(lower=0.0, upper=150.0)
    resolved["annual_inc"] = resolved["annual_inc"].clip(upper=1_000_000.0)

    # Clean categoricals
    home = resolved["home_ownership"].astype("string").str.strip().str.upper()
    resolved["home_ownership"] = home.where(home.isin(["MORTGAGE", "RENT", "OWN"]), "OTHER")
    resolved["verification_status"] = (
        resolved["verification_status"].astype("string").str.strip().fillna("Not Verified")
    )
    resolved["purpose"] = resolved["purpose"].astype("string").str.strip().fillna("other")
    resolved["grade"] = resolved["grade"].astype("string").str.strip().fillna("C")
    resolved["sub_grade"] = resolved["sub_grade"].astype("string").str.strip().fillna("C3")
    resolved["addr_state"] = resolved["addr_state"].astype("string").str.strip().fillna("OTHER")
    resolved["application_type"] = (
        resolved["application_type"].astype("string").str.strip().fillna("Individual")
    )

    keep_cols = [
        "issue_year",
        "issue_month",
        "default",
        "loan_amnt",
        "term_months",
        "int_rate",
        "installment",
        "grade",
        "sub_grade",
        "emp_length_years",
        "home_ownership",
        "annual_inc",
        "verification_status",
        "purpose",
        "addr_state",
        "application_type",
        "dti",
        "fico_mid",
        "delinq_2yrs",
        "inq_last_6mths",
        "open_acc",
        "pub_rec",
        "revol_bal",
        "revol_util",
        "total_acc",
        "credit_history_months",
        "mort_acc",
        "pub_rec_bankruptcies",
        "acc_open_past_24mths",
        "bc_util",
        "percent_bc_gt_75",
        "tot_cur_bal",
        "total_rev_hi_lim",
        "num_actv_rev_tl",
        "mo_sin_old_rev_tl_op",
        "mths_since_recent_inq",
    ]
    return resolved[keep_cols]


def stream_lendingclub_to_parquet(
    source_url: str,
    output_path: Path,
    target_rows: int = 300_000,
    min_year: int = 2013,
    max_year: int = 2018,
    random_seed: int = 42,
    chunksize: int = 100_000,
) -> pd.DataFrame:
    """Stream LendingClub CSV over HTTP directly into a clean multi-vintage Parquet file.

    Uses curl + chunked pandas parsing so peak memory stays well under 1.5 GB and no
    multi-gigabyte raw CSV is ever written to disk.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Streaming LendingClub dataset from %s", source_url)
    proc = subprocess.Popen(
        ["curl", "-sSL", "--fail", source_url],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None

    chunks: list[pd.DataFrame] = []
    raw_seen = 0
    resolved_seen = 0

    try:
        reader = pd.read_csv(
            proc.stdout,
            usecols=lambda c: c in ORIGINATION_RAW_COLUMNS,
            chunksize=chunksize,
            low_memory=False,
            dtype={"id": "string"},
        )
        for idx, raw_chunk in enumerate(reader, start=1):
            raw_seen += len(raw_chunk)
            cleaned = clean_lendingclub_chunk(raw_chunk, min_year=min_year, max_year=max_year)
            if not cleaned.empty:
                chunks.append(cleaned)
                resolved_seen += len(cleaned)
            if idx % 5 == 0:
                LOGGER.info(
                    "Streamed chunk %d: raw_rows=%d resolved_2013_2018=%d",
                    idx,
                    raw_seen,
                    resolved_seen,
                )
    finally:
        proc.stdout.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0 and not chunks:
            raise RuntimeError(f"curl failed with exit code {ret}: {stderr_out}")

    if not chunks:
        raise RuntimeError("No resolved loans found in stream.")

    full_df = pd.concat(chunks, ignore_index=True)
    del chunks

    LOGGER.info(
        "Stream complete: total_raw=%d total_resolved_%d_%d=%d",
        raw_seen,
        min_year,
        max_year,
        len(full_df),
    )

    # Proportional stratified downsample by issue_year if above target_rows,
    # while keeping all 2018 sealed-test loans (since 2018 has fewer resolved loans).
    if target_rows > 0 and len(full_df) > target_rows:
        rng = np.random.default_rng(random_seed)
        test_mask = full_df["issue_year"] == max_year
        test_part = full_df[test_mask]
        earlier_part = full_df[~test_mask]

        remaining_budget = max(target_rows - len(test_part), 50_000)
        if len(earlier_part) > remaining_budget:
            frac = remaining_budget / len(earlier_part)
            sampled_parts = [test_part]
            for _yr, grp in earlier_part.groupby("issue_year", sort=True):
                n_take = max(1, int(round(len(grp) * frac)))
                take_idx = rng.choice(grp.index.to_numpy(), size=min(n_take, len(grp)), replace=False)
                sampled_parts.append(full_df.loc[take_idx])
            full_df = pd.concat(sampled_parts, ignore_index=True)

    full_df = full_df.sort_values(["issue_year", "issue_month"], kind="mergesort").reset_index(
        drop=True
    )
    validate_loan_dataset(full_df)

    full_df.to_parquet(output_path, index=False, compression="zstd")
    LOGGER.info(
        "Saved %d real LendingClub resolved loans to %s (default_rate=%.4f)",
        len(full_df),
        output_path,
        float(full_df["default"].mean()),
    )
    return full_df


def load_loan_dataset(parquet_path: str | Path) -> pd.DataFrame:
    """Load validated origination-only loan dataset from Parquet."""
    path = Path(parquet_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python scripts/fetch_data.py` first."
        )
    df = pd.read_parquet(path)
    validate_loan_dataset(df)
    return df


def temporal_split(
    df: pd.DataFrame,
    split_cfg: SplitConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset strictly out-of-time into Train, Validation, and Sealed Test vintages."""
    train_df = df[
        (df["issue_year"] >= split_cfg.train_start_year)
        & (df["issue_year"] <= split_cfg.train_end_year)
    ].copy()
    val_df = df[df["issue_year"] == split_cfg.val_year].copy()
    test_df = df[df["issue_year"] == split_cfg.test_year].copy()
    validate_temporal_splits(train_df, val_df, test_df)
    return train_df, val_df, test_df


def generate_synthetic_fixture(n_rows: int = 3600, seed: int = 42) -> pd.DataFrame:
    """Fast deterministic synthetic LendingClub-schema fixture for CI unit tests ONLY."""
    rng = np.random.default_rng(seed)
    years = rng.choice(
        [2013, 2014, 2015, 2016, 2017, 2018],
        size=n_rows,
        p=[0.12, 0.16, 0.20, 0.20, 0.18, 0.14],
    )
    months = rng.integers(1, 13, size=n_rows)

    fico_mid = np.clip(rng.normal(695, 34, size=n_rows), 620, 840).round(0)
    annual_inc = np.clip(rng.lognormal(mean=11.1, sigma=0.55, size=n_rows), 18_000, 350_000).round(0)
    loan_amnt = np.clip(rng.normal(14_500, 7_500, size=n_rows), 2_000, 40_000).round(-2)
    term_months = rng.choice([36, 60], size=n_rows, p=[0.74, 0.26])
    dti = np.clip(rng.normal(18.5, 8.2, size=n_rows), 1.0, 45.0).round(2)
    revol_util = np.clip(rng.normal(52.0, 23.0, size=n_rows), 0.0, 105.0).round(1)
    inq_last_6mths = rng.poisson(0.7, size=n_rows).clip(0, 6)
    delinq_2yrs = rng.poisson(0.3, size=n_rows).clip(0, 5)
    pub_rec = rng.binomial(1, 0.14, size=n_rows)
    open_acc = rng.integers(3, 26, size=n_rows)
    total_acc = open_acc + rng.integers(2, 25, size=n_rows)
    revol_bal = np.clip(rng.lognormal(9.3, 0.9, size=n_rows), 500, 120_000).round(0)
    credit_history_months = np.clip(rng.normal(190, 85, size=n_rows), 24, 540).round(0)
    emp_length_years = rng.integers(0, 11, size=n_rows).astype(float)
    mort_acc = rng.poisson(1.5, size=n_rows).clip(0, 8)
    pub_rec_bankruptcies = rng.binomial(1, 0.09, size=n_rows)
    acc_open_past_24mths = rng.poisson(4.4, size=n_rows).clip(0, 18)
    bc_util = np.clip(revol_util + rng.normal(3, 10, size=n_rows), 0, 110).round(1)
    percent_bc_gt_75 = np.clip(rng.normal(42, 34, size=n_rows), 0, 100).round(1)
    tot_cur_bal = np.clip(annual_inc * rng.uniform(0.3, 3.2, size=n_rows), 1_000, 800_000).round(0)
    total_rev_hi_lim = np.clip(revol_bal / np.maximum(revol_util / 100.0, 0.15), 2_000, 250_000).round(0)
    num_actv_rev_tl = np.clip(rng.poisson(5.5, size=n_rows), 0, 20)
    mo_sin_old_rev_tl_op = np.clip(credit_history_months - rng.integers(0, 24, size=n_rows), 12, 540)
    mths_since_recent_inq = rng.integers(0, 24, size=n_rows).astype(float)

    # Risk-priced interest rate and sub_grade
    risk_latent = (
        -0.022 * (fico_mid - 700)
        + 0.045 * (dti - 18)
        + 0.014 * (revol_util - 50)
        + 0.35 * (term_months == 60)
        + 0.22 * inq_last_6mths
        + 0.20 * delinq_2yrs
        + 0.55 * (loan_amnt / annual_inc)
        + 0.12 * (years - 2015)  # mild vintage drift
        + rng.normal(0, 0.35, size=n_rows)
    )
    int_rate = np.clip(12.8 + 3.6 * risk_latent, 5.32, 30.99).round(2)
    monthly_r = (int_rate / 100.0) / 12.0
    installment = (
        loan_amnt * monthly_r * (1 + monthly_r) ** term_months / ((1 + monthly_r) ** term_months - 1)
    ).round(2)

    sub_idx = np.clip(((int_rate - 5.0) / 26.0 * 34).astype(int), 0, 34)
    letters = ["A", "B", "C", "D", "E", "F", "G"]
    grades = [letters[i // 5] for i in sub_idx]
    sub_grades = [f"{letters[i // 5]}{(i % 5) + 1}" for i in sub_idx]

    home_ownership = rng.choice(["MORTGAGE", "RENT", "OWN", "OTHER"], size=n_rows, p=[0.49, 0.40, 0.10, 0.01])
    verification_status = rng.choice(
        ["Verified", "Source Verified", "Not Verified"], size=n_rows, p=[0.32, 0.38, 0.30]
    )
    purpose = rng.choice(
        ["debt_consolidation", "credit_card", "home_improvement", "other", "major_purchase", "small_business"],
        size=n_rows,
        p=[0.56, 0.22, 0.07, 0.07, 0.04, 0.04],
    )
    addr_state = rng.choice(["CA", "TX", "NY", "FL", "IL", "PA", "OH", "GA"], size=n_rows)
    application_type = rng.choice(["Individual", "Joint App"], size=n_rows, p=[0.94, 0.06])

    # Non-linear default probability (interactions + threshold effects)
    nonlinear_logit = (
        -1.55
        + 0.85 * risk_latent
        + 0.45 * ((dti > 28) & (fico_mid < 680)).astype(float)
        + 0.35 * ((term_months == 60) & (int_rate > 16.0)).astype(float)
        - 0.25 * (home_ownership == "MORTGAGE").astype(float)
        + 0.30 * (purpose == "small_business").astype(float)
    )
    prob = 1.0 / (1.0 + np.exp(-nonlinear_logit))
    default = rng.binomial(1, prob).astype("int8")

    df = pd.DataFrame(
        {
            "issue_year": years.astype("int16"),
            "issue_month": months.astype("int8"),
            "default": default,
            "loan_amnt": loan_amnt.astype("float32"),
            "term_months": term_months.astype("int16"),
            "int_rate": int_rate.astype("float32"),
            "installment": installment.astype("float32"),
            "grade": grades,
            "sub_grade": sub_grades,
            "emp_length_years": emp_length_years.astype("float32"),
            "home_ownership": home_ownership,
            "annual_inc": annual_inc.astype("float32"),
            "verification_status": verification_status,
            "purpose": purpose,
            "addr_state": addr_state,
            "application_type": application_type,
            "dti": dti.astype("float32"),
            "fico_mid": fico_mid.astype("float32"),
            "delinq_2yrs": delinq_2yrs.astype("float32"),
            "inq_last_6mths": inq_last_6mths.astype("float32"),
            "open_acc": open_acc.astype("float32"),
            "pub_rec": pub_rec.astype("float32"),
            "revol_bal": revol_bal.astype("float32"),
            "revol_util": revol_util.astype("float32"),
            "total_acc": total_acc.astype("float32"),
            "credit_history_months": credit_history_months.astype("float32"),
            "mort_acc": mort_acc.astype("float32"),
            "pub_rec_bankruptcies": pub_rec_bankruptcies.astype("float32"),
            "acc_open_past_24mths": acc_open_past_24mths.astype("float32"),
            "bc_util": bc_util.astype("float32"),
            "percent_bc_gt_75": percent_bc_gt_75.astype("float32"),
            "tot_cur_bal": tot_cur_bal.astype("float32"),
            "total_rev_hi_lim": total_rev_hi_lim.astype("float32"),
            "num_actv_rev_tl": num_actv_rev_tl.astype("float32"),
            "mo_sin_old_rev_tl_op": mo_sin_old_rev_tl_op.astype("float32"),
            "mths_since_recent_inq": mths_since_recent_inq.astype("float32"),
        }
    )
    validate_loan_dataset(df)
    return df


def parse_sub_grade_to_num(sub_grade: str) -> float:
    """Convert LendingClub sub_grade ('A1'..'G5') to ordinal integer 1..35."""
    m = re.match(r"^([A-G])([1-5])$", str(sub_grade).strip().upper())
    if not m:
        return 13.0  # neutral C3 fallback
    letter_idx = ord(m.group(1)) - ord("A")
    digit = int(m.group(2))
    return float(letter_idx * 5 + digit)

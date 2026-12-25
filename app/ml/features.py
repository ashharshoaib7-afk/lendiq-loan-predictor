"""Shared feature engineering for the real 614-row Loan Prediction dataset.

Maps BOTH:
  1. Training rows from `data/loan_prediction_dataset.csv`
     (`ApplicantIncome` & `CoapplicantIncome` are monthly, `LoanAmount` is in thousands,
      `Loan_Amount_Term` is months, `Credit_History` is 0/1, `Self_Employed` is Yes/No)
  2. Live LendIQ API requests
     (`annual_income`, `coapplicant_annual_income`, `loan_amount`, `loan_term_months`,
      `credit_score`, `employment_status`, `education`, `property_area`, `dependents`, `married`)

into the exact same leak-free model feature matrix (zero train/serve skew).
Gender and Loan_ID are intentionally EXCLUDED from ML features (fair-lending compliance).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

BENCHMARK_APR = 0.095  # realistic mortgage/installment benchmark APR for dataset term range (12–480m)

EMPLOYMENT_STATUSES = ["employed", "self_employed", "contract", "retired", "unemployed"]
HOME_OWNERSHIPS = ["own", "mortgage", "rent", "other"]
PROPERTY_AREAS = ["Semiurban", "Urban", "Rural"]
EDUCATIONS = ["Graduate", "Not Graduate"]
DEPENDENTS_OPTS = ["0", "1", "2", "3+"]
LOAN_PURPOSES = [
    "home_loan",
    "debt_consolidation",
    "home_improvement",
    "auto",
    "education",
    "medical",
    "small_business",
    "major_purchase",
    "other",
]
ALLOWED_TERMS = [12, 24, 36, 48, 60, 84, 120, 180, 240, 300, 360, 480]

# Ordinal map aligned to observed approval rates in the real dataset (Semiurban 76.8% > Urban 65.8% > Rural 61.5%)
PROPERTY_RISK_ORD = {
    "Semiurban": 0.0,
    "Urban": 1.0,
    "Rural": 2.0,
}

# Features fed into Monotonic HistGradientBoosting (trained directly on 614 real rows)
MODEL_NUMERIC_FEATURES: list[str] = [
    "credit_history_num",
    "is_missing_credit_history",
    "self_employed_num",
    "married_num",
    "graduate_num",
    "dependents_num",
    "property_risk_ord",
    "has_coapplicant",
    "log_total_income",
    "log_loan_amount",
    "loan_term_months",
    "emi_to_income",
    "loan_to_annual_income",
    "balance_income_ratio",
]

# Monotonic constraints on risk P(Loan_Status == N):
#   -1 => higher value cannot increase rejection/adverse risk
#   +1 => higher value cannot reduce rejection/adverse risk
#    0 => unconstrained
MONOTONIC_CONSTRAINTS: list[int] = [
    -1,  # credit_history_num (1 = meets credit guidelines => safer)
    0,   # is_missing_credit_history
    0,   # self_employed_num (learned empirically from dataset)
    -1,  # married_num (historical stability signal in dataset)
    -1,  # graduate_num
    0,   # dependents_num
    +1,  # property_risk_ord (Semiurban=0 safest, Rural=2 higher risk)
    0,   # has_coapplicant
    -1,  # log_total_income (higher income => safer)
    +1,  # log_loan_amount (larger loan exposure => riskier)
    0,   # loan_term_months (non-linear: very short raises EMI, very long adds horizon risk)
    +1,  # emi_to_income (higher payment burden => riskier)
    +1,  # loan_to_annual_income (higher leverage => riskier)
    -1,  # balance_income_ratio (more residual cash => safer)
]

LINEAR_NUMERIC_FEATURES: list[str] = [
    "credit_history_num",
    "is_missing_credit_history",
    "self_employed_num",
    "married_num",
    "graduate_num",
    "dependents_num",
    "has_coapplicant",
    "loan_term_months",
    "emi_to_income",
    "loan_to_annual_income",
    "balance_income_ratio",
]
ONEHOT_CATEGORICAL_FEATURES: list[str] = ["property_area"]

# Reference borrower (matches dataset medians) for exact log-odds factor attribution
REFERENCE_APPLICANT: dict[str, Any] = {
    "age": 38,
    "annual_income": 54000.0,            # ~$4,500/mo
    "coapplicant_annual_income": 14400.0, # ~$1,200/mo
    "employment_status": "employed",
    "employment_years": 5.0,
    "income_verified": True,
    "credit_score": 700,
    "credit_history_years": 9.0,
    "credit_utilization": 30.0,
    "open_credit_lines": 7,
    "delinquencies_2y": 0,
    "inquiries_6m": 1,
    "public_records": 0,
    "home_ownership": "mortgage",
    "property_area": "Semiurban",
    "education": "Graduate",
    "married": True,
    "dependents": "0",
    "monthly_debt_payments": 400.0,
    "liquid_savings": 22000.0,
    "loan_amount": 128000.0,
    "loan_term_months": 360,
    "loan_purpose": "home_loan",
    "has_cosigner": False,
}

ATTRIBUTION_GROUPS: list[dict[str, Any]] = [
    {
        "key": "credit_score",
        "label": "Credit Score & History",
        "fields": ["credit_score", "delinquencies_2y", "public_records"],
        "description": "Primary credit history guideline (real dataset) + continuous score refinement",
    },
    {
        "key": "age_maturity",
        "label": "Age & Maturity Horizon",
        "fields": ["age"],
        "description": "Legal eligibility (18+) and loan maturity age relative to retirement horizon",
    },
    {
        "key": "employment",
        "label": "Employment & Tenure",
        "fields": ["employment_status", "employment_years"],
        "description": "Self-employed vs. salaried status (real dataset) + job tenure stability",
    },
    {
        "key": "loan_amount_burden",
        "label": "Loan Amount & Affordability",
        "fields": ["loan_amount"],
        "description": "Principal size, Loan-to-Income leverage & EMI-to-Income burden",
    },
    {
        "key": "tenure_horizon",
        "label": "Loan Tenure (Months)",
        "fields": ["loan_term_months"],
        "description": "Repayment horizon balancing monthly payment load against maturity risk",
    },
    {
        "key": "income_coapp",
        "label": "Income & Co-Applicant",
        "fields": ["annual_income", "coapplicant_annual_income", "income_verified"],
        "description": "Combined household income and documentation strength",
    },
    {
        "key": "property_profile",
        "label": "Property Area & Profile",
        "fields": ["property_area", "education", "married", "dependents"],
        "description": "Area tier, education, marital status & dependents (from real dataset)",
    },
    {
        "key": "debt_liquidity",
        "label": "Existing Debt & Reserves",
        "fields": ["monthly_debt_payments", "liquid_savings", "credit_utilization"],
        "description": "External monthly obligations, cash runway & revolving utilization",
    },
]


def estimate_monthly_payment(
    principal: np.ndarray | float,
    term_months: np.ndarray | float,
    apr: float = BENCHMARK_APR,
) -> np.ndarray | float:
    """Standard amortizing monthly payment formula."""
    r = apr / 12.0
    t = np.maximum(np.asarray(term_months, dtype=float), 6.0)
    factor = (1.0 + r) ** t
    return np.asarray(principal, dtype=float) * (r * factor) / np.maximum(factor - 1.0, 1e-9)


def _parse_dependents(series: pd.Series) -> np.ndarray:
    s = series.fillna("0").astype(str).str.strip().str.replace("+", "", regex=False)
    return np.clip(pd.to_numeric(s, errors="coerce").fillna(0.0).to_numpy(dtype=float), 0.0, 5.0)


def _parse_area(val: Any) -> str:
    s = str(val or "").strip().lower()
    if s.startswith("semi"):
        return "Semiurban"
    if s.startswith("urb"):
        return "Urban"
    if s.startswith("rur"):
        return "Rural"
    return "Semiurban"


def engineer_dataset_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Transform the raw 614-row CSV (`loan_prediction_dataset.csv`) into engineered ML features."""
    out = pd.DataFrame(index=raw_df.index)

    app_inc = pd.to_numeric(raw_df["ApplicantIncome"], errors="coerce").fillna(3812.5).clip(150.0, 22_000.0)
    co_inc = pd.to_numeric(raw_df["CoapplicantIncome"], errors="coerce").fillna(0.0).clip(0.0, 15_000.0)
    loan_k = pd.to_numeric(raw_df["LoanAmount"], errors="coerce").fillna(128.0).clip(5.0, 1000.0)
    term_m = pd.to_numeric(raw_df["Loan_Amount_Term"], errors="coerce").fillna(360.0).clip(12.0, 480.0)

    total_monthly_inc = np.maximum(app_inc + co_inc, 300.0)
    loan_dollars = loan_k * 1000.0
    est_emi = estimate_monthly_payment(loan_dollars.to_numpy(), term_m.to_numpy(), apr=BENCHMARK_APR)
    dependents_num = _parse_dependents(raw_df["Dependents"])

    is_missing_ch = raw_df["Credit_History"].isna().astype(float)
    ch_num = pd.to_numeric(raw_df["Credit_History"], errors="coerce").fillna(1.0).clip(0.0, 1.0)

    out["credit_history_num"] = ch_num.to_numpy(dtype=float)
    out["is_missing_credit_history"] = is_missing_ch.to_numpy(dtype=float)
    out["self_employed_num"] = (raw_df["Self_Employed"].fillna("No").astype(str).str.strip().str.lower() == "yes").astype(float).to_numpy()
    out["married_num"] = (raw_df["Married"].fillna("Yes").astype(str).str.strip().str.lower() == "yes").astype(float).to_numpy()
    out["graduate_num"] = (raw_df["Education"].fillna("Graduate").astype(str).str.strip().str.lower() == "graduate").astype(float).to_numpy()
    out["dependents_num"] = dependents_num
    out["property_area"] = raw_df["Property_Area"].fillna("Semiurban").map(_parse_area)
    out["property_risk_ord"] = out["property_area"].map(PROPERTY_RISK_ORD).fillna(0.0).to_numpy(dtype=float)

    out["has_coapplicant"] = (co_inc > 0).astype(float).to_numpy()
    out["log_total_income"] = np.log1p(total_monthly_inc.to_numpy())
    out["log_loan_amount"] = np.log1p(loan_dollars.to_numpy())
    out["loan_term_months"] = term_m.to_numpy(dtype=float)
    out["emi_to_income"] = np.clip(est_emi / total_monthly_inc.to_numpy(), 0.0, 2.5)
    out["loan_to_annual_income"] = np.clip(loan_dollars.to_numpy() / (total_monthly_inc.to_numpy() * 12.0), 0.0, 15.0)
    out["balance_income_ratio"] = np.clip((total_monthly_inc.to_numpy() - est_emi) / total_monthly_inc.to_numpy(), -1.5, 1.0)
    out["income_per_dependent"] = np.clip(total_monthly_inc.to_numpy() / (1.0 + dependents_num), 0.0, 100_000.0)

    return out


def api_applicants_to_dataset_df(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert LendIQ API applicant dicts into the exact CSV schema expected by `engineer_dataset_df`."""
    rows = []
    for r in records:
        monthly_inc = float(r.get("annual_income", 54000.0)) / 12.0
        co_monthly = float(r.get("coapplicant_annual_income", 0.0)) / 12.0
        # If the user has a co-signer but didn't enter explicit coapplicant income, model mild backing
        if r.get("has_cosigner") and co_monthly <= 0:
            co_monthly = monthly_inc * 0.25

        score = float(r.get("credit_score", 700))
        pub_rec = int(r.get("public_records", 0))
        delinq = int(r.get("delinquencies_2y", 0))
        # Map continuous credit score + severe derogatory flags to binary Credit_History (1 = good, 0 = adverse)
        credit_hist = 1.0 if (score >= 620 and pub_rec == 0 and delinq <= 2) else 0.0

        emp_status = str(r.get("employment_status", "employed")).lower()
        self_emp = "Yes" if emp_status in {"self_employed", "contract"} else "No"

        rows.append({
            "ApplicantIncome": monthly_inc,
            "CoapplicantIncome": co_monthly,
            "LoanAmount": float(r.get("loan_amount", 128000.0)) / 1000.0,
            "Loan_Amount_Term": float(r.get("loan_term_months", 360)),
            "Credit_History": credit_hist,
            "Self_Employed": self_emp,
            "Married": "Yes" if r.get("married", True) else "No",
            "Education": "Graduate" if str(r.get("education", "Graduate")).lower().startswith("grad") else "Not Graduate",
            "Dependents": str(r.get("dependents", "0")),
            "Property_Area": _parse_area(r.get("property_area", "Semiurban")),
        })
    return pd.DataFrame(rows)


def engineer_from_api(records: list[dict[str, Any]]) -> pd.DataFrame:
    return engineer_dataset_df(api_applicants_to_dataset_df(records))


def compute_ratios_dict(applicant: dict[str, Any]) -> dict[str, float]:
    """Compute human-readable financial & age/maturity ratios for a single API applicant."""
    age = float(applicant.get("age", 38))
    term_m = float(applicant.get("loan_term_months", 360))
    monthly_inc = max(float(applicant.get("annual_income", 54000.0)) / 12.0, 1.0)
    co_monthly = max(float(applicant.get("coapplicant_annual_income", 0.0)) / 12.0, 0.0)
    total_monthly = monthly_inc + co_monthly
    loan_amt = float(applicant.get("loan_amount", 128000.0))
    existing_debt = float(applicant.get("monthly_debt_payments", 0.0))
    savings = float(applicant.get("liquid_savings", 0.0))

    est_emi = float(estimate_monthly_payment(loan_amt, term_m, apr=BENCHMARK_APR))
    pre_dti = existing_debt / total_monthly
    post_dti = (existing_debt + est_emi) / total_monthly
    lti = loan_amt / (total_monthly * 12.0)
    pti = est_emi / total_monthly
    reserves = savings / max(existing_debt + est_emi, 250.0)

    return {
        "age": round(age, 0),
        "age_at_maturity": round(age + term_m / 12.0, 1),
        "monthly_income": round(monthly_inc, 2),
        "total_monthly_income": round(total_monthly, 2),
        "pre_dti": round(pre_dti, 4),
        "post_dti": round(post_dti, 4),
        "loan_to_income": round(lti, 4),
        "payment_to_income": round(pti, 4),
        "months_of_reserves": round(min(reserves, 60.0), 2),
    }
